"""Priority scheduler with the Large/Small prefill policy.

Policy (configurable):
  * Large job (new prompt tokens >= large_threshold_tokens):
      - large_exclusive=true  -> runs alone (blocks all other jobs)
      - large_exclusive=false -> runs alone among large jobs
  * Small jobs: up to small_max_concurrent in parallel
  * Order: priority desc, then FIFO
"""
from __future__ import annotations

import asyncio
import json
import logging
import time

import httpx

from .config import Config
from .conversation import ConversationTracker
from .llmclient import LLMClient, LLMError, phase_seconds_from_timings
from .load import RecentLoad
from .metrics import Metrics
from .power import PowerManager, ProxyState
from .state import END, Job, JobCancelled, JobQueue, JobState
from .tokenizer import TokenCounter
from .usage import UsageTracker

log = logging.getLogger("llama_proxy.scheduler")


class SSEAccumulator:
    """Incremental SSE parser that extracts content deltas and usage."""

    def __init__(self) -> None:
        self._buf = b""
        self.content = ""
        self.usage: dict | None = None
        self.timings: dict | None = None

    def feed(self, data: bytes) -> None:
        self._buf += data
        while b"\n" in self._buf:
            line, self._buf = self._buf.split(b"\n", 1)
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                continue
            try:
                obj = json.loads(payload)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            choices = obj.get("choices") or [{}]
            delta = (choices[0] or {}).get("delta") or {}
            chunk = delta.get("content")
            if isinstance(chunk, str):
                self.content += chunk
            if obj.get("usage"):
                self.usage = obj["usage"]
            if obj.get("timings"):
                self.timings = obj["timings"]


class Scheduler:
    def __init__(
        self,
        cfg: Config,
        queue: JobQueue,
        llm: LLMClient,
        power: PowerManager,
        tracker: ConversationTracker,
        counter: TokenCounter,
        usage: UsageTracker,
        load: RecentLoad,
        metrics: Metrics,
    ) -> None:
        self._cfg = cfg
        self._queue = queue
        self._llm = llm
        self._power = power
        self._tracker = tracker
        self._counter = counter
        self._usage = usage
        self._load = load
        self._metrics = metrics
        self._wake = asyncio.Event()

    # -- public API ---------------------------------------------------------

    def enqueue(self, job: Job) -> Job:
        total = job.prompt_tokens_est or self._counter.count(job.prompt_text)
        job.prompt_tokens_est = total
        if self._cfg.scheduler.classification == "delta" and self._power.state is ProxyState.READY:
            effective = self._tracker.delta_for(job.prompt_text, total, self._counter)
        else:
            effective = total  # cold server / first turn / "total" mode -> full prefill
        # The conversation state is recorded when the prompt is actually sent
        # to the server (_serve), not here: a note at enqueue time would let
        # queued-away/failed/cancelled jobs poison the tracker, so the next
        # turn would be classified by a prefix the server never cached -
        # i.e. a hidden full prefill that then runs as a "small" job.
        job.new_tokens_est = effective
        job.is_large = effective >= self._cfg.scheduler.large_threshold_tokens
        self._queue.add(job)
        log.info(
            "queued job %s kind=%s large=%s est_tokens=%d priority=%d",
            job.id, job.kind, job.is_large, total, job.priority,
        )
        self._wake.set()
        return job

    async def run(self) -> None:
        """Dispatch loop: starts jobs as their class concurrency allows."""
        while True:
            await self._wake.wait()
            self._wake.clear()
            self.dispatch_once()

    def dispatch_once(self) -> list[Job]:
        """Start every queued job that the current concurrency policy allows."""
        started: list[Job] = []
        while True:
            # Head-of-line fairness: when the top-priority queued job is a
            # Large job and it cannot start yet, hold back new Small jobs.
            # Without this, a steady trickle of small requests starves a big
            # prefill indefinitely (it only ever sees active == 0 between
            # two smalls - which a busy coding-agent day never provides).
            head = self._queue.pending_head()
            if (
                self._cfg.scheduler.large_exclusive
                and head is not None
                and head.is_large
                and not self._can_start(head)
            ):
                break
            job = self._queue.first_startable(self._can_start)
            if job is None:
                break
            self._spawn(job)
            started.append(job)
        return started

    def _spawn(self, job: Job) -> None:
        task = asyncio.create_task(self._run_job(job), name=f"job-{job.id}")
        task.add_done_callback(lambda _t: self._wake.set())

    def _can_start(self, job: Job) -> bool:
        active = self._queue.active()
        active_large = any(j.is_large for j in active)
        active_small = sum(1 for j in active if not j.is_large)
        if job.is_large:
            if self._cfg.scheduler.large_exclusive:
                return len(active) == 0
            return not active_large
        if active_large and self._cfg.scheduler.large_exclusive:
            # large_exclusive means the large job runs ALONE. A small job may
            # NOT start next to a running large: the small's own prefill
            # chunks interleave with the large prefill (and with decoding)
            # on the GPU and slow both down massively.
            return False
        return active_small < self._cfg.scheduler.small_max_concurrent

    def busy(self) -> bool:
        return self._queue.busy()

    # -- job execution ------------------------------------------------------

    async def _run_job(self, job: Job) -> None:
        job.state = JobState.RUNNING
        job.started_at = time.time()
        self._power.note_user_activity(job.user)
        try:
            await self._execute(job)
            job.state = JobState.DONE
        except JobCancelled:
            job.state = JobState.FAILED
            job.error = "client disconnected"
            log.info("job %s cancelled (client gone)", job.id)
        except Exception as exc:  # noqa: BLE001 - any failure fails the job
            job.state = JobState.FAILED
            job.error = str(exc)
            log.warning("job %s failed: %s", job.id, exc)
            if job.is_stream and job._queue is not None:
                await self._signal_stream_error(job, str(exc))
        finally:
            job.finished_at = time.time()
            self._queue.finish(job)
            # user activity at the end, too: it is the last moment this user
            # "caused" the server to be on, and it closes any open idle gap
            self._power.note_user_activity(job.user)
            self._finalize_metrics(job)

    async def _execute(self, job: Job) -> None:
        """Run one job; re-wakes the server once if it just went away."""
        await self._power.ensure_ready()
        if job.cancelled:
            raise JobCancelled()
        try:
            await self._serve(job)
        except Exception as exc:  # noqa: BLE001
            if not (
                not job.is_stream
                and self._is_connection_error(exc)
                and self._power.recently_healthy()
            ):
                raise
            # We believed the server was up but the request hit a dead
            # connection: the host probably just powered off (idle-shutdown
            # race) or crashed. Wake it, wait for boot, retry once.
            log.warning(
                "job %s: server unreachable (%s); waking and retrying once", job.id, exc
            )
            self._power.degrade()
            await self._power.ensure_ready()
            if job.cancelled:
                raise JobCancelled() from None
            await self._serve(job)

    async def _serve(self, job: Job) -> None:
        if job.is_stream and job._queue is not None:
            await self._run_stream(job)
        else:
            data = await self._llm.forward(job)
            # The server accepted and processed the prompt: only now may the
            # delta tracker record it (see enqueue). Noting on failure would
            # let jobs that never reached the server poison the tracker -
            # the next turn would be classified by a prefix the server never
            # cached, i.e. a hidden full prefill running as a "small" job.
            self._tracker.note(
                job.prompt_text,
                job.prompt_tokens_est or self._counter.count(job.prompt_text),
            )
            job.ttfb_at = time.time()
            job.result = data

    @staticmethod
    def _is_connection_error(exc: BaseException) -> bool:
        """Transport-level failure (server gone), as opposed to an HTTP error."""
        return isinstance(exc, httpx.TransportError)

    async def _run_stream(self, job: Job) -> None:
        acc = SSEAccumulator()
        async with self._llm.stream(job) as upstream:
            if upstream.status_code >= 400:
                body = await upstream.aread()
                raise LLMError(f"upstream {upstream.status_code}: {body[:300]!r}")
            # The server accepted the prompt (see _serve) - record it for the
            # delta tracker.
            self._tracker.note(
                job.prompt_text,
                job.prompt_tokens_est or self._counter.count(job.prompt_text),
            )
            async for chunk in upstream.aiter_bytes():
                acc.feed(chunk)
                if job.ttfb_at is None:
                    job.ttfb_at = time.time()
                await job.put_chunk(chunk)
        # finalise
        usage = acc.usage or {}
        job.prompt_tokens_actual = usage.get("prompt_tokens") or job.prompt_tokens_est
        job.completion_tokens_actual = usage.get("completion_tokens")
        if job.completion_tokens_actual is None:
            job.completion_tokens_actual = self._counter.count(acc.content) if acc.content else 0
        job.cached_tokens_actual = (usage.get("prompt_tokens_details") or {}).get(
            "cached_tokens"
        )
        phases = phase_seconds_from_timings(acc.timings)
        if phases is not None:
            job.prefill_seconds_actual = phases[0]
            job.generation_seconds_actual = phases[1]
            job.compute_seconds_actual = phases[0] + phases[1]
        job.result = {
            "role": "assistant",
            "content": acc.content,
            "usage": {
                "prompt_tokens": job.prompt_tokens_actual,
                "completion_tokens": job.completion_tokens_actual,
                "prompt_tokens_details": {
                    "cached_tokens": job.cached_tokens_actual or 0,
                },
            },
        }
        await job.put_sentinel(END)

    async def _signal_stream_error(self, job: Job, message: str) -> None:
        try:
            await job.put_chunk(
                f'data: {json.dumps({"error": {"message": message}})}\n\n'.encode()
            )
            await job.put_chunk(b"data: [DONE]\n\n")
            await job.put_sentinel(END)
        except JobCancelled:
            pass
        except Exception:  # noqa: BLE001 - best effort
            pass

    def _finalize_metrics(self, job: Job) -> None:
        m = self._metrics
        outcome = "ok" if job.state is JobState.DONE else "failed"
        m.requests_total.inc(result=outcome, kind=job.kind)
        if job.started_at is not None and job.finished_at is not None:
            klass = "large" if job.is_large else "small"
            m.duration_seconds.observe(job.finished_at - job.started_at, class_=klass)
        if job.ttfb_at is not None and job.started_at is not None:
            m.ttfb_seconds.observe(job.ttfb_at - job.started_at)
        if job.state is JobState.DONE:
            p_tok = job.prompt_tokens_actual or 0
            c_tok = job.completion_tokens_actual or 0
            cached_tok = job.cached_tokens_actual or 0
            # Cache-miss detection: a "small"-classified job whose server-side
            # prefill actually reached the large threshold means the delta
            # estimate missed the server's real KV state (evicted slot,
            # context shift, restart). These jobs ran concurrently and are a
            # main source of "everything crawls" episodes.
            if (
                not job.is_large
                and job.cached_tokens_actual is not None
                and (p_tok - cached_tok) >= self._cfg.scheduler.large_threshold_tokens
            ):
                self._metrics.cache_misses_total.inc()
                log.warning(
                    "job %s cache miss: classified small (est. %s new tokens) "
                    "but the server prefilled %d of %d prompt tokens",
                    job.id, job.new_tokens_est, p_tok - cached_tok, p_tok,
                )
            m.tokens_total.inc(kind="prompt", amount=float(p_tok), user=job.user)
            m.tokens_total.inc(kind="completion", amount=float(c_tok), user=job.user)
            if cached_tok:
                m.tokens_total.inc(kind="cached", amount=float(cached_tok), user=job.user)
            # GPU compute time from llama.cpp timings; fall back to the job
            # duration when the server did not report timings.
            compute_s = job.compute_seconds_actual
            if compute_s is None and job.started_at is not None and job.finished_at is not None:
                compute_s = job.finished_at - job.started_at
            prefill_s = job.prefill_seconds_actual
            generation_s = job.generation_seconds_actual
            if prefill_s is None and generation_s is None and job.started_at is not None:
                # no timings from the server: attribute the whole job duration
                # to generation (Anton's fallback)
                prefill_s = 0.0
                generation_s = compute_s or 0.0
            prefill_s = prefill_s or 0.0
            generation_s = generation_s or 0.0
            # Energy estimate: each phase at its configured average draw
            # (W * s / 3600 = Wh). Replaced by measurements later - the logic
            # stays the same, only the config values change.
            energy_wh = (
                prefill_s * self._cfg.power.power_prefill_w
                + generation_s * self._cfg.power.power_generation_w
            ) / 3600.0
            self._usage.record(
                job.user, p_tok, c_tok, cached_tokens=cached_tok,
                compute_seconds=compute_s or 0.0,
                prefill_seconds=prefill_s,
                generation_seconds=generation_s,
                energy_wh=energy_wh,
            )
            # same value as the usage tracker - single source of truth
            self._load.record(job.user, compute_s or 0.0)
