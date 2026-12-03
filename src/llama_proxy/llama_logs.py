"""llama.cpp server console log (journald of the LXC), fetched via SSH.

The llama-server writes its console output to the journal of its container.
The proxy cannot read that journal directly, so it polls it over the existing
SSH access (host/user/key from ``[power]``) using a small sudo-allowed helper
script on the Proxmox host:

    /usr/local/bin/llama-server-journal   (exec pct exec 100 journalctl -u <unit> ...)

Each poll resumes exactly after the last seen journald cursor
(``--after-cursor`` + ``--show-cursor``): no gaps and no duplicates while the
cursor stays valid. If the cursor becomes invalid (journal vacuumed,
container rebuilt), the poll falls back to a fresh tail and starts over.

Fetched lines go into a RAM ring buffer (admin web UI) and are appended to a
local log file (troubleshooting; rotated by size, one backup kept).
"""
from __future__ import annotations

import asyncio
import itertools
import logging
import re
import time
from collections import deque
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path

from .config import Config

log = logging.getLogger("llama_proxy.logs")

CURSOR_LINE_RE = re.compile(r"^-- cursor: (\S+)\s*$")
# journald cursors look like "s=<base64ish>"; keep the passed-through argv
# strictly shell-safe (ssh runs the remote command via the login shell).
CURSOR_OK_RE = re.compile(r"^s=[A-Za-z0-9+/=_.\-]+$")


class LlamaLogsError(RuntimeError):
    pass


Runner = Callable[[list[str]], Awaitable[tuple[int, str, str]]]


class LlamaLogFetcher:
    """Polls the llama-server journal over SSH into a RAM ring buffer + file.

    ``runner`` is injectable for tests: ``async runner(argv) -> (rc, out, err)``.
    """

    def __init__(self, cfg: Config, runner: Runner | None = None) -> None:
        self._logs = cfg.logs
        self._host = cfg.power.ssh_host
        self._user = cfg.power.ssh_user
        self._key = cfg.power.ssh_key_path
        self._runner: Runner = runner or self._ssh_runner
        self._gate: Callable[[], bool] = lambda: True

        self._cursor: str | None = None
        self._buffer: deque[str] = deque(maxlen=self._logs.max_lines_memory)
        self._lines_total = 0
        self._last_fetch_at: float | None = None
        self._last_error: str | None = None
        self._consecutive_errors = 0
        self._ssh_errors_total = 0

        self._file_path = (
            Path(self._logs.file)
            if self._logs.file
            else Path(cfg.usage.data_dir) / "llama-server.log"
        )
        self._max_file_bytes = int(self._logs.max_file_mib * 1024 * 1024)
        self._file_bytes = 0
        self._rotations = 0
        self._fh = None

    # -- wiring ----------------------------------------------------------

    def set_gate(self, gate: Callable[[], bool]) -> None:
        """Only fetch while this returns True (e.g. the server is on/waking)."""
        self._gate = gate

    async def aclose(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    # -- polling loop ----------------------------------------------------

    async def run(self) -> None:
        interval = self._logs.fetch_interval_s
        log.info(
            "llama-server log poll: every %.0fs via %s@%s (buffer %d lines, file %s)",
            interval, self._user, self._host, self._buffer.maxlen, self._file_path,
        )
        while True:
            sleep = interval
            try:
                if self._gate():
                    await self.fetch_once()
                else:
                    # server off: nothing to fetch; the cursor waits for the
                    # wake-up so the boot lines are picked up afterwards
                    self._last_error = None
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - the loop must survive
                self._consecutive_errors += 1
                if not isinstance(exc, LlamaLogsError):
                    self._ssh_errors_total += 1
                    self._last_error = str(exc)[:300]
                sleep = min(interval * (1 + self._consecutive_errors), 120.0)
                log.warning(
                    "llama-server log fetch failed (%d in a row): %s",
                    self._consecutive_errors, exc,
                )
            await asyncio.sleep(sleep)

    async def fetch_once(self) -> int:
        """One journal fetch; returns the number of new lines."""
        args: list[str] = []
        if self._cursor:
            args += ["--after-cursor", self._cursor]
        else:
            args += ["-n", str(self._logs.tail_first_lines)]
        args += ["--show-cursor"]
        rc, out, err = await self._runner(self._ssh_argv(args))
        self._last_fetch_at = time.time()
        if rc != 0:
            text = (err or out or "").strip()
            if self._cursor and "cursor" in text.lower():
                # journal vacuumed/rotated past the cursor or the container
                # was rebuilt -> the cursor is gone; restart with a fresh tail
                log.warning(
                    "llama-server log cursor invalid, restarting with tail: %s", text[:200]
                )
                self._cursor = None
            self._last_error = text[:300] or f"rc={rc}"
            raise LlamaLogsError(self._last_error)
        added = self._ingest(out)
        # the SSH path works: clear any earlier error state
        self._consecutive_errors = 0
        self._last_error = None
        return added

    def _ssh_argv(self, args: list[str]) -> list[str]:
        remote = self._logs.remote_command.split()
        return [
            "ssh",
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=10",
            "-o", "StrictHostKeyChecking=accept-new",
            "-i", self._key,
            f"{self._user}@{self._host}",
            *remote,
            *args,
        ]

    async def _ssh_runner(self, argv: list[str]) -> tuple[int, str, str]:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out_b, err_b = await asyncio.wait_for(
                proc.communicate(), timeout=self._logs.ssh_timeout_s
            )
        except TimeoutError:
            proc.kill()
            raise
        return (
            proc.returncode or 0,
            (out_b or b"").decode("utf-8", "replace"),
            (err_b or b"").decode("utf-8", "replace"),
        )

    # -- line handling ---------------------------------------------------

    def _ingest(self, out: str) -> int:
        added = 0
        got_cursor = False
        for raw in out.splitlines():
            line = raw.rstrip()
            if not line:
                continue
            m = CURSOR_LINE_RE.match(line)
            if m is not None:
                cur = m.group(1)
                if CURSOR_OK_RE.fullmatch(cur):
                    self._cursor = cur
                    got_cursor = True
                else:
                    log.debug("ignoring malformed cursor line: %r", cur)
                continue
            self._buffer.append(line)
            self._append_file(line)
            added += 1
        self._lines_total += added
        if added and not got_cursor:
            log.warning(
                "llama-server log: %d new lines but no cursor line - "
                "next poll may repeat them",
                added,
            )
        return added

    # -- local file (troubleshooting) -------------------------------------

    def _open_file(self) -> None:
        self._file_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self._file_path.open("a", encoding="utf-8")
        now = datetime.now(UTC).astimezone().isoformat(timespec="seconds")
        self._fh.write(f"== llama-server log (proxy poll) — {now} ==\n")
        self._fh.flush()
        try:
            self._file_bytes = self._file_path.stat().st_size
        except OSError:
            self._file_bytes = 0

    def _append_file(self, line: str) -> None:
        if self._fh is None:
            self._open_file()
        assert self._fh is not None
        self._fh.write(line + "\n")
        # flush per line: the poll volume is tiny (a few lines per interval)
        # and the file must be readable at any time for troubleshooting
        self._fh.flush()
        self._file_bytes += len(line) + 1
        if self._file_bytes >= self._max_file_bytes:
            self._rotate()

    def _rotate(self) -> None:
        assert self._fh is not None
        self._fh.close()
        self._fh = None
        backup = self._file_path.with_name(self._file_path.name + ".1")
        try:
            self._file_path.replace(backup)
            self._rotations += 1
            log.info("llama-server log rotated to %s", backup)
        except OSError as exc:
            log.warning("llama-server log rotation failed: %s", exc)

    # -- read access -------------------------------------------------------

    def recent(self, n: int | None = None) -> list[str]:
        """The last ``n`` fetched lines (all of them when ``n`` is None)."""
        if n is not None and n < len(self._buffer):
            return list(itertools.islice(self._buffer, len(self._buffer) - n, len(self._buffer)))
        return list(self._buffer)

    def status(self) -> dict:
        return {
            "enabled": self._logs.enabled,
            "buffer_lines": len(self._buffer),
            "lines_total": self._lines_total,
            "cursor_set": self._cursor is not None,
            "last_fetch_at": self._last_fetch_at,
            "last_error": self._last_error,
            "file": str(self._file_path),
            "file_bytes": self._file_bytes,
            "rotations": self._rotations,
            "ssh_errors_total": self._ssh_errors_total,
        }
