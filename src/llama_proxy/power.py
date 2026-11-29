"""Power management: wake the Proxmox host (WoL), shut it down (SSH),
track the proxy state machine and run the idle watchdog.

States: OFF -> WAKING -> READY -> SHUTTING_DOWN -> OFF
"""
from __future__ import annotations

import asyncio
import json
import logging
import socket
import time
from collections.abc import Awaitable, Callable
from enum import StrEnum
from pathlib import Path
from urllib.parse import urlparse

from .config import Config
from .conversation import ConversationTracker
from .metrics import Metrics

log = logging.getLogger("llama_proxy.power")


class ProxyState(StrEnum):
    OFF = "off"
    WAKING = "waking"
    READY = "ready"
    SHUTTING = "shutting_down"


STATE_VALUES = {
    ProxyState.OFF: 0,
    ProxyState.WAKING: 1,
    ProxyState.READY: 2,
    ProxyState.SHUTTING: 3,
}


class PowerError(RuntimeError):
    pass


# How far beyond a settled idle gap a user's last activity still counts
# towards attributing the gap to them (equal split, see ``_close_gap``).
IDLE_ATTRIBUTION_PAD_S = 60.0


# ---------------------------------------------------------------------------
# Wake-on-LAN
# ---------------------------------------------------------------------------

# Ports to try, in order. 9 and 7 are the legacy ports (confirmed working on
# an ASRock B450 Pro4); 40/4711 are the common modern ones. NICs differ, so
# send to all of them - the extra datagrams are free.
WOL_PORTS = (9, 7, 40, 4711)


def build_magic_packet(mac: str) -> bytes:
    b = bytes.fromhex(mac.replace(":", "").replace("-", ""))
    if len(b) != 6:
        raise ValueError(f"invalid MAC address: {mac!r}")
    return b"\xff" * 6 + b * 16


async def send_magic_packet(mac: str, broadcast: str = "255.255.255.255") -> None:
    pkt = build_magic_packet(mac)

    def _send() -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            for port in WOL_PORTS:
                sock.sendto(pkt, (broadcast, port))
        finally:
            sock.close()

    await asyncio.to_thread(_send)


# ---------------------------------------------------------------------------
# SSH poweroff
# ---------------------------------------------------------------------------


def default_remote_poweroff(user: str) -> list[str]:
    """poweroff for root, `sudo -n poweroff` for a locked-down non-root user."""
    return ["poweroff"] if user == "root" else ["sudo", "-n", "poweroff"]


class SshPoweroff:
    def __init__(
        self,
        host: str,
        user: str,
        key_path: str,
        command: str = "",
    ) -> None:
        self._host = host
        self._user = user
        self._key = key_path
        # custom remote command wins; otherwise the sensible default for the user
        self._remote = command.split() if command else default_remote_poweroff(user)

    @property
    def remote_command(self) -> list[str]:
        return list(self._remote)

    async def _ssh(self, remote: list[str], timeout: float) -> None:
        cmd = [
            "ssh",
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=10",
            "-o", "StrictHostKeyChecking=accept-new",
            "-i", self._key,
            f"{self._user}@{self._host}",
            *remote,
        ]
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _, err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except (TimeoutError, OSError) as exc:
            raise PowerError(f"ssh command failed: {exc}") from exc
        if proc.returncode != 0:
            detail = (err or b"").decode(errors="replace")[:300]
            raise PowerError(f"ssh command rc={proc.returncode}: {detail}")

    async def poweroff(self) -> None:
        await self._ssh(self._remote, timeout=30)

    async def run(self, remote_command: str, timeout: float = 60.0) -> None:
        """Run an arbitrary remote command (e.g. 'pct stop 100')."""
        if not remote_command.strip():
            return
        await self._ssh(remote_command.split(), timeout=timeout)


# ---------------------------------------------------------------------------
# Power manager
# ---------------------------------------------------------------------------


class PowerManager:
    def __init__(
        self,
        cfg: Config,
        health_check,
        tracker: ConversationTracker,
        metrics: Metrics,
    ) -> None:
        self._cfg = cfg
        self._health = health_check  # async () -> bool
        self._tracker = tracker
        self._metrics = metrics
        self._lock = asyncio.Lock()
        self._wake_task: asyncio.Task | None = None
        self._last_activity = time.time()
        self.state = ProxyState.OFF
        self.last_boot_s: float | None = None
        self.last_healthy_at: float | None = None

        p = cfg.power
        self._power_on = None
        if p.wol_mac:
            bcast = p.wol_bcast or "255.255.255.255"
            mac = p.wol_mac
            self._power_on = lambda: send_magic_packet(mac, bcast)
        self._pre_shutdown: Callable[[], Awaitable[None]] | None = None
        self._power_off: Callable[[], Awaitable[None]] | None = None
        # Idle-gap attribution (per-user idle time + energy):
        self._user_activity: dict[str, float] = {}  # user -> last activity (wall clock)
        # Stop intents: users who asked for a shutdown via the
        # "Server abschalten" button. A new job by the same user cancels
        # their intent (see ``note_user_activity``).
        self._stop_intents: dict[str, float] = {}  # user -> wall clock of the request
        self._idle_gap_handler: Callable[[float, list[str], float], None] | None = None
        self._gap_active = False
        self._gap_start = 0.0
        if p.ssh_host:
            ssh = SshPoweroff(p.ssh_host, p.ssh_user, p.ssh_key_path, p.ssh_command)
            self._power_off = ssh.poweroff
            if p.pre_shutdown_command:
                self._pre_shutdown = lambda: ssh.run(p.pre_shutdown_command)
        if self._power_on is None and self._power_off is None:
            log.info("no power backend configured - assuming the LLM server is always on")
        # Maintenance mode (Wartungsmodus): while active the server stays on
        # for good - the idle watchdog no longer powers it off and
        # "Server abschalten" is refused. The flag survives proxy restarts
        # (persisted next to keys.json) and is toggled by the admin button.
        self._maintenance_file = Path(cfg.usage.data_dir) / "maintenance.json"
        self._maintenance = self._load_maintenance()
        if self._maintenance:
            log.info("maintenance mode restored from %s", self._maintenance_file)

    # -- activity / idle ----------------------------------------------------

    def note_activity(self) -> None:
        self._last_activity = time.time()

    def note_user_activity(self, user: str) -> None:
        """Record that `user` is active (a job started or finished).

        Resets the idle timer (like ``note_activity``) and updates the
        per-user activity log used to attribute finished idle gaps. If an
        idle gap is open, this event closes it: a new job is exactly what
        ends the "server on but idle" period.
        """
        self.note_activity()
        # using the server again means the user wants it to stay on:
        # their earlier "Server abschalten" consent is void
        if user in self._stop_intents:
            log.info("new activity by %s cancels their stop intent", user)
        self._stop_intents.pop(user, None)
        self._user_activity[user] = time.time()
        if self._gap_active:
            self._close_gap(time.time() - self._gap_start)

    @property
    def idle_seconds(self) -> float:
        return max(0.0, time.time() - self._last_activity)

    # -- idle-gap attribution -------------------------------------------------

    def set_idle_gap_handler(
        self, handler: Callable[[float, list[str], float], None]
    ) -> None:
        """Register the callback that books a settled idle gap.

        Called once per gap with ``(gap_seconds, users, share_seconds)``
        where ``users`` are the distinct recently-active users and each one
        gets an equal share of the gap (Anton's decision). The handler is
        responsible for writing the usage rows (idle seconds + idle energy).
        """
        self._idle_gap_handler = handler

    def observe_idle(self, busy: bool) -> None:
        """Watchdog tick: track the boundaries of "server on, not computing".

        A gap opens when the state is READY and nothing is queued/running,
        and closes on the next user activity (``note_user_activity``) or as
        soon as the state leaves that condition (boot, off, shutting down,
        server died).
        """
        idle_now = self.state is ProxyState.READY and not busy
        if idle_now and not self._gap_active:
            self._gap_active = True
            # the gap began when the server last became idle (a job ended,
            # or it just booted) - not on this tick
            self._gap_start = min(self._last_activity, time.time())
        elif not idle_now and self._gap_active:
            self._close_gap(time.time() - self._gap_start)

    def _close_gap(self, gap_s: float) -> None:
        """Attribute a finished idle gap, evenly, to the recently active users."""
        if not self._gap_active:
            return
        self._gap_active = False
        if gap_s <= 0:
            return
        now = time.time()
        cutoff = now - (gap_s + IDLE_ATTRIBUTION_PAD_S)
        users = sorted(u for u, t in self._user_activity.items() if t >= cutoff)
        if not users:
            log.info("idle gap %.1fs not attributed (no recently active users)", gap_s)
            return
        share = gap_s / len(users)
        log.info("attributing %.1fs idle evenly to: %s", gap_s, ", ".join(users))
        handler = self._idle_gap_handler
        if handler is None:
            return
        try:
            handler(gap_s, users, share)
        except Exception:  # noqa: BLE001 - booking must never break the power loop
            log.exception("idle gap handler failed")

    def note_healthy(self) -> None:
        """Record that the server answered a health check."""
        self.last_healthy_at = time.time()

    def recently_healthy(self, within_s: float = 120.0) -> bool:
        """True if the server was verified healthy within `within_s`.

        Used to decide whether a dead connection means "the host just went
        off" (re-wake) versus "it was never reachable in the first place".
        """
        ts = self.last_healthy_at
        return ts is not None and (time.time() - ts) <= within_s

    def degrade(self) -> None:
        """Server stopped responding (powered off / crashed) -> back to OFF."""
        self._close_gap(time.time() - self._gap_start)
        self.state = ProxyState.OFF
        self._stop_intents.clear()  # server is off: consents are meaningless
        self._tracker.invalidate()

    def mark_ready(self) -> None:
        self.state = ProxyState.READY
        self.last_healthy_at = time.time()
        # the server only became available now: idle counting (and any idle
        # gap) starts from here, not from before the boot
        self.note_activity()
        # a fresh boot invalidates shutdown consents from before the off-period
        self._stop_intents.clear()

    # -- stop intents ("Server abschalten") ----------------------------------

    def request_stop(self, user: str) -> None:
        """Record a shutdown request by `user` (the "Server abschalten" button).

        The watchdog then powers the server off as soon as *every* user that
        is still active within the idle window has consented as well (or no
        user is active) and no jobs are queued or running. A new job by the
        same user cancels their intent - using the server again means they
        want it to stay on (see ``note_user_activity``).

        Refused while maintenance mode is active (the server must stay on).
        """
        if self._maintenance:
            raise PowerError("Wartungsmodus ist aktiv – Abschalten ist gesperrt")
        self._stop_intents[user] = time.time()
        log.info(
            "stop requested by %s (consented: %s)",
            user,
            ", ".join(sorted(self._stop_intents)),
        )

    def active_users_within(self, window_s: float) -> list[str]:
        """Users that were active within the last `window_s` seconds."""
        now = time.time()
        return sorted(u for u, t in self._user_activity.items() if now - t <= window_s)

    def stop_blocked_by(self, window_s: float) -> list[str]:
        """Active users (idle window) that have NOT requested a shutdown."""
        consented = set(self._stop_intents)
        return [u for u in self.active_users_within(window_s) if u not in consented]

    @property
    def stop_pending(self) -> bool:
        """True while at least one stop intent is registered."""
        return bool(self._stop_intents)

    # -- maintenance mode (Wartungsmodus) ------------------------------------

    @property
    def maintenance(self) -> bool:
        """True while maintenance mode is active (the server must stay on)."""
        return self._maintenance

    def _load_maintenance(self) -> bool:
        try:
            return bool(json.loads(self._maintenance_file.read_text()).get("enabled"))
        except (OSError, ValueError):
            return False

    def _save_maintenance(self) -> None:
        try:
            self._maintenance_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._maintenance_file.with_suffix(".tmp")
            tmp.write_text(json.dumps({"enabled": self._maintenance}))
            tmp.replace(self._maintenance_file)
        except OSError:
            log.exception("could not persist maintenance mode flag")

    async def set_maintenance(self, on: bool) -> bool:
        """Enable/disable maintenance mode (the admin button).

        While active the server stays on for good: ``request_stop`` and the
        idle watchdog both refuse to power it off. Enabling also clears
        pending shutdown consents (they contradict "keep it on") and starts
        a wake if the server is currently off. The flag is persisted and
        survives proxy restarts.
        """
        if on == self._maintenance:
            return self._maintenance
        self._maintenance = on
        if on:
            if self._stop_intents:
                log.info(
                    "maintenance enabled: clearing stop intents of %s",
                    ", ".join(sorted(self._stop_intents)),
                )
            self._stop_intents.clear()
            if self.state is ProxyState.OFF:
                log.info("maintenance enabled: server is off -> starting wake")
                await self.request_wake()
        log.info("maintenance mode %s", "enabled" if on else "disabled")
        self._save_maintenance()
        return self._maintenance

    # -- readiness ----------------------------------------------------------

    def _log_wake_failure(self, task: asyncio.Task) -> None:
        """Done-callback so a fire-and-forget wake failure is logged instead
        of surfacing as 'exception was never retrieved'."""
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            log.error("wake failed: %s", exc)

    async def request_wake(self) -> bool:
        """Kick off a wake and return immediately (non-blocking).

        Returns True if a wake is now running (just started or already in
        flight), False if the server is already READY. For the web UI
        button; request paths keep using ``ensure_ready``, which also awaits
        the result.
        """
        if self.state is ProxyState.READY:
            return False
        async with self._lock:
            if self.state is ProxyState.READY:
                return False
            if self._wake_task is None or self._wake_task.done():
                task = asyncio.create_task(self._do_wake())
                task.add_done_callback(self._log_wake_failure)
                self._wake_task = task
        return True

    async def ensure_ready(self) -> None:
        """Wait until the LLM server answers health checks; wake it if needed."""
        if self.state is ProxyState.READY:
            return
        async with self._lock:
            if self.state is ProxyState.READY:
                return
            if self._wake_task is None or self._wake_task.done():
                self._wake_task = asyncio.create_task(self._do_wake())
            task = self._wake_task
        await task  # raises PowerError on failure

    async def _do_wake(self) -> None:
        t0 = time.monotonic()
        self.state = ProxyState.WAKING
        if self._power_on is None:
            log.info("no power-on backend; polling health only")
        # Re-send WoL periodically while waiting for the host to come up:
        # the host may still be finishing its shutdown when the first packet
        # goes out and only reach S5 (fully off) later - a single early packet
        # would then be missed. Re-sends are harmless (idempotent).
        resend_s = self._cfg.power.wol_resend_interval_s
        next_wol = 0.0
        wol_sent = False
        deadline = time.monotonic() + self._cfg.llm.boot_timeout_s
        while time.monotonic() < deadline:
            if self._power_on is not None:
                due = (not wol_sent) if resend_s <= 0 else time.monotonic() >= next_wol
            else:
                due = False
            if due:
                try:
                    await self._power_on()
                except Exception as exc:  # noqa: BLE001
                    if not wol_sent:
                        self.state = ProxyState.OFF
                        self._metrics.wake_failures_total.inc()
                        raise PowerError(f"power-on failed: {exc}") from exc
                    log.warning("WoL re-send failed (continuing): %s", exc)
                else:
                    if wol_sent:
                        log.info("WoL magic packet re-sent")
                    else:
                        log.info(
                            "WoL magic packet sent to %s (broadcast %s)",
                            self._cfg.power.wol_mac,
                            self._cfg.power.wol_bcast or "255.255.255.255",
                        )
                    wol_sent = True
                if resend_s > 0:
                    next_wol = time.monotonic() + resend_s
                else:
                    next_wol = float("inf")  # single send only
            try:
                if await self._health():
                    self._tracker.invalidate()
                    self.state = ProxyState.READY
                    self.note_healthy()
                    self.note_activity()
                    self.last_boot_s = time.monotonic() - t0
                    self._metrics.boot_seconds.observe(self.last_boot_s)
                    log.info("server ready after %.1fs", self.last_boot_s)
                    return
            except Exception:  # noqa: BLE001 - health check is best-effort
                pass
            await asyncio.sleep(self._cfg.llm.health_interval_s)
        self.state = ProxyState.OFF
        self._metrics.wake_failures_total.inc()
        raise PowerError(f"server not healthy within {int(time.monotonic() - t0)}s after wake")

    # -- shutdown -----------------------------------------------------------

    async def shutdown(self) -> None:
        if self.state is not ProxyState.READY:
            return
        if self._maintenance:
            log.info("shutdown skipped: maintenance mode is active")
            return
        # the idle period ends at the moment we shut the server down
        self._close_gap(time.time() - self._gap_start)
        if self._power_off is None:
            log.info("no power-off backend configured; skipping shutdown")
            return
        self.state = ProxyState.SHUTTING
        if self._pre_shutdown is not None:
            try:
                await self._pre_shutdown()
                log.info("pre-shutdown command finished")
            except Exception as exc:  # noqa: BLE001
                # not fatal: a host poweroff stops guests anyway
                log.warning("pre-shutdown command failed (continuing): %s", exc)
        try:
            await self._power_off()
        except Exception as exc:  # noqa: BLE001
            log.warning("power-off failed: %s", exc)
            self.state = ProxyState.READY
            return
        try:
            await self._verify_off()
        except Exception as exc:  # noqa: BLE001
            log.warning("off-verification failed (assuming off): %s", exc)
        self._tracker.invalidate()
        self.state = ProxyState.OFF
        self._stop_intents.clear()  # the request was fulfilled: consent is spent
        self._metrics.shutdowns_total.inc()
        log.info("server powered off")

    async def _verify_off(self) -> None:
        """Best effort: wait until the host stops answering ICMP."""
        host = urlparse(self._cfg.llm.base_url).hostname or self._cfg.power.ssh_host
        if not host:
            await asyncio.sleep(3)
            return
        deadline = time.monotonic() + self._cfg.power.shutdown_verify_timeout_s
        while time.monotonic() < deadline:
            try:
                proc = await asyncio.create_subprocess_exec(
                    "ping", "-c", "1", "-W", "1", host,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                rc = await asyncio.wait_for(proc.wait(), timeout=5)
            except (TimeoutError, OSError):
                rc = 1  # ping missing/unusable -> assume off
            if rc != 0:
                return
            await asyncio.sleep(1)
        # timeout: assume off anyway

    # -- idle watchdog ------------------------------------------------------

    async def idle_watchdog(self, busy_check, interval: float | None = None) -> None:
        """Keep the state honest and shut the server down after the idle
        timeout with nothing queued.

        Also polls the LLM server's health while we believe it is READY: if
        it stops answering (powered off, crashed), the state goes back to
        OFF so the next request triggers a proper wake instead of failing.
        """
        tick = interval if interval is not None else max(5.0, self._cfg.llm.health_interval_s)
        failures = 0
        while True:
            await asyncio.sleep(tick)
            busy = busy_check()
            self.observe_idle(busy)
            if self.state is ProxyState.READY:
                try:
                    healthy = await self._health()
                except Exception:  # noqa: BLE001 - health check is best-effort
                    healthy = False
                if healthy:
                    failures = 0
                    self.note_healthy()
                else:
                    failures += 1
                    if failures >= 2:
                        log.warning("LLM server stopped responding; state -> off")
                        self.degrade()
                        failures = 0
                        continue
            window = self._cfg.proxy.idle_timeout_s
            consented = sorted(self._stop_intents)
            blocked = self.stop_blocked_by(window) if consented else []
            early_stop = bool(consented) and not blocked
            # normal idle timeout, OR early shutdown: everyone active within
            # the window pressed "Server abschalten" (and nothing is running).
            # Both are blocked while maintenance mode is active: the server
            # must stay on.
            if (
                self.state is ProxyState.READY
                and not busy
                and not self._maintenance
                and (self.idle_seconds >= window or early_stop)
            ):
                if early_stop and self.idle_seconds < window:
                    log.info(
                        "shutdown consented by %s; shutting server down "
                        "(idle %.0fs, window %.0fs)",
                        ", ".join(consented),
                        self.idle_seconds,
                        window,
                    )
                else:
                    log.info(
                        "idle timeout reached (%.0fs); shutting server down",
                        self.idle_seconds,
                    )
                await self.shutdown()

    # -- lifecycle ----------------------------------------------------------

    def set_backends(self, power_on=None, power_off=None, pre_shutdown=None) -> None:
        """Override wake/shutdown backends (used in tests)."""
        if power_on is not None:
            self._power_on = power_on
        if power_off is not None:
            self._power_off = power_off
        if pre_shutdown is not None:
            self._pre_shutdown = pre_shutdown

    async def aclose(self) -> None:
        task = self._wake_task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
