import asyncio
import time

import pytest

from llama_proxy.config import Config
from llama_proxy.conversation import ConversationTracker
from llama_proxy.metrics import Metrics
from llama_proxy.power import (
    WOL_PORTS,
    PowerError,
    PowerManager,
    ProxyState,
    SshPoweroff,
    build_magic_packet,
    default_remote_poweroff,
)


class FakeLLM:
    def __init__(self, ready_after: int = 0, healthy: bool = True) -> None:
        self.ready_after = ready_after
        self.healthy = healthy
        self.calls = 0

    async def health(self) -> bool:
        self.calls += 1
        return self.healthy and self.calls > self.ready_after


def make_pm(tmp_path, fake: FakeLLM, **cfg_over) -> PowerManager:
    cfg = Config.defaults()
    for section, value in cfg_over.items():
        for k, v in value.items():
            setattr(getattr(cfg, section), k, v)
    tracker = ConversationTracker(1800, 128)
    metrics = Metrics()
    return PowerManager(cfg, fake.health, tracker, metrics)


async def test_wake_success(tmp_path):
    fake = FakeLLM(ready_after=2)
    pm = make_pm(tmp_path, fake, llm={"health_interval_s": 0.01, "boot_timeout_s": 5})
    pm.state = ProxyState.OFF
    await pm.ensure_ready()
    assert pm.state is ProxyState.READY


async def test_wake_failure(tmp_path):
    fake = FakeLLM(ready_after=999)
    pm = make_pm(
        tmp_path, fake,
        llm={"health_interval_s": 0.01, "boot_timeout_s": 0.2},
    )
    pm.state = ProxyState.OFF
    with pytest.raises(PowerError):
        await pm.ensure_ready()
    assert pm.state is ProxyState.OFF


async def test_ready_short_circuit(tmp_path):
    fake = FakeLLM()
    pm = make_pm(tmp_path, fake)
    pm.mark_ready()
    await pm.ensure_ready()
    assert fake.calls == 0


async def test_concurrent_wake_single_poweron(tmp_path):
    fake = FakeLLM(ready_after=3)
    pm = make_pm(tmp_path, fake, llm={"health_interval_s": 0.01, "boot_timeout_s": 5})
    on_calls: list[int] = []

    async def power_on() -> None:
        on_calls.append(1)
        await asyncio.sleep(0.01)

    pm.set_backends(power_on=power_on)
    pm.state = ProxyState.OFF
    results = await asyncio.gather(*[pm.ensure_ready() for _ in range(5)], return_exceptions=True)
    assert all(not isinstance(r, Exception) for r in results)
    assert len(on_calls) == 1
    assert pm.state is ProxyState.READY


async def test_wol_resends_while_booting(tmp_path):
    # The host may still be finishing its shutdown when the first WoL packet
    # goes out and only reach S5 later. WoL must be re-sent during the wake
    # window so a late-reaching host still gets woken.
    fake = FakeLLM(ready_after=50)
    pm = make_pm(
        tmp_path, fake,
        power={"wol_resend_interval_s": 0.05},
        llm={"health_interval_s": 0.01, "boot_timeout_s": 5},
    )
    on_calls: list[int] = []

    async def power_on() -> None:
        on_calls.append(1)

    pm.set_backends(power_on=power_on)
    pm.state = ProxyState.OFF
    await pm.ensure_ready()
    assert pm.state is ProxyState.READY
    assert len(on_calls) >= 3  # initial send plus re-sends


async def test_wol_single_send_when_resend_disabled(tmp_path):
    fake = FakeLLM(ready_after=50)
    pm = make_pm(
        tmp_path, fake,
        power={"wol_resend_interval_s": 0.0},
        llm={"health_interval_s": 0.01, "boot_timeout_s": 5},
    )
    on_calls: list[int] = []

    async def power_on() -> None:
        on_calls.append(1)

    pm.set_backends(power_on=power_on)
    pm.state = ProxyState.OFF
    await pm.ensure_ready()
    assert pm.state is ProxyState.READY
    assert len(on_calls) == 1  # resend disabled -> exactly one packet


async def test_wol_resend_failure_not_fatal(tmp_path):
    # A failing re-send must not abort the wake (the first packet already went
    # out); only a failing FIRST send is fatal.
    fake = FakeLLM(ready_after=50)
    pm = make_pm(
        tmp_path, fake,
        power={"wol_resend_interval_s": 0.05},
        llm={"health_interval_s": 0.01, "boot_timeout_s": 5},
    )
    calls = {"n": 0}

    async def power_on() -> None:
        calls["n"] += 1
        if calls["n"] >= 3:
            raise OSError("no route to broadcast")

    pm.set_backends(power_on=power_on)
    pm.state = ProxyState.OFF
    await pm.ensure_ready()
    assert pm.state is ProxyState.READY


async def test_wol_first_send_failure_raises(tmp_path):
    fake = FakeLLM()
    pm = make_pm(
        tmp_path, fake,
        power={"wol_resend_interval_s": 0.0},
        llm={"health_interval_s": 0.01, "boot_timeout_s": 1},
    )

    async def boom() -> None:
        raise OSError("socket error")

    pm.set_backends(power_on=boom)
    pm.state = ProxyState.OFF
    with pytest.raises(PowerError):
        await pm.ensure_ready()
    assert pm.state is ProxyState.OFF


async def test_tracker_invalidate_on_wake(tmp_path):
    fake = FakeLLM(ready_after=1)
    cfg = Config.defaults()
    cfg.llm.health_interval_s = 0.01
    tracker = ConversationTracker(1800, 10)
    tracker.note("some prompt text that is long enough to count", 50)
    assert len(tracker) == 1
    pm = PowerManager(cfg, fake.health, tracker, Metrics())
    pm.state = ProxyState.OFF
    await pm.ensure_ready()
    assert len(tracker) == 0


async def test_shutdown_flow(tmp_path):
    fake = FakeLLM()
    pm = make_pm(
        tmp_path, fake,
        power={"shutdown_verify_timeout_s": 0.2},
        llm={"base_url": "http://nonexistent.invalid:8080"},
    )
    off_calls: list[int] = []

    async def power_off() -> None:
        off_calls.append(1)

    pm.set_backends(power_off=power_off)
    pm.mark_ready()
    await pm.shutdown()
    assert off_calls == [1]
    assert pm.state is ProxyState.OFF


async def test_shutdown_failure_keeps_ready(tmp_path):
    fake = FakeLLM()
    pm = make_pm(tmp_path, fake, power={"shutdown_verify_timeout_s": 0.2})

    async def boom() -> None:
        raise RuntimeError("no ssh")

    pm.set_backends(power_off=boom)
    pm.mark_ready()
    await pm.shutdown()
    assert pm.state is ProxyState.READY


async def test_no_backends_shutdown_noop(tmp_path):
    fake = FakeLLM()
    pm = make_pm(tmp_path, fake)
    pm.mark_ready()
    await pm.shutdown()
    assert pm.state is ProxyState.READY


async def test_idle_watchdog_triggers_shutdown(tmp_path):
    fake = FakeLLM()
    # unresolvable host -> off-verification (ping) fails fast, like a real poweroff
    pm = make_pm(
        tmp_path, fake,
        proxy={"idle_timeout_s": 0.05},
        llm={"base_url": "http://nonexistent.invalid:8080"},
    )

    async def power_off() -> None:
        pass

    pm.set_backends(power_off=power_off)
    pm.mark_ready()
    task = asyncio.create_task(pm.idle_watchdog(lambda: False, interval=0.05))
    try:
        for _ in range(200):
            if pm.state is ProxyState.OFF:
                break
            await asyncio.sleep(0.05)
    finally:
        task.cancel()
    assert pm.state is ProxyState.OFF


async def test_idle_watchdog_stays_busy(tmp_path):
    fake = FakeLLM()
    pm = make_pm(tmp_path, fake, proxy={"idle_timeout_s": 0.05})
    pm.mark_ready()
    task = asyncio.create_task(pm.idle_watchdog(lambda: True, interval=0.05))  # always busy
    try:
        await asyncio.sleep(0.3)
    finally:
        task.cancel()
    assert pm.state is ProxyState.READY


# --- stop intents (the "Server abschalten" button) -------------------------


async def test_stop_consent_shuts_down_before_idle_timeout(tmp_path):
    """Everyone active within the window consented -> early shutdown."""
    fake = FakeLLM()
    pm = make_pm(
        tmp_path, fake,
        proxy={"idle_timeout_s": 1200.0},  # the 20-min window, far from spent
        llm={"base_url": "http://nonexistent.invalid:8080"},
    )

    async def power_off() -> None:
        pass

    pm.set_backends(power_off=power_off)
    pm.mark_ready()
    pm.note_user_activity("anton")
    assert pm.idle_seconds < 10  # far below the 20-min window
    pm.request_stop("anton")
    assert pm.stop_pending
    assert pm.stop_blocked_by(1200.0) == []
    task = asyncio.create_task(pm.idle_watchdog(lambda: False, interval=0.05))
    try:
        for _ in range(200):
            if pm.state is ProxyState.OFF:
                break
            await asyncio.sleep(0.05)
    finally:
        task.cancel()
    assert pm.state is ProxyState.OFF


async def test_stop_waits_for_unconsented_active_user(tmp_path):
    """A user active within the window who did not consent blocks the
    early shutdown; once they consent as well, the server goes off."""
    fake = FakeLLM()
    pm = make_pm(
        tmp_path, fake,
        proxy={"idle_timeout_s": 1200.0},
        llm={"base_url": "http://nonexistent.invalid:8080"},
    )

    async def power_off() -> None:
        pass

    pm.set_backends(power_off=power_off)
    pm.mark_ready()
    pm.note_user_activity("anton")
    pm._user_activity["falko"] = time.time() - 300  # falko active within the window
    pm.request_stop("anton")
    assert pm.stop_blocked_by(1200.0) == ["falko"]
    task = asyncio.create_task(pm.idle_watchdog(lambda: False, interval=0.05))
    try:
        await asyncio.sleep(0.3)
    finally:
        task.cancel()
    assert pm.state is ProxyState.READY  # falko has not consented yet
    # falko uses the button as well -> the server goes off
    pm.request_stop("falko")
    assert pm.stop_blocked_by(1200.0) == []
    task = asyncio.create_task(pm.idle_watchdog(lambda: False, interval=0.05))
    try:
        for _ in range(200):
            if pm.state is ProxyState.OFF:
                break
            await asyncio.sleep(0.05)
    finally:
        task.cancel()
    assert pm.state is ProxyState.OFF


async def test_stop_blocked_while_busy(tmp_path):
    """Consent is in, but jobs are running -> no shutdown until they finish."""
    fake = FakeLLM()
    pm = make_pm(tmp_path, fake, proxy={"idle_timeout_s": 1200.0})
    pm.mark_ready()
    pm.note_user_activity("anton")
    pm.request_stop("anton")
    assert pm.stop_blocked_by(1200.0) == []
    task = asyncio.create_task(pm.idle_watchdog(lambda: True, interval=0.05))  # always busy
    try:
        await asyncio.sleep(0.3)
    finally:
        task.cancel()
    assert pm.state is ProxyState.READY


def test_activity_cancels_stop_intent(tmp_path):
    fake = FakeLLM()
    pm = make_pm(tmp_path, fake)
    pm.mark_ready()
    pm.request_stop("anton")
    assert pm.stop_pending
    pm.note_user_activity("anton")  # anton uses the server again
    assert not pm.stop_pending
    assert pm.stop_blocked_by(1200.0) == ["anton"]


def test_user_outside_window_does_not_block(tmp_path):
    fake = FakeLLM()
    pm = make_pm(tmp_path, fake)
    pm.mark_ready()
    pm._user_activity["anton"] = time.time()
    pm._user_activity["falko"] = time.time() - 3600  # outside the 20-min window
    pm.request_stop("anton")
    assert pm.active_users_within(1200.0) == ["anton"]
    assert pm.stop_blocked_by(1200.0) == []


async def test_failed_shutdown_keeps_stop_intent(tmp_path):
    """A failed poweroff keeps the intent so the watchdog retries."""
    fake = FakeLLM()
    pm = make_pm(tmp_path, fake)

    async def boom() -> None:
        raise RuntimeError("no ssh")

    pm.set_backends(power_off=boom)
    pm.mark_ready()
    pm.request_stop("anton")
    await pm.shutdown()
    assert pm.state is ProxyState.READY
    assert pm.stop_pending


async def test_successful_shutdown_clears_stop_intents(tmp_path):
    fake = FakeLLM()
    pm = make_pm(
        tmp_path, fake,
        power={"shutdown_verify_timeout_s": 0.2},
        llm={"base_url": "http://nonexistent.invalid:8080"},
    )

    async def power_off() -> None:
        pass

    pm.set_backends(power_off=power_off)
    pm.mark_ready()
    pm.request_stop("anton")
    await pm.shutdown()
    assert pm.state is ProxyState.OFF
    assert not pm.stop_pending


def test_reboot_and_degrade_clear_stop_intents(tmp_path):
    fake = FakeLLM()
    pm = make_pm(tmp_path, fake)
    pm.request_stop("anton")
    assert pm.stop_pending
    pm.mark_ready()  # fresh boot: consents from before the off-period are stale
    assert not pm.stop_pending
    pm.request_stop("anton")
    assert pm.stop_pending
    pm.degrade()  # server died: consents are meaningless
    assert not pm.stop_pending


async def test_idle_gap_equal_split_two_users(tmp_path):
    fake = FakeLLM()
    pm = make_pm(tmp_path, fake)
    settled: list[tuple[float, list[str], float]] = []
    pm.set_idle_gap_handler(
        lambda gap, users, share: settled.append((gap, list(users), share))
    )
    pm.mark_ready()
    now = time.time()
    pm.note_user_activity("anton")        # anton's job just ended
    pm._last_activity = now - 100         # then the server sat idle for 100 s
    pm.observe_idle(busy=True)            # still busy -> no gap yet
    pm.observe_idle(busy=False)           # READY + idle -> gap opens
    pm.note_user_activity("falko")        # falko's job starts -> gap closes
    assert len(settled) == 1
    gap, users, share = settled[0]
    assert users == ["anton", "falko"]    # equal split among both
    assert share == pytest.approx(gap / 2)
    assert 95 <= gap <= 105


async def test_idle_gap_single_user_gets_all(tmp_path):
    fake = FakeLLM()
    pm = make_pm(tmp_path, fake)
    settled: list[tuple[float, list[str], float]] = []
    pm.set_idle_gap_handler(
        lambda gap, users, share: settled.append((gap, list(users), share))
    )
    pm.mark_ready()
    now = time.time()
    pm.note_user_activity("anton")
    pm._last_activity = now - 50
    pm.observe_idle(busy=False)
    pm.note_user_activity("anton")        # anton comes back
    assert len(settled) == 1
    gap, users, share = settled[0]
    assert users == ["anton"]
    assert share == pytest.approx(gap)


async def test_idle_gap_without_users_not_attributed(tmp_path):
    fake = FakeLLM()
    pm = make_pm(tmp_path, fake)
    settled: list[tuple[float, list[str], float]] = []
    pm.set_idle_gap_handler(
        lambda gap, users, share: settled.append((gap, list(users), share))
    )
    pm.mark_ready()
    pm._last_activity = time.time() - 50
    pm.observe_idle(busy=False)           # gap opens (e.g. right after boot)
    pm.observe_idle(busy=True)            # closes again, but no user was active
    assert settled == []


async def test_idle_gap_handler_exception_is_swallowed(tmp_path):
    fake = FakeLLM()
    pm = make_pm(tmp_path, fake)

    def boom(gap, users, share):
        raise RuntimeError("usage store broken")

    pm.set_idle_gap_handler(boom)
    pm.mark_ready()
    pm.note_user_activity("anton")
    pm._last_activity = time.time() - 30
    pm.observe_idle(busy=False)
    # must not raise (the power loop must survive a broken handler)
    pm.note_user_activity("falko")
    assert not pm._gap_active


async def test_shutdown_settles_idle_gap(tmp_path):
    fake = FakeLLM()
    pm = make_pm(
        tmp_path, fake,
        power={"shutdown_verify_timeout_s": 0.2},
        llm={"base_url": "http://nonexistent.invalid:8080"},
    )
    settled: list[tuple[float, list[str], float]] = []
    pm.set_idle_gap_handler(
        lambda gap, users, share: settled.append((gap, list(users), share))
    )
    off: list[int] = []

    async def power_off() -> None:
        off.append(1)

    pm.set_backends(power_off=power_off)
    pm.mark_ready()
    pm.note_user_activity("anton")
    pm._last_activity = time.time() - 30
    pm.observe_idle(busy=False)           # idle gap open
    await pm.shutdown()                   # must settle the gap before poweroff
    assert off == [1]
    assert len(settled) == 1
    gap, users, share = settled[0]
    assert users == ["anton"]
    assert 25 <= gap <= 35


async def test_degrade_settles_idle_gap(tmp_path):
    fake = FakeLLM()
    pm = make_pm(tmp_path, fake)
    settled: list[tuple[float, list[str], float]] = []
    pm.set_idle_gap_handler(
        lambda gap, users, share: settled.append((gap, list(users), share))
    )
    pm.mark_ready()
    pm.note_user_activity("anton")
    pm._last_activity = time.time() - 20
    pm.observe_idle(busy=False)
    pm.degrade()                          # server died -> gap ends
    assert len(settled) == 1
    assert settled[0][1] == ["anton"]


async def test_idle_watchdog_triggers_shutdown_and_settles_gap(tmp_path):
    # end-to-end: the watchdog closes the idle period and attributes it
    fake = FakeLLM()
    pm = make_pm(
        tmp_path, fake,
        proxy={"idle_timeout_s": 0.1},
        llm={"base_url": "http://nonexistent.invalid:8080"},
    )
    settled: list[tuple[float, list[str], float]] = []
    pm.set_idle_gap_handler(
        lambda gap, users, share: settled.append((gap, list(users), share))
    )

    async def power_off() -> None:
        pass

    pm.set_backends(power_off=power_off)
    pm.mark_ready()
    pm.note_user_activity("anton")
    task = asyncio.create_task(pm.idle_watchdog(lambda: False, interval=0.05))
    try:
        for _ in range(200):
            if pm.state is ProxyState.OFF:
                break
            await asyncio.sleep(0.05)
    finally:
        task.cancel()
    assert pm.state is ProxyState.OFF
    assert len(settled) == 1
    assert settled[0][1] == ["anton"]
    assert settled[0][0] >= 0.1


async def test_liveness_marks_off_when_server_dies(tmp_path):
    fake = FakeLLM(healthy=False)
    tracker = ConversationTracker(1800, 10)
    tracker.note("some long prompt text that should be remembered", 50)
    cfg = Config.defaults()
    cfg.llm.health_interval_s = 0.01
    pm = PowerManager(cfg, fake.health, tracker, Metrics())
    pm.mark_ready()
    task = asyncio.create_task(pm.idle_watchdog(lambda: False, interval=0.05))
    try:
        for _ in range(200):
            if pm.state is ProxyState.OFF:
                break
            await asyncio.sleep(0.05)
    finally:
        task.cancel()
    assert pm.state is ProxyState.OFF
    assert len(tracker) == 0  # server gone -> KV cache empty -> states invalid
    assert pm.last_healthy_at is not None  # "was healthy" anchor kept for re-wake


async def test_liveness_keeps_healthy_server_ready(tmp_path):
    fake = FakeLLM()
    pm = make_pm(tmp_path, fake, llm={"health_interval_s": 0.01})
    pm.mark_ready()
    task = asyncio.create_task(pm.idle_watchdog(lambda: True, interval=0.05))
    try:
        await asyncio.sleep(0.3)
    finally:
        task.cancel()
    assert pm.state is ProxyState.READY
    assert pm.recently_healthy()


async def test_recently_healthy_window(tmp_path):
    import time as _time

    fake = FakeLLM()
    pm = make_pm(tmp_path, fake)
    assert not pm.recently_healthy()  # never verified
    pm.mark_ready()
    assert pm.recently_healthy()
    pm.last_healthy_at = _time.time() - 999
    assert not pm.recently_healthy()


async def test_wol_ports_includes_confirmed(tmp_path):
    # Port 9 is the legacy port confirmed working on an ASRock B450 Pro4;
    # the common modern ports must also be tried.
    assert 9 in WOL_PORTS
    assert 7 in WOL_PORTS
    assert 40 in WOL_PORTS
    assert 4711 in WOL_PORTS


def test_magic_packet_format():
    pkt = build_magic_packet("aa:bb:cc:dd:ee:ff")
    assert len(pkt) == 6 + 6 * 16
    assert pkt[:6] == b"\xff" * 6
    assert pkt[6:12] == bytes.fromhex("aabbccddeeff")
    # the MAC is repeated 16 times
    assert pkt == b"\xff" * 6 + bytes.fromhex("aabbccddeeff") * 16


def test_default_remote_poweroff_by_user():
    assert default_remote_poweroff("root") == ["poweroff"]
    assert default_remote_poweroff("proxy") == ["sudo", "-n", "poweroff"]


def test_sshpoweroff_command_selection():
    # root -> plain poweroff
    assert SshPoweroff("h", "root", "k").remote_command == ["poweroff"]
    # non-root -> sudo -n poweroff
    assert SshPoweroff("h", "proxy", "k").remote_command == ["sudo", "-n", "poweroff"]
    # explicit custom command wins
    assert SshPoweroff("h", "root", "k", "pct stop 100 && poweroff").remote_command == [
        "pct", "stop", "100", "&&", "poweroff"
    ]


async def test_pre_shutdown_runs_before_poweroff(tmp_path):
    fake = FakeLLM()
    pm = make_pm(tmp_path, fake, power={"shutdown_verify_timeout_s": 0.2})
    order: list[str] = []

    async def pre() -> None:
        order.append("pre")

    async def off() -> None:
        order.append("off")

    pm.set_backends(power_off=off, pre_shutdown=pre)
    pm.mark_ready()
    await pm.shutdown()
    assert order == ["pre", "off"]
    assert pm.state is ProxyState.OFF


async def test_pre_shutdown_failure_still_powers_off(tmp_path):
    fake = FakeLLM()
    pm = make_pm(tmp_path, fake, power={"shutdown_verify_timeout_s": 0.2})
    order: list[str] = []

    async def pre_boom() -> None:
        order.append("pre")
        raise RuntimeError("pct not found")

    async def off() -> None:
        order.append("off")

    pm.set_backends(power_off=off, pre_shutdown=pre_boom)
    pm.mark_ready()
    await pm.shutdown()
    # pre-shutdown failed but we still powered off (host stops guests anyway)
    assert order == ["pre", "off"]
    assert pm.state is ProxyState.OFF


# --- maintenance mode (Wartungsmodus) ---------------------------------------


async def test_maintenance_flag_persists_across_restarts(tmp_path):
    data_dir = {"data_dir": str(tmp_path / "data")}
    fake = FakeLLM()
    pm = make_pm(tmp_path, fake, usage=data_dir)
    assert not pm.maintenance
    await pm.set_maintenance(True)
    assert pm.maintenance
    # "restart": a fresh manager on the same data dir must restore the flag
    pm2 = make_pm(tmp_path, FakeLLM(), usage=data_dir)
    assert pm2.maintenance
    await pm2.set_maintenance(False)
    assert not pm2.maintenance
    pm3 = make_pm(tmp_path, FakeLLM(), usage=data_dir)
    assert not pm3.maintenance


async def test_maintenance_blocks_idle_shutdown(tmp_path):
    fake = FakeLLM()
    # unresolvable host -> off-verification (ping) fails fast, like a real poweroff
    pm = make_pm(
        tmp_path, fake,
        usage={"data_dir": str(tmp_path / "data")},
        proxy={"idle_timeout_s": 0.05},
        llm={"base_url": "http://nonexistent.invalid:8080"},
    )
    off_calls: list[int] = []

    async def power_off() -> None:
        off_calls.append(1)

    pm.set_backends(power_off=power_off)
    pm.mark_ready()
    await pm.set_maintenance(True)
    task = asyncio.create_task(pm.idle_watchdog(lambda: False, interval=0.05))
    try:
        await asyncio.sleep(0.3)
    finally:
        task.cancel()
    assert pm.state is ProxyState.READY  # watchdog must NOT power off
    assert off_calls == []
    # lifting the mode lets the watchdog shut the server down again
    await pm.set_maintenance(False)
    task = asyncio.create_task(pm.idle_watchdog(lambda: False, interval=0.05))
    try:
        for _ in range(200):
            if pm.state is ProxyState.OFF:
                break
            await asyncio.sleep(0.05)
    finally:
        task.cancel()
    assert pm.state is ProxyState.OFF
    assert off_calls == [1]


async def test_maintenance_blocks_consented_shutdown(tmp_path):
    """Even a fully consented early shutdown is blocked in maintenance mode."""
    fake = FakeLLM()
    pm = make_pm(
        tmp_path, fake,
        usage={"data_dir": str(tmp_path / "data")},
        proxy={"idle_timeout_s": 1200.0},
    )
    off_calls: list[int] = []

    async def power_off() -> None:
        off_calls.append(1)

    pm.set_backends(power_off=power_off)
    pm.mark_ready()
    pm.note_user_activity("anton")
    pm.request_stop("anton")
    assert pm.stop_pending and pm.stop_blocked_by(1200.0) == []
    await pm.set_maintenance(True)
    assert not pm.stop_pending  # enabling clears the consents
    task = asyncio.create_task(pm.idle_watchdog(lambda: False, interval=0.05))
    try:
        await asyncio.sleep(0.3)
    finally:
        task.cancel()
    assert pm.state is ProxyState.READY
    assert off_calls == []


async def test_request_stop_refused_during_maintenance(tmp_path):
    fake = FakeLLM()
    pm = make_pm(tmp_path, fake, usage={"data_dir": str(tmp_path / "data")})
    pm.mark_ready()
    await pm.set_maintenance(True)
    with pytest.raises(PowerError):
        pm.request_stop("anton")
    assert not pm.stop_pending
    # lifting the mode re-enables the stop path
    await pm.set_maintenance(False)
    pm.request_stop("anton")
    assert pm.stop_pending


async def test_maintenance_enable_wakes_off_server(tmp_path):
    fake = FakeLLM(ready_after=2)
    pm = make_pm(
        tmp_path, fake,
        usage={"data_dir": str(tmp_path / "data")},
        llm={"health_interval_s": 0.01, "boot_timeout_s": 5},
    )
    on_calls: list[int] = []

    async def power_on() -> None:
        on_calls.append(1)

    pm.set_backends(power_on=power_on)
    pm.state = ProxyState.OFF
    await pm.set_maintenance(True)
    for _ in range(500):
        if pm.state is ProxyState.READY:
            break
        await asyncio.sleep(0.02)
    assert pm.state is ProxyState.READY  # enabling woke the server
    assert len(on_calls) >= 1


async def test_maintenance_enable_clears_stop_intents(tmp_path):
    fake = FakeLLM()
    pm = make_pm(tmp_path, fake, usage={"data_dir": str(tmp_path / "data")})
    pm.mark_ready()
    pm.request_stop("anton")
    assert pm.stop_pending
    await pm.set_maintenance(True)
    assert not pm.stop_pending
    assert pm.maintenance


def test_maintenance_load_tolerates_missing_or_broken_file(tmp_path):
    data_dir = {"data_dir": str(tmp_path / "data")}
    pm = make_pm(tmp_path, FakeLLM(), usage=data_dir)
    f = pm._maintenance_file
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("not json at all")
    pm2 = make_pm(tmp_path, FakeLLM(), usage=data_dir)
    assert not pm2.maintenance  # broken file -> safe default (off)
