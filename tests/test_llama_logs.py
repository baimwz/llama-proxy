"""Tests for the llama-server log poller (SSH + journald cursor)."""
import asyncio
from pathlib import Path

import pytest

from llama_proxy.config import Config
from llama_proxy.llama_logs import LlamaLogFetcher, LlamaLogsError


def make_cfg(tmp_path: Path, **over) -> Config:
    cfg = Config.defaults()
    cfg.usage.data_dir = str(tmp_path / "data")
    cfg.logs.enabled = True
    cfg.power.ssh_host = "10.99.5.104"
    cfg.power.ssh_user = "llama"
    cfg.power.ssh_key_path = "/tmp/id_test"
    for key, value in over.items():
        setattr(cfg.logs, key, value)
    return cfg


class FakeSsh:
    """Scripted runner: each call pops an (rc, out, err) tuple (or callable)."""

    def __init__(self, responses) -> None:
        self.responses = list(responses)
        self.calls: list[list[str]] = []

    async def __call__(self, argv):
        self.calls.append(argv)
        item = self.responses.pop(0)
        if callable(item):
            return await item(argv)
        return item


# ---------------------------------------------------------------------------


async def test_initial_fetch_tail_then_cursor_resume(tmp_path):
    cfg = make_cfg(tmp_path)
    ssh = FakeSsh(
        [
            (0, "Dec 03 10:00:01 host llama[1]: boot line\n-- cursor: s=AAA\n", ""),
            (0, "Dec 03 10:00:02 host llama[1]: new line\n-- cursor: s=BBB\n", ""),
        ]
    )
    fetcher = LlamaLogFetcher(cfg, runner=ssh)

    added = await fetcher.fetch_once()
    assert added == 1
    assert fetcher.recent() == ["Dec 03 10:00:01 host llama[1]: boot line"]
    assert fetcher.status()["cursor_set"] is True
    # first fetch: tail mode (-n), not --after-cursor
    assert ssh.calls[0][-3:] == ["-n", "400", "--show-cursor"]

    added = await fetcher.fetch_once()
    assert added == 1
    assert fetcher.recent() == [
        "Dec 03 10:00:01 host llama[1]: boot line",
        "Dec 03 10:00:02 host llama[1]: new line",
    ]
    # second fetch resumes after the cursor, exactly
    assert "--after-cursor" in ssh.calls[1]
    assert "s=AAA" in ssh.calls[1]

    # everything is also on disk
    text = (tmp_path / "data" / "llama-server.log").read_text()
    assert text.startswith("== llama-server log (proxy poll)")
    assert "boot line" in text and "new line" in text
    await fetcher.aclose()


async def test_invalid_cursor_falls_back_to_tail(tmp_path):
    cfg = make_cfg(tmp_path)
    ssh = FakeSsh(
        [
            (0, "line one\n-- cursor: s=AAA\n", ""),
            (1, "", "cannot locate cursor s=AAA: No such file or directory"),
            (0, "fresh tail line\n-- cursor: s=CCC\n", ""),
        ]
    )
    fetcher = LlamaLogFetcher(cfg, runner=ssh)
    await fetcher.fetch_once()
    assert fetcher.status()["cursor_set"] is True

    with pytest.raises(LlamaLogsError):
        await fetcher.fetch_once()
    assert fetcher.status()["cursor_set"] is False
    assert fetcher.status()["last_error"]

    # next attempt is a fresh tail again (-n), not --after-cursor
    await fetcher.fetch_once()
    assert "-n" in ssh.calls[2]
    assert "--after-cursor" not in ssh.calls[2]
    assert "fresh tail line" in fetcher.recent()
    assert fetcher.status()["last_error"] is None
    await fetcher.aclose()


async def test_fetch_error_keeps_last_error_and_counts(tmp_path):
    cfg = make_cfg(tmp_path)
    ssh = FakeSsh([(1, "", "ssh: connect refused")] * 2)
    fetcher = LlamaLogFetcher(cfg, runner=ssh)
    with pytest.raises(LlamaLogsError):
        await fetcher.fetch_once()
    with pytest.raises(LlamaLogsError):
        await fetcher.fetch_once()
    st = fetcher.status()
    assert st["last_error"] == "ssh: connect refused"
    assert st["ssh_errors_total"] == 0  # non-transport SSH rc != 0 is not an ssh error
    assert st["buffer_lines"] == 0
    await fetcher.aclose()


async def test_run_loop_gated_by_server_state(tmp_path):
    cfg = make_cfg(tmp_path, fetch_interval_s=0.02)
    ssh = FakeSsh([(0, "x\n-- cursor: s=A\n", "")])
    fetcher = LlamaLogFetcher(cfg, runner=ssh)
    fetcher.set_gate(lambda: False)  # server off: nothing to fetch

    task = asyncio.create_task(fetcher.run())
    await asyncio.sleep(0.08)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert ssh.calls == []  # never fetched while gated off
    assert fetcher.status()["lines_total"] == 0
    await fetcher.aclose()


async def test_run_loop_polls_and_survives_errors(tmp_path):
    cfg = make_cfg(tmp_path, fetch_interval_s=0.02)
    ssh = FakeSsh(
        [
            (0, "first\n-- cursor: s=A\n", ""),
            (1, "", "boom"),          # fetch fails -> loop must continue
            (0, "second\n-- cursor: s=B\n", ""),
        ]
    )
    fetcher = LlamaLogFetcher(cfg, runner=ssh)
    fetcher.set_gate(lambda: True)

    task = asyncio.create_task(fetcher.run())
    for _ in range(200):
        await asyncio.sleep(0.01)
        if len(fetcher.recent()) == 2:
            break
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    assert fetcher.recent() == ["first", "second"]
    st = fetcher.status()
    assert st["lines_total"] == 2
    assert st["last_error"] is None  # last fetch succeeded
    await fetcher.aclose()


async def test_recent_subset(tmp_path):
    cfg = make_cfg(tmp_path)
    lines = "\n".join(f"line {i}" for i in range(5)) + "\n-- cursor: s=A\n"
    fetcher = LlamaLogFetcher(cfg, runner=FakeSsh([(0, lines, "")]))
    await fetcher.fetch_once()
    assert fetcher.recent(2) == ["line 3", "line 4"]
    assert fetcher.recent(0) == []
    assert len(fetcher.recent(None)) == 5
    await fetcher.aclose()


async def test_file_rotation(tmp_path):
    cfg = make_cfg(tmp_path, max_file_mib=0.001)  # ~1048 bytes
    # 30 lines x 61 bytes ≈ 1830 bytes: exactly one rotation
    lines = "\n".join("X" * 60 for _ in range(30)) + "\n-- cursor: s=A\n"
    fetcher = LlamaLogFetcher(cfg, runner=FakeSsh([(0, lines, "")]))
    await fetcher.fetch_once()
    await fetcher.aclose()

    log_path = tmp_path / "data" / "llama-server.log"
    backup = tmp_path / "data" / "llama-server.log.1"
    assert backup.exists()
    assert log_path.stat().st_size < backup.stat().st_size
    assert fetcher.status()["rotations"] == 1


async def test_ring_buffer_keeps_memory_cap(tmp_path):
    cfg = make_cfg(tmp_path, max_lines_memory=10)
    lines = "\n".join(f"line {i}" for i in range(25)) + "\n-- cursor: s=A\n"
    fetcher = LlamaLogFetcher(cfg, runner=FakeSsh([(0, lines, "")]))
    await fetcher.fetch_once()
    recent = fetcher.recent()
    assert len(recent) == 10
    assert recent[0] == "line 15" and recent[-1] == "line 24"
    assert fetcher.status()["lines_total"] == 25
    await fetcher.aclose()


async def test_admin_route(app_env):
    app, client = app_env
    app["cfg"].proxy.master_api_key = "mkey"

    # disabled / not wired up: explicit hint
    resp = await client.get("/admin/llama-logs", headers={"Authorization": "Bearer mkey"})
    assert resp.status == 200
    body = await resp.json()
    assert body["enabled"] is False

    # non-master is rejected
    resp = await client.get("/admin/llama-logs")
    assert resp.status == 403

    # wired up: lines + status are served
    cfg = make_cfg(Path(app["cfg"].usage.data_dir).parent)
    lines = "boot ok\nprompt eval 300 tok\n-- cursor: s=A\n"
    app["llama_logs"] = LlamaLogFetcher(cfg, runner=FakeSsh([(0, lines, "")]))
    await app["llama_logs"].fetch_once()
    resp = await client.get("/admin/llama-logs?n=10", headers={"Authorization": "Bearer mkey"})
    assert resp.status == 200
    body = await resp.json()
    assert body["enabled"] is True
    assert body["lines"] == ["boot ok", "prompt eval 300 tok"]
    assert body["state"]["buffer_lines"] == 2
    assert body["state"]["cursor_set"] is True
    await app["llama_logs"].aclose()
