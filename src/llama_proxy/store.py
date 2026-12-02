"""Crash-safe persistence helpers.

All data files (usage, cost ledger, PV series, keys, payments) are written
as "temp file in the same directory + fsync + atomic rename": a power loss
or a killed process mid-write always leaves either the complete OLD file or
the complete NEW file behind - never a torn file. ``os.replace`` is atomic
on POSIX and the temp file lives on the same filesystem (same directory),
so the rename itself cannot fail. The data directory sits OUTSIDE the git
checkout, so ``git reset --hard`` / ``pip install`` / reboots never touch
it.
"""
from __future__ import annotations

import json
import os
from pathlib import Path


def atomic_write_json(path: Path, payload: object) -> None:
    """Write ``payload`` as JSON to ``path`` without ever corrupting it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
