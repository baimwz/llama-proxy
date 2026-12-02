"""Stromkosten-Kontingent: 5:00→5:00 windows, per-user energy events,
quota from the 3-day PV/battery forecast, costs at PV vs. grid price.

Model (Anton 27.11.):
  * the house battery (30 kWh) charges to a target SoC (50 %) by 05:00;
    the household needs a fixed amount per day (12 kWh)
  * the 3-day forecast surplus is the pool:
        pool = max(0, SoC_start + PV(3 days) - 3·household - SoC_target)
    sanity factor 0.7 -> safe pool; divided by 3 -> daily quota (Wh)
  * consumption inside a 5:00→5:00 window is billed at the PV price as
    long as the daily quota lasts; the remainder at the grid price
  * allocation when the quota is exhausted: small consumers first
    (ascending order), the big ones get what is left
  * the quota is set once per window (at 05:00, plus a catch-up on
    startup if the window has no quota yet); "Nur ab jetzt Kosten" —
    no backfill of history

The window boundary 05:00 is LOCAL wall clock (Europe/Berlin, DST-aware
via zoneinfo). Event timestamps are unix seconds; window assignment goes
through the local date of the event instant.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from datetime import datetime, timedelta
from pathlib import Path

from .config import PvConfig
from .pv import PVService, SoCSource
from .timeutil import TZ, now_local

log = logging.getLogger("llama_proxy.billing")

QUOTA_HOUR = 5  # windows run 05:00 -> 05:00 (local time)


def window_start_for(dt: datetime) -> datetime:
    """The 05:00 that opened the current window (local wall clock)."""
    start = dt.replace(hour=QUOTA_HOUR, minute=0, second=0, microsecond=0)
    if dt < start:
        start -= timedelta(days=1)
    return start


def window_key_for(dt: datetime) -> str:
    """Stable key of the window containing ``dt`` (local date of 05:00)."""
    return window_start_for(dt).date().isoformat()


# ---------------------------------------------------------------------------
# Pure quota math (unit-testable, no I/O)
# ---------------------------------------------------------------------------


def compute_quota(soc_pct: float, pv_wh: float, cfg: PvConfig) -> dict:
    """Daily quota (Wh) from the 3-day surplus, per Anton's formula.

    ``pv_wh`` is the forecast solar yield of the next
    ``cfg.forecast_days`` days (Wh). Example (30 kWh battery):
      SoC 70 % + PV 43 kWh - 3×12 kWh - 50 % target = +13 kWh pool
      -> ×0.7 safety -> /3 days = 3.03 kWh quota per day.
    """
    battery_kwh = cfg.battery_kwh
    soc_start_kwh = battery_kwh * soc_pct / 100.0
    soc_target_kwh = battery_kwh * cfg.soc_target_pct / 100.0
    household_kwh = cfg.household_kwh_day * cfg.forecast_days
    pv_kwh = pv_wh / 1000.0
    pool_kwh = max(
        0.0, soc_start_kwh + pv_kwh - household_kwh - soc_target_kwh
    )
    pool_safe_kwh = pool_kwh * cfg.safety_factor
    quota_wh = pool_safe_kwh * 1000.0 / max(1, cfg.forecast_days)
    return {
        "soc_pct": round(soc_pct, 1),
        "soc_start_kwh": round(soc_start_kwh, 3),
        "soc_target_kwh": round(soc_target_kwh, 3),
        "pv_wh": round(pv_wh, 1),
        "household_kwh": round(household_kwh, 3),
        "pool_kwh": round(pool_kwh, 3),
        "pool_safe_kwh": round(pool_safe_kwh, 3),
        "quota_wh": round(quota_wh, 1),
    }


def allocate_quota(used_wh: dict[str, float], quota_wh: float) -> dict[str, float]:
    """Split the daily quota over consumers — small ones first.

    ``used_wh``: user -> total Wh consumed in the window. Returns
    user -> Wh covered by the (cheap) quota. Anton's example: quota
    2 kWh, usage 100 / 300 / 2000 Wh -> the 2000 Wh user gets
    1600 Wh cheap + 400 Wh at grid price.
    """
    cheap = {user: 0.0 for user in used_wh}
    if quota_wh <= 0 or not used_wh:
        return cheap
    remaining = quota_wh
    # ascending by consumption (name as tie-breaker -> deterministic)
    for user, wh in sorted(used_wh.items(), key=lambda kv: (kv[1], kv[0])):
        give = min(wh, remaining)
        cheap[user] = give
        remaining -= give
        if remaining <= 0:
            break
    return cheap


# ---------------------------------------------------------------------------
# Cost ledger (energy events + window quotas, persistent)
# ---------------------------------------------------------------------------


class CostLedger:
    """Timestamped per-user energy events (Wh) + per-window quota state.

    Persisted to ``data/costs.json`` (atomic write, same pattern as
    usage/maintenance). Events older than 14 days and windows older than
    8 are pruned.
    """

    EVENT_RETENTION_S = 14 * 86400
    WINDOW_RETENTION = 8

    def __init__(self, cfg: PvConfig, data_dir: str | Path) -> None:
        self.cfg = cfg
        self._path = Path(data_dir) / "costs.json"
        self._events: list[dict] = []  # {"u": user, "ts": int, "wh": float}
        self._windows: dict[str, dict] = {}
        self._dirty = False
        self._last_flush = time.time()
        self._load()

    # -- persistence ---------------------------------------------------------

    def _load(self) -> None:
        try:
            if self._path.is_file():
                with self._path.open("r", encoding="utf-8") as fh:
                    loaded = json.load(fh)
                if isinstance(loaded, dict):
                    for ev in loaded.get("events", []):
                        if (
                            isinstance(ev, dict)
                            and isinstance(ev.get("u"), str)
                            and isinstance(ev.get("wh"), (int, float))
                        ):
                            self._events.append(
                                {"u": ev["u"], "ts": float(ev.get("ts", 0)), "wh": float(ev["wh"])}
                            )
                    for key, w in loaded.get("windows", {}).items():
                        if isinstance(key, str) and isinstance(w, dict):
                            self._windows[key] = w
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("could not load cost ledger: %s", exc)

    def flush(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(".json.tmp")
            with tmp.open("w", encoding="utf-8") as fh:
                json.dump(
                    {"version": 1, "events": self._events, "windows": self._windows},
                    fh,
                )
            os.replace(tmp, self._path)
            self._dirty = False
            self._last_flush = time.time()
        except OSError as exc:
            log.warning("cost ledger flush failed: %s", exc)

    async def flush_loop(self) -> None:
        while True:
            await asyncio.sleep(60)
            if self._dirty:
                await asyncio.to_thread(self.flush)

    # -- events ---------------------------------------------------------------

    def record(self, user: str, energy_wh: float, ts: float | None = None) -> None:
        """Book one energy event (a finished job or an attributed idle share).

        Synchronous on purpose — called from the usage accounting path.
        """
        if energy_wh is None or energy_wh <= 0:
            return
        ts = float(ts if ts is not None else time.time())
        self._events.append({"u": user, "ts": ts, "wh": float(energy_wh)})
        self._dirty = True
        self._prune(ts)

    def _prune(self, now_ts: float) -> None:
        cutoff = now_ts - self.EVENT_RETENTION_S
        self._events = [e for e in self._events if e["ts"] >= cutoff]
        # keep only the newest WINDOW_RETENTION windows
        if len(self._windows) > self.WINDOW_RETENTION:
            keys = sorted(self._windows.keys())
            for k in keys[: len(self._windows) - self.WINDOW_RETENTION]:
                del self._windows[k]

    def window_used(self, key: str) -> dict[str, float]:
        """Per-user Wh sum for one window (key = local date of 05:00)."""
        ws = _window_start_dt(key)
        we = ws + timedelta(days=1)
        out: dict[str, float] = {}
        for ev in self._events:
            dt = datetime.fromtimestamp(ev["ts"], TZ)
            if ws <= dt < we:
                out[ev["u"]] = out.get(ev["u"], 0.0) + ev["wh"]
        return out

    # -- quota state -----------------------------------------------------------

    def set_quota(self, key: str, quota: dict) -> None:
        self._windows[key] = {
            "start": _window_start_dt(key).isoformat(),
            **quota,
        }
        self._dirty = True

    def has_quota(self, key: str) -> bool:
        return key in self._windows and self._windows[key].get("quota_wh") is not None

    def get_quota(self, key: str) -> dict | None:
        return self._windows.get(key)

    # -- settlement / status -----------------------------------------------------

    def settle(self, key: str) -> dict[str, float]:
        """Cheap (quota-covered) Wh per user for a window — small ones first.

        Recomputed from the events (cheap: the list is small); the result
        is stored with the window for transparency.
        """
        w = self._windows.get(key)
        quota_wh = float(w.get("quota_wh", 0.0)) if w else 0.0
        used = self.window_used(key)
        alloc = allocate_quota(used, quota_wh)
        if w is not None and w.get("alloc") != alloc:
            w["alloc"] = alloc
            self._dirty = True
        return alloc

    def status(self, user: str | None, now: datetime | None = None) -> dict:
        """Current-window picture for the web/JSON API."""
        now = now or now_local()
        key = window_key_for(now)
        ws = window_start_for(now)
        w = self._windows.get(key) or {}
        used = self.window_used(key)
        alloc = self.settle(key)
        pv_price = self.cfg.price_pv_eur_kwh
        grid_price = self.cfg.price_grid_eur_kwh

        def _cost(used_wh: float, cheap_wh: float) -> float:
            cheap_wh = min(cheap_wh, used_wh)
            return (
                cheap_wh / 1000.0 * pv_price
                + max(0.0, used_wh - cheap_wh) / 1000.0 * grid_price
            )

        me = {
            "user": user or "",
            "used_wh": round(used.get(user, 0.0), 1),
            "cheap_wh": round(alloc.get(user, 0.0), 1),
            "grid_wh": round(max(0.0, used.get(user, 0.0) - alloc.get(user, 0.0)), 1),
            "cost_eur": round(_cost(used.get(user, 0.0), alloc.get(user, 0.0)), 3),
        }
        total_used = sum(used.values())
        total_cheap = sum(alloc.values())
        return {
            "window": {
                "key": key,
                "start": ws.isoformat(),
                "end": (ws + timedelta(days=1)).isoformat(),
            },
            "quota": {
                "wh": round(float(w.get("quota_wh", 0.0)), 1),
                "pool_kwh": w.get("pool_kwh"),
                "pool_safe_kwh": w.get("pool_safe_kwh"),
                "soc_start_pct": w.get("soc_pct"),
                "pv_3day_wh": w.get("pv_wh"),
                "set_at": w.get("set_at"),
                "source": w.get("source"),
                "set": key in self._windows,
            },
            "prices": {
                "pv_eur_kwh": pv_price,
                "grid_eur_kwh": grid_price,
            },
            "me": me,
            "all": {
                "used_wh": round(total_used, 1),
                "cheap_wh": round(total_cheap, 1),
                "grid_wh": round(max(0.0, total_used - total_cheap), 1),
                "cost_eur": round(_cost(total_used, total_cheap), 3),
                "by_user": {
                    u: {
                        "used_wh": round(v, 1),
                        "cheap_wh": round(alloc.get(u, 0.0), 1),
                        "grid_wh": round(max(0.0, v - alloc.get(u, 0.0)), 1),
                        "cost_eur": round(_cost(v, alloc.get(u, 0.0)), 3),
                    }
                    for u, v in sorted(used.items())
                },
            },
        }


def _window_start_dt(key: str) -> datetime:
    """Local 05:00 of a window key (local date string) as aware datetime."""
    d = datetime.fromisoformat(key)
    return d.replace(hour=QUOTA_HOUR, tzinfo=TZ)


# ---------------------------------------------------------------------------
# Quota service (05:00 rollover + catch-up, ties PV + SoC + ledger together)
# ---------------------------------------------------------------------------


class QuotaService:
    def __init__(
        self,
        cfg: PvConfig,
        pv: PVService,
        soc: SoCSource,
        ledger: CostLedger,
    ) -> None:
        self.cfg = cfg
        self.pv = pv
        self.soc = soc
        self.ledger = ledger

    async def set_current_quota(
        self,
        now: datetime | None = None,
        force: bool = False,
        reason: str = "",
    ) -> dict | None:
        """Set the quota of the current window (catch-up / rollover / manual).

        Uses the LATEST SoC reading and the 3-day PV forecast. Skipped
        (not overwritten) when the window already has a quota, unless
        ``force`` — the quota is a per-day decision, not a live gauge.
        """
        now = now or now_local()
        key = window_key_for(now)
        if not force and self.ledger.has_quota(key):
            return self.ledger.get_quota(key)
        soc_pct = await self.soc.get()
        ws = window_start_for(now)
        horizon = ws + timedelta(days=max(1, self.cfg.forecast_days))
        pv_wh = self.pv.total_wh(ws, horizon)
        q = compute_quota(soc_pct, pv_wh, self.cfg)
        q["set_at"] = now.isoformat(timespec="seconds")
        q["source"] = reason
        self.ledger.set_quota(key, q)
        log.info(
            "quota for window %s set (%s): %s Wh/day (SoC %.1f %%, PV 3d %s Wh)",
            key,
            reason or "set",
            q["quota_wh"],
            soc_pct,
            q["pv_wh"],
        )
        return self.ledger.get_quota(key)

    async def quota_loop(self) -> None:
        """Set the quota on startup (catch-up), then at every 05:00."""
        try:
            # fresh forecast BEFORE the first quota decision: the refresh
            # loop is a parallel task and the series may still be empty
            # (restart, first start) — otherwise the startup quota would
            # be computed from an empty series and stay 0 for the window.
            await self.pv.refresh()
            await self.set_current_quota(reason="startup")
        except Exception:  # noqa: BLE001 - the loop must survive
            log.exception("initial quota set failed")
        while True:
            now = now_local()
            next_start = window_start_for(now) + timedelta(days=1)
            delay = (next_start - now).total_seconds()
            await asyncio.sleep(max(5.0, delay))
            try:
                await self.set_current_quota(reason="05:00")
            except Exception:  # noqa: BLE001
                log.exception("quota rollover failed")
