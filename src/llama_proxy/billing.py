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
import secrets
import time
from datetime import date, datetime, timedelta
from pathlib import Path

from .config import PvConfig
from .pv import PVService, SoCSource
from .store import atomic_write_json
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


def surplus_days(
    quota_wh: float,
    used_wh: float,
    expected: dict[str, float],
    days: int,
    start_date: date,
) -> list[dict]:
    """Expected available (PV-priced) Wh per user and day — the display plan.

    ``quota_wh`` is the daily quota (Wh/day) of the current window,
    ``used_wh`` the total already consumed in that window, ``expected``
    the users' expected daily consumption (Wh/day, e.g. the 7-day
    average). Today gets the REMAINING quota of the window, later days
    the full daily quota (it is re-decided at every 05:00 — these are
    expectations, not promises).

    The quota is split over the users exactly like the real settlement
    (small consumers first); a user with no consumption data shows 0
    (their expectation is 0). When nobody has data yet the quota is
    split equally.
    """
    users = sorted(expected)
    any_data = any(v > 0 for v in expected.values())
    out: list[dict] = []
    for off in range(max(1, days)):
        d = start_date + timedelta(days=off)
        remaining = max(0.0, quota_wh - used_wh) if off == 0 else max(0.0, quota_wh)
        per: dict[str, float] = {}
        if users and any_data:
            rem = remaining
            for u in sorted(users, key=lambda u: (expected[u], u)):
                give = min(expected[u], rem)
                per[u] = give
                rem -= give
        elif users:
            share = remaining / len(users)
            per = {u: share for u in users}
        out.append(
            {
                "date": d.isoformat(),
                "remaining_wh": round(remaining, 1),
                "per_user": {u: round(v, 1) for u, v in per.items()},
            }
        )
    return out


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
    usage/maintenance). Events older than 30 days are pruned — but BEFORE
    that their window is "settled" (per-user Wh + cost) into a permanent
    archive (``settled``), so monthly and all-time bookkeeping (open
    balance) survive the pruning. The 30-day retention also covers the
    30-day Solar/Netz chart.
    """

    EVENT_RETENTION_S = 30 * 86400
    WINDOW_RETENTION = 35  # safety cap for unsettled windows

    def __init__(self, cfg: PvConfig, data_dir: str | Path) -> None:
        self.cfg = cfg
        self._path = Path(data_dir) / "costs.json"
        self._events: list[dict] = []  # {"u": user, "ts": int, "wh": float}
        self._windows: dict[str, dict] = {}
        # settled archive: window key -> {user: {"wh", "cheap_wh", "cost_eur"}}
        self._settled: dict[str, dict] = {}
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
                    for key, row in loaded.get("settled", {}).items():
                        if isinstance(key, str) and isinstance(row, dict):
                            clean = {}
                            for u, vals in row.items():
                                if (
                                    isinstance(u, str)
                                    and isinstance(vals, dict)
                                    and isinstance(vals.get("cost_eur"), (int, float))
                                ):
                                    clean[u] = {
                                        "wh": float(vals.get("wh", 0.0)),
                                        "cheap_wh": float(vals.get("cheap_wh", 0.0)),
                                        "cost_eur": float(vals["cost_eur"]),
                                    }
                            if clean:
                                self._settled[key] = clean
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("could not load cost ledger: %s", exc)

    def flush(self) -> None:
        try:
            atomic_write_json(
                self._path,
                {
                    "version": 1,
                    "events": self._events,
                    "windows": self._windows,
                    "settled": self._settled,
                },
            )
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
        # settle every window that has left the retention (archive its
        # per-user values, then drop events + quota state)
        for key in sorted(self._windows.keys()):
            try:
                ws = _window_start_dt(key)
            except ValueError:
                self._windows.pop(key, None)
                continue
            if now_ts - ws.timestamp() >= self.EVENT_RETENTION_S:
                self._settle_window(key)
        # events older than the retention (their windows are settled above)
        self._events = [e for e in self._events if e["ts"] >= cutoff]
        # safety cap: never keep more than WINDOW_RETENTION unsettled windows
        if len(self._windows) > self.WINDOW_RETENTION:
            keys = sorted(self._windows.keys())
            for k in keys[: len(self._windows) - self.WINDOW_RETENTION]:
                self._settle_window(k)

    def _settle_window(self, key: str) -> None:
        """Archive one finished window permanently and drop it.

        The per-user values (Wh, quota-covered Wh, cost) are kept forever
        in ``_settled`` — that is the open-balance baseline, so month and
        all-time totals survive the event pruning. Idempotent: an already
        settled window only gets its events/state removed.
        """
        if key not in self._settled:
            used = self.window_used(key)
            alloc = self.settle(key)
            row: dict[str, dict] = {}
            for u, wh in used.items():
                cheap = alloc.get(u, 0.0)
                row[u] = {
                    "wh": round(wh, 1),
                    "cheap_wh": round(cheap, 1),
                    "cost_eur": round(self._user_cost(wh, cheap), 4),
                }
            if row:
                self._settled[key] = row
        try:
            ws = _window_start_dt(key)
            we = ws + timedelta(days=1)
            self._events = [
                e for e in self._events
                if not (ws <= datetime.fromtimestamp(e["ts"], TZ) < we)
            ]
        except ValueError:
            pass
        self._windows.pop(key, None)
        self._dirty = True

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

    def _user_cost(self, used_wh: float, cheap_wh: float) -> float:
        """Cost (EUR) of one user's window: quota share at PV price,
        the rest at the grid price."""
        cheap_wh = min(max(0.0, cheap_wh), used_wh)
        return (
            cheap_wh / 1000.0 * self.cfg.price_pv_eur_kwh
            + max(0.0, used_wh - cheap_wh) / 1000.0 * self.cfg.price_grid_eur_kwh
        )

    # -- costs over calendar months / all time ---------------------------------

    def _all_window_keys(self) -> list[str]:
        """Every window key with events, quota state OR settled values."""
        keys = set(self._settled.keys()) | set(self._windows.keys())
        for ev in self._events:
            keys.add(window_key_for(datetime.fromtimestamp(ev["ts"], TZ)))
        return sorted(keys)

    def _costs_where(self, pred) -> dict[str, float]:
        """Per-user cost (EUR) over all windows matching ``pred(key)``
        (settled archive + live windows)."""
        out: dict[str, float] = {}
        for key in self._all_window_keys():
            if not pred(key):
                continue
            row = self._settled.get(key)
            if row is not None:
                for u, vals in row.items():
                    out[u] = out.get(u, 0.0) + vals["cost_eur"]
            else:
                used = self.window_used(key)
                alloc = self.settle(key)
                for u, wh in used.items():
                    out[u] = out.get(u, 0.0) + self._user_cost(wh, alloc.get(u, 0.0))
        return {u: round(v, 3) for u, v in sorted(out.items())}

    def month_costs(self, month: str | None = None) -> dict[str, float]:
        """Per-user cost (EUR) for one calendar month (``YYYY-MM``).

        A 05:00→05:00 window belongs to the month of its 05:00 start —
        the same clock the quota is decided on.
        """
        month = month or now_local().strftime("%Y-%m")
        return self._costs_where(lambda k: k[:7] == month)

    def total_costs(self) -> dict[str, float]:
        """Per-user cost (EUR) over ALL recorded windows (the open balance
        baseline)."""
        return self._costs_where(lambda k: True)

    # -- chart series ------------------------------------------------------------

    def daily_energy(self, days: int, user: str | None = None) -> list[dict]:
        """Solar/grid split per window day for the last ``days`` days.

        Each 05:00→05:00 window is attributed to the date of its 05:00
        start (the quota clock, not the calendar midnight). ``solar_wh``
        is the quota-covered (PV-priced) share, ``grid_wh`` the rest.
        ``user=None`` sums over all users (admin view). Works for the full
        30-day span because pruned windows live on in the settled archive.
        """
        cutoff = (now_local() - timedelta(days=days)).date()
        rows: list[dict] = []
        for key in self._all_window_keys():
            try:
                d = date.fromisoformat(key)
            except ValueError:
                continue
            if d < cutoff:
                continue
            row = self._settled.get(key)
            if row is not None:
                if user is not None:
                    vals = row.get(user)
                    if vals is None:
                        continue
                    solar, grid = vals["cheap_wh"], max(0.0, vals["wh"] - vals["cheap_wh"])
                else:
                    solar = sum(v["cheap_wh"] for v in row.values())
                    grid = sum(max(0.0, v["wh"] - v["cheap_wh"]) for v in row.values())
            else:
                used = self.window_used(key)
                alloc = self.settle(key)
                if user is not None:
                    u_wh = used.get(user, 0.0)
                    a_wh = alloc.get(user, 0.0)
                else:
                    u_wh = sum(used.values())
                    a_wh = sum(alloc.values())
                if u_wh <= 0 and a_wh <= 0:
                    continue
                solar, grid = a_wh, max(0.0, u_wh - a_wh)
            if solar <= 0 and grid <= 0:
                continue
            rows.append(
                {
                    "date": key,
                    "solar_wh": round(solar, 1),
                    "grid_wh": round(grid, 1),
                }
            )
        return rows

    # -- expectations ------------------------------------------------------------

    def expected_daily_wh(self, days: int = 7) -> dict[str, float]:
        """Per-user expected daily consumption (Wh): average over the last
        ``days`` days of recorded energy events."""
        cutoff = time.time() - days * 86400
        sums: dict[str, float] = {}
        for ev in self._events:
            if ev["ts"] >= cutoff:
                sums[ev["u"]] = sums.get(ev["u"], 0.0) + ev["wh"]
        return {u: v / days for u, v in sorted(sums.items())}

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
            return self._user_cost(used_wh, cheap_wh)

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
# Payment book (manual entries, admin bookkeeping)
# ---------------------------------------------------------------------------


class PaymentBook:
    """Manually entered user payments (admin panel bookkeeping).

    Persisted to ``data/payments.json`` with an atomic write, and flushed
    IMMEDIATELY on every change (a payment is entered deliberately and
    must survive a crash seconds later). Corrections happen by deleting
    the entry (``remove``) — the book is append-mostly by design.
    """

    def __init__(self, data_dir: str | Path) -> None:
        self._path = Path(data_dir) / "payments.json"
        self._payments: list[dict] = []
        self._dirty = False
        self._load()

    def _load(self) -> None:
        try:
            if self._path.is_file():
                with self._path.open("r", encoding="utf-8") as fh:
                    loaded = json.load(fh)
                if isinstance(loaded, dict):
                    for p in loaded.get("payments", []):
                        if (
                            isinstance(p, dict)
                            and isinstance(p.get("user"), str)
                            and isinstance(p.get("amount_eur"), (int, float))
                        ):
                            self._payments.append(
                                {
                                    "id": str(p.get("id") or "p_unknown"),
                                    "user": p["user"],
                                    "amount_eur": float(p["amount_eur"]),
                                    "date": str(p.get("date") or ""),
                                    "note": str(p.get("note") or ""),
                                    "created_at": str(p.get("created_at") or ""),
                                }
                            )
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("could not load payment book: %s", exc)

    def flush(self) -> None:
        try:
            atomic_write_json(
                self._path, {"version": 1, "payments": self._payments}
            )
            self._dirty = False
        except OSError as exc:
            log.warning("payment book flush failed: %s", exc)

    def add(self, user: str, amount_eur: float, date: str, note: str = "") -> dict:
        """Record one payment and persist it immediately."""
        p = {
            "id": "p_" + secrets.token_hex(4),
            "user": user,
            "amount_eur": round(float(amount_eur), 2),
            "date": date,
            "note": note,
            "created_at": now_local().isoformat(timespec="seconds"),
        }
        self._payments.append(p)
        self._dirty = True
        self.flush()
        return p

    def remove(self, payment_id: str) -> bool:
        """Delete one payment by id (corrections). Returns True if found."""
        before = len(self._payments)
        self._payments = [p for p in self._payments if p["id"] != payment_id]
        if len(self._payments) != before:
            self._dirty = True
            self.flush()
            return True
        return False

    def list(self) -> list[dict]:
        """All payments, newest first (date, then created_at)."""
        return sorted(
            self._payments,
            key=lambda p: (p["date"], p["created_at"], p["id"]),
            reverse=True,
        )

    def totals(self, month: str | None = None) -> dict[str, dict]:
        """Per-user payment sums: ``month_eur`` (current ``YYYY-MM``) and
        ``total_eur`` (all time)."""
        month = month or now_local().strftime("%Y-%m")
        out: dict[str, dict] = {}
        for p in self._payments:
            row = out.setdefault(p["user"], {"month_eur": 0.0, "total_eur": 0.0})
            row["total_eur"] += p["amount_eur"]
            if p["date"][:7] == month:
                row["month_eur"] += p["amount_eur"]
        return out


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
