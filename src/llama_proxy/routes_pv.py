"""Strom & PV endpoints (phase 4): quota status, forecast, bookkeeping.

  * GET  /pv/status   — any valid identity (key or LAN fallback): current
                        5:00→5:00 window, quota, SoC, 3-day forecast,
                        the 3-day surplus plan (available quota per user),
                        monthly costs, bookkeeping for the master
  * GET  /pv/forecast — any valid identity: hourly Wh series (?hours=N)
  * GET  /pv/energy   — any valid identity: Solar/Netz split per day
                        (?days=30; master gets the all-user sum, everyone
                        else their own)
  * POST /admin/pv/refresh — master key: force-refresh weather + SoC and
                        re-set the current window's quota
  * POST /admin/payments  — master key: record one manual user payment
  * DELETE /admin/payments/<id> — master key: remove a payment entry

The whole feature is opt-in ([pv] enabled = true); when disabled these
endpoints answer 503 so the UI can show a hint instead of stale data.
"""
from __future__ import annotations

import json
import math
import re

from aiohttp import web

from .auth import token_from_header
from .billing import (
    CostLedger,
    PaymentBook,
    QuotaService,
    surplus_days,
    window_key_for,
    window_start_for,
)
from .pv import PVService
from .routes_openai import err
from .routes_web import resolve_web_identity
from .timeutil import now_local

_KEY_HEADER = "Authorization"

_NO_PV_MESSAGE = "PV-Dienst ist deaktiviert ([pv] enabled = false in der Config)"

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _disabled() -> web.Response:
    return web.json_response({"enabled": False, "message": _NO_PV_MESSAGE}, status=503)


def _ident(request: web.Request):
    app = request.app
    token = token_from_header(request.headers.get(_KEY_HEADER, ""))
    return resolve_web_identity(app["auth"], app["cfg"], token, request.remote)


def _auth_error() -> web.Response:
    return err(
        "kein Key – bitte anmelden (Key wird lokal im Browser gespeichert) "
        "oder aus dem LAN abrufen",
        401,
        login_required=True,
    )


def _master(request: web.Request) -> bool:
    ident = _ident(request)
    return ident is not None and ident.master


async def pv_status(request: web.Request) -> web.Response:
    """Current quota window: quota, my split (cheap/grid/cost), SoC,
    3-day surplus plan, monthly costs, bookkeeping (master)."""
    app = request.app
    if app.get("ledger") is None:
        return _disabled()
    ident = _ident(request)
    if ident is None:
        return _auth_error()
    ledger: CostLedger = app["ledger"]
    pv: PVService = app["pv"]
    soc = app["soc"]
    now = now_local()
    body = {
        "enabled": True,
        "user": ident.name,
        "master": ident.master,
        **ledger.status(ident.name, now),
    }
    # SoC reading (fresh value + source + last update)
    body["soc"] = {
        "pct": soc.soc_pct,
        "ok": soc.ok,
        "source": soc.source,
        "at": soc.last_update,
        "error": soc.last_error,
        "configured": soc.configured(),
    }
    # 3-day forecast (the quota horizon) — daily totals for the UI
    ws = window_start_for(now)
    body["forecast"] = {
        "ok": pv.ok,
        "last_update": pv.last_update,
        "last_error": pv.last_error,
        "daily": pv.daily_wh(ws, app["cfg"].pv.forecast_days),
    }
    # 3-day surplus plan: available (PV-priced) quota per user and day.
    # Day 0 is the CURRENT window (it ends tomorrow 05:00) with its
    # REMAINING quota; later days the full daily quota. Split over users
    # like the real settlement (small consumers first), based on the
    # expected daily consumption (7-day average).
    wkey = window_key_for(now)
    w = ledger.get_quota(wkey) or {}
    used_total = sum(ledger.window_used(wkey).values())
    plan = surplus_days(
        quota_wh=float(w.get("quota_wh", 0.0)),
        used_wh=used_total,
        expected=ledger.expected_daily_wh(),
        days=app["cfg"].pv.forecast_days,
        start_date=ws.date(),
    )
    if not ident.master:
        for day in plan:
            day["per_user"] = {ident.name: day["per_user"].get(ident.name, 0.0)}
    body["surplus"] = plan
    # monthly costs (Anton: "immer für den Monat aufsummiert")
    month = now.strftime("%Y-%m")
    mcost = ledger.month_costs()
    body["monthly"] = {
        "month": month,
        "me_eur": round(mcost.get(ident.name, 0.0), 2),
    }
    # per-user detail only for the master (privacy like /admin/usage)
    if not ident.master:
        del body["all"]
    else:
        body["monthly"]["by_user"] = mcost
        book: PaymentBook = app["payments"]
        ptot = book.totals()
        tcost = ledger.total_costs()
        # every known user shows up (zero values), so the payment form
        # always has a user to pick — even before any cost/payment exists
        names = sorted(
            set(tcost)
            | set(ptot)
            | set(mcost)
            | {u.name for u in app["keys"].list()}
        )
        body["bookkeeping"] = {
            "month": month,
            "users": {
                u: {
                    "cost_month_eur": round(mcost.get(u, 0.0), 2),
                    "paid_month_eur": round(ptot.get(u, {}).get("month_eur", 0.0), 2),
                    "open_eur": round(
                        tcost.get(u, 0.0) - ptot.get(u, {}).get("total_eur", 0.0), 2
                    ),
                }
                for u in names
            },
            "payments": book.list()[:10],
        }
    return web.json_response(body)


async def pv_forecast(request: web.Request) -> web.Response:
    """Hourly PV forecast (Wh per hour, oldest first)."""
    app = request.app
    if app.get("pv") is None:
        return _disabled()
    ident = _ident(request)
    if ident is None:
        return _auth_error()
    pv: PVService = app["pv"]
    try:
        hours = int(request.query.get("hours", 48))
    except (TypeError, ValueError):
        hours = 48
    hours = max(1, min(168, hours))  # 168 h = 7 days max
    now = now_local()
    return web.json_response(
        {
            "ok": pv.ok,
            "last_update": pv.last_update,
            "last_error": pv.last_error,
            "hours": pv.next_hours(hours, now),
        }
    )


async def pv_energy(request: web.Request) -> web.Response:
    """Solar/Netz split per window day (Anton: 30-day bar chart).

    Non-master: their own days. Master: the sum over all users (admin
    view). ``?days=`` clamped to 7..90.
    """
    app = request.app
    if app.get("ledger") is None:
        return _disabled()
    ident = _ident(request)
    if ident is None:
        return _auth_error()
    ledger: CostLedger = app["ledger"]
    try:
        days = int(request.query.get("days", 30))
    except (TypeError, ValueError):
        days = 30
    days = max(7, min(90, days))
    user = None if ident.master else ident.name
    return web.json_response(
        {
            "days": days,
            "scope": "all" if user is None else user,
            "rows": ledger.daily_energy(days, user),
        }
    )


async def pv_refresh(request: web.Request) -> web.Response:
    """POST (master): force-refresh weather + SoC, re-set current quota."""
    app = request.app
    if app.get("quota") is None:
        return _disabled()
    if not _master(request):
        return err("master API key required", 403)
    quota: QuotaService = app["quota"]
    await app["pv"].refresh()
    await app["soc"].get()
    q = await quota.set_current_quota(force=True, reason="manual")
    return web.json_response(
        {
            "ok": True,
            "pv": {"ok": app["pv"].ok, "error": app["pv"].last_error},
            "soc": {
                "pct": app["soc"].soc_pct,
                "ok": app["soc"].ok,
                "error": app["soc"].last_error,
            },
            "quota": q,
        }
    )


async def payment_add(request: web.Request) -> web.Response:
    """POST (master): record one manual user payment.

    Body: {"user": str, "amount_eur": number > 0,
           "date": "YYYY-MM-DD" (default: today), "note": str (optional)}
    """
    app = request.app
    if app.get("payments") is None:
        return _disabled()
    if not _master(request):
        return err("master API key required", 403)
    try:
        body = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        return err("body must be valid JSON", 400)
    if not isinstance(body, dict):
        return err("body must be a JSON object", 400)
    name = str(body.get("user", "")).strip()
    if not name:
        return err("field 'user' is required", 400)
    try:
        amount = float(body.get("amount_eur"))
    except (TypeError, ValueError):
        return err("field 'amount_eur' must be a number", 400)
    if not math.isfinite(amount) or amount <= 0:
        return err("field 'amount_eur' must be > 0", 400)
    pdate = str(body.get("date") or now_local().strftime("%Y-%m-%d")).strip()
    if not _DATE_RE.match(pdate):
        return err("field 'date' must be YYYY-MM-DD", 400)
    note = str(body.get("note") or "").strip()[:200]
    book: PaymentBook = app["payments"]
    payment = book.add(name, amount, pdate, note)
    return web.json_response({"ok": True, "payment": payment})


async def payment_remove(request: web.Request) -> web.Response:
    """DELETE (master): remove one payment entry (corrections)."""
    app = request.app
    if app.get("payments") is None:
        return _disabled()
    if not _master(request):
        return err("master API key required", 403)
    pid = request.match_info.get("id", "")
    book: PaymentBook = app["payments"]
    if not book.remove(pid):
        return err("payment not found", 404)
    return web.json_response({"ok": True})


def setup(app: web.Application) -> None:
    app.router.add_get("/pv/status", pv_status)
    app.router.add_get("/pv/forecast", pv_forecast)
    app.router.add_get("/pv/energy", pv_energy)
    app.router.add_post("/admin/pv/refresh", pv_refresh)
    app.router.add_post("/admin/payments", payment_add)
    app.router.add_delete("/admin/payments/{id}", payment_remove)
