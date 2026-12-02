"""Strom & PV endpoints (phase 4): quota status, forecast, manual refresh.

  * GET  /pv/status   — any valid identity (key or LAN fallback): current
                        5:00→5:00 window, quota, SoC, 3-day forecast,
                        per-user costs for the master (else own costs only)
  * GET  /pv/forecast — any valid identity: hourly Wh series (?hours=N)
  * POST /admin/pv/refresh — master key: force-refresh weather + SoC and
                        re-set the current window's quota

The whole feature is opt-in ([pv] enabled = true); when disabled these
endpoints answer 503 so the UI can show a hint instead of stale data.
"""
from __future__ import annotations

from aiohttp import web

from .auth import token_from_header
from .billing import CostLedger, QuotaService, window_start_for
from .pv import PVService
from .routes_openai import err
from .routes_web import resolve_web_identity
from .timeutil import now_local

_KEY_HEADER = "Authorization"

_NO_PV_MESSAGE = "PV-Dienst ist deaktiviert ([pv] enabled = false in der Config)"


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
    """Current quota window: quota, my split (cheap/grid/cost), SoC, forecast."""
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
    # 3-day forecast (the quota horizon) — daily totals for the UI bars
    ws = window_start_for(now)
    body["forecast"] = {
        "ok": pv.ok,
        "last_update": pv.last_update,
        "last_error": pv.last_error,
        "daily": pv.daily_wh(ws, app["cfg"].pv.forecast_days),
    }
    # per-user detail only for the master (privacy like /admin/usage)
    if not ident.master:
        del body["all"]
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


def setup(app: web.Application) -> None:
    app.router.add_get("/pv/status", pv_status)
    app.router.add_get("/pv/forecast", pv_forecast)
    app.router.add_post("/admin/pv/refresh", pv_refresh)
