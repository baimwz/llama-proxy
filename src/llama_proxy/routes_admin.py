"""Admin API (phase 2): manage user keys and read usage.

All endpoints require the master API key.
"""
from __future__ import annotations

import json

from aiohttp import web

from .keys import KeyStore
from .routes_openai import err


def _master(request: web.Request) -> bool:
    app = request.app
    cfg = app["cfg"]
    ident = app["auth"].resolve(request, cfg.proxy.master_api_key)
    return ident is not None and ident.master


def _keys(request: web.Request) -> KeyStore:
    return request.app["keys"]


async def keys_create(request: web.Request) -> web.Response:
    if not _master(request):
        return err("master API key required", 403)
    try:
        body = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        return err("body must be valid JSON", 400)
    if not isinstance(body, dict):
        return err("body must be a JSON object", 400)
    name = str(body.get("name", "")).strip()
    if not name:
        return err("field 'name' is required", 400)
    try:
        record, plaintext = _keys(request).create(
            name,
            priority=body.get("priority"),
            max_priority=body.get("max_priority"),
            requests_per_hour=body.get("requests_per_hour"),
            tokens_per_day=body.get("tokens_per_day"),
        )
    except ValueError as exc:
        return err(str(exc), 400)
    return web.json_response(
        {
            "name": record.name,
            "key": plaintext,  # shown exactly once
            "prefix": record.prefix,
            "priority": record.priority,
            "max_priority": record.max_priority,
            "requests_per_hour": record.requests_per_hour,
            "tokens_per_day": record.tokens_per_day,
        },
        status=201,
    )


async def keys_list(_request: web.Request) -> web.Response:
    if not _master(_request):
        return err("master API key required", 403)
    links = _request.app["access_links"]
    return web.json_response(
        {
            "users": [
                {**vars(u), "access_links": len(links.active(u.name))}
                for u in _keys(_request).list()
            ]
        }
    )


async def keys_update(request: web.Request) -> web.Response:
    if not _master(request):
        return err("master API key required", 403)
    name = request.match_info["name"]
    try:
        body = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        return err("body must be valid JSON", 400)
    if not isinstance(body, dict):
        return err("body must be a JSON object", 400)
    allowed = KeyStore.UPDATABLE
    fields = {k: v for k, v in body.items() if k in allowed}
    if not fields:
        return err(f"no updatable fields given (allowed: {', '.join(allowed)})", 400)
    try:
        record = _keys(request).update(name, **fields)
    except KeyError:
        return err(f"unknown user {name!r}", 404)
    except ValueError as exc:
        return err(str(exc), 400)
    return web.json_response(vars(record))


async def keys_remove(request: web.Request) -> web.Response:
    if not _master(request):
        return err("master API key required", 403)
    name = request.match_info["name"]
    try:
        _keys(request).remove(name)
    except KeyError:
        return err(f"unknown user {name!r}", 404)
    # links are bound to the key anyway; drop the records as well
    request.app["access_links"].revoke_user(name.strip().lower())
    return web.Response(status=204)


async def access_links_revoke(request: web.Request) -> web.Response:
    """DELETE: revoke all access links ("Zugangslinks") of one user."""
    if not _master(request):
        return err("master API key required", 403)
    name = request.match_info["name"].strip().lower()
    n = request.app["access_links"].revoke_user(name)
    return web.json_response({"user": name, "revoked": n})


async def wake_server(request: web.Request) -> web.Response:
    """Wake the LLM server on demand (master key) - handy for WoL testing."""
    if not _master(request):
        return err("master API key required", 403)
    power = request.app["power"]
    if power.state.value == "ready":
        return web.json_response({"state": power.state.value, "boot_seconds": None})
    try:
        await power.ensure_ready()
    except Exception as exc:  # noqa: BLE001
        return err(f"wake failed: {exc}", 503)
    return web.json_response(
        {"state": power.state.value, "boot_seconds": power.last_boot_s}
    )


async def maintenance_set(request: web.Request) -> web.Response:
    """POST: enable/disable maintenance mode (master key).

    While active the server stays on for good: the idle watchdog no longer
    powers it off and "Server abschalten" is refused. Enabling clears
    pending shutdown consents and starts a wake if the server is off.
    Body: ``{"enabled": true|false}``.
    """
    if not _master(request):
        return err("master API key required", 403)
    try:
        body = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        return err("body must be valid JSON", 400)
    if not isinstance(body, dict) or "enabled" not in body:
        return err("field 'enabled' (true/false) is required", 400)
    enabled = body["enabled"]
    if not isinstance(enabled, bool):
        return err("field 'enabled' must be a boolean", 400)
    power = request.app["power"]
    try:
        await power.set_maintenance(enabled)
    except Exception as exc:  # noqa: BLE001
        return err(f"could not change maintenance mode: {exc}", 500)
    if power.maintenance:
        message = "Wartungsmodus aktiv – Server bleibt dauerhaft an, Abschaltung ist gesperrt."
    else:
        message = "Wartungsmodus beendet – Idle-Abschaltung ist wieder möglich."
    return web.json_response(
        {
            "maintenance": power.maintenance,
            "state": power.state.value,
            "message": message,
        }
    )


async def usage_view(request: web.Request) -> web.Response:
    if not _master(request):
        return err("master API key required", 403)
    try:
        days = max(1, min(365, int(request.query.get("days", "7"))))
    except ValueError:
        days = 7
    totals = request.app["usage"].totals(days=days)
    # Stromkosten (Monat) column (Anton 02.12.): per-user cost of the
    # current calendar month, independent of the selected period. Only
    # available when the PV/quota feature is enabled (no ledger).
    if request.app.get("ledger") is not None:
        month_costs = request.app["ledger"].month_costs()
        for name, t in totals.items():
            t["cost_month_eur"] = month_costs.get(name, 0.0)
    return web.json_response(
        {
            "days": days,
            "users": totals,
            "daily": request.app["usage"].daily(days=days),
            # today's server-on time split summed over ALL users
            # (distribution bar on the admin page)
            "today": request.app["usage"].today_phase_seconds(),
        }
    )


async def llama_logs(request: web.Request) -> web.Response:
    """Tail of the llama.cpp server console log (journald via SSH poll)."""
    if not _master(request):
        return err("master API key required", 403)
    fetcher = request.app.get("llama_logs")
    if fetcher is None:
        return web.json_response(
            {
                "enabled": False,
                "message": "llama-server Log-Abruf ist deaktiviert "
                "([logs] enabled = false in der Proxy-Config).",
            }
        )
    try:
        n = int(request.query.get("n", "300"))
    except ValueError:
        n = 300
    n = max(1, min(n, 5000))
    return web.json_response(
        {"enabled": True, "lines": fetcher.recent(n), "state": fetcher.status()}
    )


def setup(app: web.Application) -> None:
    app.router.add_post("/admin/keys", keys_create)
    app.router.add_get("/admin/keys", keys_list)
    app.router.add_patch("/admin/keys/{name}", keys_update)
    app.router.add_delete("/admin/keys/{name}", keys_remove)
    app.router.add_delete("/admin/access-links/{name}", access_links_revoke)
    app.router.add_get("/admin/usage", usage_view)
    app.router.add_post("/admin/wake", wake_server)
    app.router.add_post("/admin/maintenance", maintenance_set)
    app.router.add_get("/admin/llama-logs", llama_logs)
