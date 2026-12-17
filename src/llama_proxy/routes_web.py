"""Web page (phase 3): personal usage page, admin overview, live status.

Identity model (final, per source IP + key):

  * request carries a valid key (master or user)  -> that identity
  * no key, source IP within ``proxy.lan_prefix`` -> ``proxy.lan_fallback_user``
  * otherwise (e.g. tailnet via ``tailscale serve``) -> no identity; the
    browser stores a key in localStorage and presents it on the next request
  * an access-link token (``lpl-…``, see access_links.py) is accepted here,
    i.e. for the web endpoints only - never for ``/v1/*`` or ``/admin/*``

The HTML pages are static, self-contained (no framework, no CDN). All data
is fetched client-side from the JSON endpoints in this module.
"""
from __future__ import annotations

from datetime import datetime

from aiohttp import web

from .access_links import is_access_token
from .auth import Auth, Identity, token_from_header
from .config import Config
from .power import ProxyState
from .routes_openai import err
from .timeutil import TZ, now_local

_KEY_HEADER = "Authorization"


def resolve_web_identity(
    auth: Auth, cfg: Config, token: str, remote: str | None
) -> Identity | None:
    """Resolve the caller of a web request.

    A key always wins. Without a key, requests coming from the configured
    LAN prefix fall back to the fallback user (usually "anton"); anything
    else (tailnet via serve, other networks) gets no identity and must log
    in with a browser-stored key. An *invalid* key never falls back to the
    LAN identity (fail closed).
    """
    if token and is_access_token(token):
        # access link: web-only identity; fail closed when switched off
        if not cfg.proxy.access_links:
            return None
        return auth.resolve_access_link(token)
    if token:
        ident = auth.resolve_token(token, cfg.proxy.master_api_key)
        if ident is None:
            return None
        return ident
    prefix = cfg.proxy.lan_prefix
    if prefix and remote and remote.startswith(prefix):
        return Identity(name=cfg.proxy.lan_fallback_user)
    return None


def login_error(cfg: Config, token: str) -> web.Response:
    """401 for the web endpoints - with a precise hint for access links."""
    if token and is_access_token(token):
        if not cfg.proxy.access_links:
            message = (
                "Zugangslinks sind auf diesem Proxy ausgeschaltet – "
                "bitte mit deinem API-Key anmelden"
            )
        else:
            message = (
                "Der Zugangslink ist ungültig, abgelaufen oder widerrufen – "
                "bitte mit deinem API-Key anmelden"
            )
        return err(message, 401, login_required=True, access_link_invalid=True)
    return err(
        "kein Key – bitte anmelden (Key wird lokal im Browser gespeichert) "
        "oder aus dem LAN abrufen",
        401,
        login_required=True,
    )


def _iso(ts: float | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, TZ).isoformat(timespec="minutes")


def _can_create_link(cfg: Config, ident: Identity) -> bool:
    """Only a real user key may mint links: not master, not the LAN
    fallback (no key), not a session that itself came from a link."""
    return (
        cfg.proxy.access_links
        and ident.key is not None
        and not ident.master
        and not ident.via_link
    )


def _clamp_days(request: web.Request, default: int = 30) -> int:
    try:
        return max(1, min(365, int(request.query.get("days", str(default)))))
    except ValueError:
        return default


def _mmss(total_s: float) -> str:
    t = max(0, int(total_s))
    return f"{t // 60:02d}:{t % 60:02d}"


def _zero_totals() -> dict:
    return {
        "prompt": 0,
        "completion": 0,
        "cached": 0,
        "requests": 0,
        "compute_seconds": 0.0,
        "prefill_seconds": 0.0,
        "generation_seconds": 0.0,
        "idle_seconds": 0.0,
        "energy_wh": 0.0,
    }


def _web_headers(resp: web.Response) -> None:
    resp.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'"
    )
    resp.headers["X-Content-Type-Options"] = "nosniff"


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------


async def usage_me(request: web.Request) -> web.Response:
    """JSON usage for the identified user only (privacy: no cross-user data)."""
    app = request.app
    cfg = app["cfg"]
    token = token_from_header(request.headers.get(_KEY_HEADER, ""))
    ident = resolve_web_identity(app["auth"], cfg, token, request.remote)
    if ident is None:
        return login_error(cfg, token)
    days = _clamp_days(request)
    totals = app["usage"].totals(days=days)
    daily = app["usage"].daily(ident.name, days=days).get(ident.name, [])
    return web.json_response(
        {
            "user": ident.name,
            "master": ident.master,
            "days": days,
            "totals": totals.get(ident.name) or _zero_totals(),
            "daily": daily,
            # today's server-on time split (idle/prefill/generation) for
            # the distribution bar; server-off time is not included
            "today": app["usage"].today_phase_seconds(ident.name),
            "access_link": {
                "enabled": cfg.proxy.access_links,
                "can_create": _can_create_link(cfg, ident),
                "via_link": ident.via_link,
                "expires_at": _iso(ident.link_expires_at),
                "ttl_days": cfg.proxy.access_link_ttl_days,
                "active": (
                    len(app["access_links"].active(ident.name))
                    if ident.key is not None and not ident.master
                    else 0
                ),
            },
        }
    )


async def status_view(request: web.Request) -> web.Response:
    """Live status (open, same info as the existing /server endpoint)."""
    app = request.app
    power = app["power"]
    active = app["queue"].active()
    timeout_s = app["cfg"].proxy.idle_timeout_s
    busy = app["queue"].busy()
    # While jobs are running the server is NOT idle: the idle time stays at
    # 0:00 and the countdown shows the full timeout. Both start counting
    # again the moment the last job finished (note_user_activity resets the
    # idle timer), and the watchdog only fires when idle >= timeout AND no
    # jobs are active (see power.idle_watchdog).
    if busy:
        idle_s = 0.0
        shutdown_in_s = timeout_s
    else:
        idle_s = power.idle_seconds
        shutdown_in_s = max(0.0, timeout_s - power.idle_seconds)
    return web.json_response(
        {
            "server_state": power.state.value,
            "up": power.state.value == "ready",
            "model": app["cfg"].llm.model_name,
            "busy": busy,
            "idle_seconds": round(idle_s, 1),
            "idle_timeout_s": timeout_s,
            "shutdown_in_s": round(shutdown_in_s, 1),
            # "Server abschalten": stop intents + who still has to consent
            # (users active within the idle window, sorted)
            "stop_pending": power.stop_pending,
            "stop_waiting_for": power.stop_blocked_by(timeout_s),
            # Wartungsmodus (admin button): server stays on, shutdown blocked
            "maintenance": power.maintenance,
            "last_boot_s": power.last_boot_s,
            "queue": {
                "active": len(active),
                "active_large": sum(1 for j in active if j.is_large),
                "queued": app["queue"].pending_count(),
            },
            # local (Europe/Berlin) time, DST-aware
            "server_time": now_local().isoformat(timespec="seconds"),
        }
    )


async def usage_recent(request: web.Request) -> web.Response:
    """Load of the last 12 hours (rolling), open like /status.

    Total GPU utilization as 5-minute buckets - identical for everyone and
    deliberately without a per-user split (Anton: "nur die
    Gesamtauslastung abbilden").
    """
    app = request.app
    try:
        window = int(request.query.get("window_s", 43200))
    except (TypeError, ValueError):
        window = 43200
    window = max(1800, min(43200, window))  # 12 h = retention of the ring buffer
    try:
        bucket = int(request.query.get("bucket_s", 300))
    except (TypeError, ValueError):
        bucket = 300
    bucket = max(60, min(3600, bucket))
    return web.json_response(app["load"].graph(window, bucket))


async def wake_server(request: web.Request) -> web.Response:
    """POST: wake the LLM host (WoL) without waiting for the boot to finish.

    Non-blocking by design: booting can take up to boot_timeout_s, which a
    browser request must not sit through. The status poll (15 s) picks up
    the state change as soon as the server is READY.
    """
    app = request.app
    power = app["power"]
    if power.state is ProxyState.READY:
        return web.json_response(
            {"state": power.state.value, "waking": False,
             "message": "Server läuft bereits."}
        )
    started = await power.request_wake()
    return web.json_response(
        {
            "state": power.state.value,
            "waking": True,
            "message": "Wake-on-LAN gestartet – Server weckt sich auf …"
            if started
            else "Wakeup läuft bereits.",
        }
    )


async def reset_idle(request: web.Request) -> web.Response:
    """POST: reset the idle timer -> the idle shutdown is postponed by the
    full timeout. Open like /wake: it only delays the shutdown, nothing
    else (same trust model as the wake button)."""
    app = request.app
    power = app["power"]
    power.note_activity()
    timeout_s = app["cfg"].proxy.idle_timeout_s
    return web.json_response(
        {
            "state": power.state.value,
            "idle_seconds": 0.0,
            "shutdown_in_s": timeout_s,
            "message": f"Idle-Timer zurückgesetzt – Abschaltung in {_mmss(timeout_s)}",
        }
    )


async def stop_server(request: web.Request) -> web.Response:
    """POST: request a shutdown (the "Server abschalten" button).

    Identity required (key or LAN fallback, fail closed - unlike /wake this
    turns the server OFF): the consent is attributed to a concrete user, and
    anonymous tailnet clients must not be able to switch off the shared
    server.

    The watchdog powers the server off on its next tick (a few seconds) as
    soon as nothing is queued/running AND every user active within the idle
    window has consented as well. New activity by a consenting user cancels
    their intent (see PowerManager.note_user_activity).
    """
    app = request.app
    power = app["power"]
    token = token_from_header(request.headers.get(_KEY_HEADER, ""))
    ident = resolve_web_identity(app["auth"], app["cfg"], token, request.remote)
    if ident is None:
        return login_error(app["cfg"], token)
    if power.maintenance:
        return web.json_response(
            {
                "ok": False,
                "immediate": False,
                "waiting_for": [],
                "message": (
                    "Wartungsmodus ist aktiv – Abschalten ist gesperrt. "
                    "Wartungsmodus zuerst über die Admin-Seite beenden."
                ),
            },
            status=409,
        )
    if power.state is not ProxyState.READY:
        return web.json_response(
            {
                "ok": True,
                "immediate": False,
                "waiting_for": [],
                "message": "Server ist ohnehin ausgeschaltet – nichts zu tun.",
            }
        )
    power.request_stop(ident.name)
    waiting = power.stop_blocked_by(app["cfg"].proxy.idle_timeout_s)
    if waiting:
        message = "Stopp angemeldet – warte auf: " + ", ".join(waiting)
    else:
        message = (
            "Stopp angemeldet – Server geht in wenigen Sekunden aus "
            "(nach den laufenden Jobs)."
        )
    return web.json_response(
        {
            "ok": True,
            "immediate": not waiting,
            "waiting_for": waiting,
            "message": message,
        }
    )


async def access_link_create(request: web.Request) -> web.Response:
    """POST: create an access link token for the caller ("🔗 Zugangslink").

    Requires the caller's own user key in the Authorization header (no LAN
    fallback - so no CSRF via the source IP -, no master key, no link
    session). The token is returned exactly once; the browser builds the
    link ``<page>/#a=<token>`` itself (the proxy does not know the public
    host behind ``tailscale serve``).
    """
    app = request.app
    cfg = app["cfg"]
    token = token_from_header(request.headers.get(_KEY_HEADER, ""))
    if not cfg.proxy.access_links:
        return err("Zugangslinks sind auf diesem Proxy ausgeschaltet", 403)
    ident = resolve_web_identity(app["auth"], cfg, token, request.remote)
    if ident is None or not token:
        return login_error(cfg, token)
    if not _can_create_link(cfg, ident):
        return err(
            "Zugangslinks kann nur erzeugen, wer mit dem eigenen API-Key "
            "angemeldet ist (nicht mit Master-Key, LAN-Zugang oder Zugangslink)",
            403,
        )
    ttl_s = cfg.proxy.access_link_ttl_days * 86400
    try:
        record, link_token = app["access_links"].create(ident.name, ident.key.prefix, ttl_s)
    except ValueError as exc:
        return err(str(exc), 409)
    resp = web.json_response(
        {
            "token": link_token,  # shown exactly once
            "fragment": "#a=" + link_token,
            "expires_at": _iso(record.expires_at),
            "ttl_days": cfg.proxy.access_link_ttl_days,
        },
        status=201,
    )
    resp.headers["Cache-Control"] = "no-store"
    return resp


async def access_link_revoke(request: web.Request) -> web.Response:
    """DELETE: revoke ALL access links of the caller (also from a link
    session - that session ends with it)."""
    app = request.app
    cfg = app["cfg"]
    token = token_from_header(request.headers.get(_KEY_HEADER, ""))
    ident = resolve_web_identity(app["auth"], cfg, token, request.remote)
    if ident is None or not token:
        return login_error(cfg, token)
    if ident.key is None or ident.master:
        return err("nur für Nutzer mit eigenem API-Key", 403)
    n = app["access_links"].revoke_user(ident.name)
    return web.json_response(
        {"revoked": n, "message": f"{n} Zugangslink(s) widerrufen"}
    )


async def personal_page(request: web.Request) -> web.Response:
    resp = web.Response(
        text=PERSONAL_HTML, content_type="text/html", charset="utf-8"
    )
    _web_headers(resp)
    return resp


async def admin_page(request: web.Request) -> web.Response:
    resp = web.Response(text=ADMIN_HTML, content_type="text/html", charset="utf-8")
    _web_headers(resp)
    return resp


def setup(app: web.Application) -> None:
    app.router.add_get("/", personal_page)
    app.router.add_get("/admin", admin_page)
    app.router.add_get("/usage/me", usage_me)
    app.router.add_get("/usage/recent", usage_recent)
    app.router.add_get("/status", status_view)
    app.router.add_post("/wake", wake_server)
    app.router.add_post("/reset-idle", reset_idle)
    app.router.add_post("/stop", stop_server)
    app.router.add_post("/access-link", access_link_create)
    app.router.add_delete("/access-link", access_link_revoke)


# ---------------------------------------------------------------------------
# Frontend (plain HTML/CSS/JS, no framework)
# ---------------------------------------------------------------------------

_CSS = """
:root {
  --bg: #f6f7f9; --card: #ffffff; --ink: #1c2430; --muted: #5b6675;
  --line: #e3e7ec; --ok: #0a7d33; --bad: #b3261e; --warn: #9a6700;
  --accent: #2456d6;
}
* { box-sizing: border-box; }
body { margin: 0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
       background: var(--bg); color: var(--ink); }
header { display: flex; align-items: baseline; gap: .75rem; padding: 1rem 1.25rem;
         background: var(--card); border-bottom: 1px solid var(--line); }
h1 { font-size: 1.15rem; margin: 0; }
h2 { font-size: 1rem; margin: 0 0 .75rem; }
main { max-width: 880px; margin: 0 auto; padding: 1rem 1rem 2rem; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 10px;
        padding: 1rem 1.1rem; margin-bottom: 1rem; }
.badge { display: inline-block; padding: .15rem .6rem; border-radius: 999px;
         font-size: .8rem; font-weight: 600; }
.badge.ok { background: #e5f6ec; color: var(--ok); }
.badge.warn { background: #fdf3d8; color: var(--warn); }
.badge.bad { background: #fdeceb; color: var(--bad); }
.badge.user { background: #e8eefc; color: var(--accent); }
table { border-collapse: collapse; width: 100%; font-size: .9rem; }
th, td { text-align: right; padding: .4rem .5rem; border-bottom: 1px solid var(--line); }
th:first-child, td:first-child { text-align: left; }
thead th { color: var(--muted); font-weight: 600; border-bottom: 2px solid var(--line); }
tfoot td { font-weight: 700; border-top: 2px solid var(--line); border-bottom: none; }
.k { color: var(--muted); margin-right: .5rem; }
.row { display: flex; flex-wrap: wrap; gap: 1rem; align-items: center; }
form { display: flex; gap: .5rem; flex-wrap: wrap; margin-top: .5rem; }
input[type=password], input[type=text] { flex: 1 1 260px; padding: .55rem .7rem;
                       font-size: .95rem; border: 1px solid var(--line); border-radius: 8px; }
button { padding: .55rem .9rem; font-size: .95rem; border-radius: 8px;
         border: 1px solid var(--accent); background: var(--accent); color: #fff;
         cursor: pointer; }
button.secondary { background: #fff; color: var(--ink); border-color: var(--line); }
button.danger { background: var(--bad); border-color: var(--bad); }
button.active { background: var(--warn); border-color: var(--warn); }
.error { color: var(--bad); min-height: 1.2em; }
.muted { color: var(--muted); }
select { padding: .4rem .5rem; border: 1px solid var(--line); border-radius: 8px;
         background: #fff; }
code { background: #f2f4f7; padding: .05rem .35rem; border-radius: 5px; }
dialog { max-width: 560px; width: calc(100% - 2rem); border: 1px solid var(--line);
         border-radius: 10px; padding: 1rem 1.2rem; color: var(--ink); }
dialog::backdrop { background: rgba(20, 28, 40, .45); }
dialog .dialog-close { float: right; margin: 0 0 0 .5rem; }
dialog ul { margin: .3rem 0; padding-left: 1.2rem; }
dialog li { margin: .25rem 0; }
.warnbox { background: #fdf3d8; border-radius: 8px; padding: .5rem .9rem; }
.warnbox p { margin: .3rem 0; }
.note-ok { border-color: #b7e2c6; background: #e5f6ec; }
.note-bad { border-color: #f3c3bf; background: #fdeceb; color: var(--bad); }
#link-url { font-family: ui-monospace, monospace; font-size: .85rem; }
footer { max-width: 880px; margin: 0 auto; padding: 0 1rem 2rem;
         color: var(--muted); font-size: .8rem; }
details { margin: .3rem 0; }
summary { cursor: pointer; color: var(--accent); font-weight: 600; }
.dwrap { margin: .5rem 0 .5rem 1rem; }
.lg-chart { display: flex; align-items: stretch; gap: .3rem; }
.lg-ytitle { writing-mode: vertical-rl; transform: rotate(180deg);
             font-size: .7rem; color: var(--muted); align-self: center; }
.lg-yaxis { display: flex; flex-direction: column; justify-content: space-between;
            align-items: flex-end; font-size: .7rem; color: var(--muted);
            height: 120px; padding: 3px 0; }
.lg-plot { flex: 1 1 auto; min-width: 0; }
.lg-track { display: flex; align-items: flex-end; gap: 1px; height: 120px;
            border: 1px solid var(--line); border-radius: 6px; padding: 2px; }
.lg-cell { flex: 1 1 0; min-width: 0; height: 100%; display: flex; align-items: flex-end; }
.lg-bar { width: 100%; background: var(--accent); border-radius: 1px 1px 0 0; }
.lg-axis { position: relative; height: 1.1em; margin-top: .25rem; }
.lg-label { position: absolute; transform: translateX(-50%); font-size: .7rem;
            color: var(--muted); white-space: nowrap; }
.dist-track { display: flex; height: 14px; border-radius: 7px; overflow: hidden;
              background: #eef1f5; }
.dist-seg { height: 100%; min-width: 0; }
.dist-seg.prefill { background: var(--accent); }
.dist-seg.generation { background: #2e9e5b; }
.dist-seg.idle { background: #b9c2cf; }
.dist-legend { display: flex; gap: 1.1rem; flex-wrap: wrap; margin-top: .45rem;
               font-size: .82rem; }
.dist-dot { display: inline-block; width: .6em; height: .6em; border-radius: 2px;
            margin-right: .35em; }
/* Energie-Chart (30 Tage, Solar/Netz) mit Achsenbeschriftung */
.en-yunit { width: 46px; box-sizing: border-box; padding-right: 7px;
            text-align: right; font-size: .72rem; color: var(--muted); }
.en-plot { display: flex; align-items: stretch; margin-top: .4rem; }
.en-yaxis { position: relative; width: 46px; flex: 0 0 auto; }
.en-yaxis span { position: absolute; right: 7px; transform: translateY(50%);
                 font-size: .72rem; color: var(--muted); line-height: 1;
                 white-space: nowrap; }
.en-chart { flex: 1 1 0; min-width: 0; height: 130px; display: flex;
            align-items: flex-end; gap: 2px; box-sizing: border-box;
            border-left: 1px solid var(--line);
            border-bottom: 1px solid var(--line); padding: 0 3px 0 2px; }
.en-day { flex: 1 1 0; min-width: 0; height: 100%; display: flex;
          flex-direction: column; justify-content: flex-end; }
.en-seg { width: 100%; }
.en-seg.solar { background: #2e9e5b; }
.en-seg.grid { background: #4a7dd8; border-radius: 2px 2px 0 0; }
.en-xaxis { display: flex; margin: .3rem 0 0 47px; }
.en-xcells { flex: 1 1 0; min-width: 0; display: flex; gap: 2px;
             padding: 0 3px 0 2px; box-sizing: border-box; }
.en-xcells span { flex: 1 1 0; min-width: 0; font-size: .72rem;
                  color: var(--muted); line-height: 1.2; white-space: nowrap;
                  overflow: hidden; }
.en-legend { display: flex; gap: 1.1rem; flex-wrap: wrap; margin-top: .45rem;
             font-size: .82rem; }
"""

_STATUS_JS = """
function fmtInt(n) { return new Intl.NumberFormat("de-DE").format(Number(n || 0)); }
function fmtSecs(s) {
  const v = Number(s || 0);
  if (v >= 3600) return (v / 3600).toLocaleString("de-DE", {maximumFractionDigits: 2}) + " h";
  if (v >= 90) return (v / 60).toLocaleString("de-DE", {maximumFractionDigits: 1}) + " min";
  return v.toLocaleString("de-DE", {maximumFractionDigits: 1}) + " s";
}
function fmtMMSS(s) {
  const t = Math.max(0, Math.floor(Number(s) || 0));
  return String(Math.floor(t / 60)).padStart(2, "0") + ":" + String(t % 60).padStart(2, "0");
}
function fmtWh(w) {
  const v = Number(w || 0);
  if (v >= 1000) return (v / 1000).toLocaleString("de-DE", {maximumFractionDigits: 2}) + " kWh";
  return v.toLocaleString("de-DE", {maximumFractionDigits: 1}) + " Wh";
}
async function api(path, key) {
  const headers = key ? { Authorization: "Bearer " + key } : {};
  return fetch(path, { headers, cache: "no-store" });
}
let lastStatus = null;
let statusAnchor = 0;
function renderStatus(d) {
  lastStatus = d;
  statusAnchor = performance.now(); // re-anchored on every poll (15 s)
  paintStatus();
}
function paintStatus() {
  const d = lastStatus;
  if (!d) return;
  const elapsed_s = (performance.now() - statusAnchor) / 1000;
  const busy = d.busy == null
    ? (d.queue.active > 0 || d.queue.queued > 0)
    : d.busy;
  const timeout_s = Number(d.idle_timeout_s || 0);
  // While jobs are running the server is NOT idle: idle stays 0:00 and the
  // countdown the full timeout (frozen). Both count again every second the
  // moment the last job finished - the server reports the fresh values on
  // the next poll and this tick continues from there.
  const idle = busy ? 0 : Math.max(0, (d.idle_seconds || 0) + elapsed_s);
  const shutdown = busy
    ? timeout_s
    : Math.max(0, (d.shutdown_in_s == null ? timeout_s : d.shutdown_in_s) - elapsed_s);
  const el = document.getElementById("st-state");
  // Badge = operating state (Anton 27.11.):
  //   on + jobs active/queued -> "läuft" (green)
  //   on + waiting idle       -> "idle"  (yellow)
  //   booting                 -> "weckt auf …" (yellow, + queued count)
  //   shutting down           -> "schaltet ab …" (red)
  //   off                     -> "aus" (red)
  let label, cls;
  if (d.up) {
    label = busy ? "läuft" : "idle";
    cls = busy ? "ok" : "warn";
  } else if (d.server_state === "waking") {
    label = d.queue.queued > 0
      ? "weckt auf · " + d.queue.queued + " in der Schlange"
      : "weckt auf …";
    cls = "warn";
  } else if (d.server_state === "shutting_down") {
    label = "schaltet ab …";
    cls = "bad";
  } else {
    label = "aus";
    cls = "bad";
  }
  el.textContent = label;
  el.className = "badge " + cls;
  document.getElementById("st-model").textContent = d.model || "–";
  document.getElementById("st-queue").textContent =
    d.queue.active + " aktiv · " + d.queue.queued + " in Warteschlange";
  document.getElementById("st-idle").textContent = fmtMMSS(idle);
  document.getElementById("st-boot").textContent =
    d.last_boot_s != null ? "letzte Boot-Zeit: " + fmtSecs(d.last_boot_s) : "–";
  // Wartungsmodus (admin button): shutdown is blocked -> no countdown,
  // the note says so (read-only on the personal page).
  if (d.maintenance) {
    document.getElementById("st-shutdown").textContent = "–";
    document.getElementById("st-pause").textContent =
      " · Wartungsmodus aktiv – Abschaltung gesperrt, Server bleibt dauerhaft an";
  } else {
    document.getElementById("st-shutdown").textContent =
      d.up ? fmtMMSS(shutdown) : "–";
    document.getElementById("st-pause").textContent =
      d.up && busy ? "· Jobs aktiv – Idle-Zeit und Abschaltung pausiert" : "";
  }
  const mBtn = document.getElementById("maintenance-btn");
  if (mBtn) {
    mBtn.classList.toggle("active", !!d.maintenance);
    mBtn.textContent = d.maintenance ? "Wartungsmodus beenden" : "Wartungsmodus";
  }
  const stopEl = document.getElementById("st-stop");
  if (stopEl) {
    if (d.stop_pending) {
      stopEl.textContent =
        d.stop_waiting_for && d.stop_waiting_for.length
          ? " · Stopp: warte auf " + d.stop_waiting_for.join(", ")
          : " · Stopp angemeldet – Server geht gleich aus";
    } else {
      stopEl.textContent = "";
    }
  }
}
setInterval(paintStatus, 1000); // 1-s tick; each poll re-anchors the values
function renderGraph(d) {
  const busyEl = document.getElementById("ld-busy");
  if (!busyEl) return;
  busyEl.textContent = fmtSecs(d.busy_seconds) + " (" +
    Number(d.utilization_pct).toLocaleString("de-DE") + " %)";
  document.getElementById("ld-jobs").textContent = fmtInt(d.jobs);
  const el = document.getElementById("ld-graph");
  el.innerHTML = "";
  const buckets = d.buckets || [];
  if (!buckets.length) {
    el.innerHTML = '<p class="muted">Keine Aktivität im Zeitraum.</p>';
    return;
  }
  const n = buckets.length;
  // y-axis: rotated "Auslastung" title + 0/50/100 % ticks, then the plot
  const chart = document.createElement("div");
  chart.className = "lg-chart";
  const ytitle = document.createElement("span");
  ytitle.className = "lg-ytitle";
  ytitle.textContent = "Auslastung";
  const yaxis = document.createElement("div");
  yaxis.className = "lg-yaxis";
  for (const v of ["100 %", "50 %", "0 %"]) {
    const tick = document.createElement("span");
    tick.textContent = v;
    yaxis.appendChild(tick);
  }
  const plot = document.createElement("div");
  plot.className = "lg-plot";
  const track = document.createElement("div");
  track.className = "lg-track";
  const axis = document.createElement("div");
  axis.className = "lg-axis";
  for (let i = 0; i < n; i++) {
    const b = buckets[i];
    const cell = document.createElement("div");
    cell.className = "lg-cell";
    const bar = document.createElement("div");
    bar.className = "lg-bar";
    bar.style.height = Math.max(0, Math.min(100, Number(b.utilization_pct) || 0)) + "%";
    cell.appendChild(bar);
    track.appendChild(cell);
    // hour marks every 2 h: the label sits at the boundary position inside
    // the bucket that contains it (works for any bucket size)
    const boundary = (Math.floor(b.start / 7200) + 1) * 7200;
    if (boundary > b.start && boundary <= b.start + d.bucket_s) {
      const lab = document.createElement("span");
      lab.className = "lg-label";
      const t = new Date(boundary * 1000);
      lab.textContent = String(t.getHours()).padStart(2, "0") + ":" +
        String(t.getMinutes()).padStart(2, "0");
      lab.style.left = ((i + (boundary - b.start) / d.bucket_s) / n * 100) + "%";
      axis.appendChild(lab);
    }
  }
  plot.appendChild(track);
  plot.appendChild(axis);
  chart.appendChild(ytitle);
  chart.appendChild(yaxis);
  chart.appendChild(plot);
  el.appendChild(chart);
}
// Distribution bar: today's server-on time split into Prefill / Generation
// / Idle. Widths are shares of (prefill + generation + idle), so time with
// the server powered OFF never shows up (Anton: "Aus-Zeiten nicht zeigen").
function renderDist(t) {
  const track = document.getElementById("dist-track");
  const legend = document.getElementById("dist-legend");
  if (!track || !legend) return;
  const p = Number((t || {}).prefill_seconds || 0);
  const g = Number((t || {}).generation_seconds || 0);
  const i = Number((t || {}).idle_seconds || 0);
  const total = p + g + i;
  if (total <= 0) {
    track.style.visibility = "hidden";
    legend.innerHTML = '<span>Heute noch keine Serverzeit.</span>';
    return;
  }
  track.style.visibility = "visible";
  document.getElementById("dist-prefill").style.width = (p / total * 100) + "%";
  document.getElementById("dist-generation").style.width = (g / total * 100) + "%";
  document.getElementById("dist-idle").style.width = (i / total * 100) + "%";
  const pct = (v) => (v / total * 100).toLocaleString("de-DE", {maximumFractionDigits: 1}) + " %";
  const item = (color, name, v) =>
    '<span><span class="dist-dot" style="background:' + color + '"></span>' +
    name + " " + fmtSecs(v) + " (" + pct(v) + ")</span>";
  legend.innerHTML =
    item("var(--accent)", "Prefill", p) +
    item("#2e9e5b", "Generation", g) +
    item("#b9c2cf", "Idle", i);
}
async function refreshShared(key) {
  const [rs, rl, rp, re] = await Promise.all([
    api("/status"),
    api("/usage/recent?window_s=43200&bucket_s=300"),
    api("/pv/status", key),
    api("/pv/energy?days=30", key),
  ]);
  if (rs.ok) renderStatus(await rs.json());
  if (rl.ok) renderGraph(await rl.json());
  // 401 (no key in this browser) -> null -> renderPv/renderEnergy show hints
  renderPv(rp.ok ? await rp.json().catch(() => null) : null);
  renderEnergy(re.ok ? await re.json().catch(() => null) : null);
}
// Strom & PV card (shared by personal + admin page). Reduced per Anton
// 02.12. to the ESSENTIALS: monthly cost + the expected available surplus
// (quota share) per user for the next 3 days. `d` is the /pv/status
// payload (or null on 401/network failure -> hint shown).
function renderPv(d) {
  const card = document.getElementById("pv-card");
  if (!card) return;
  const rowsEl = document.getElementById("pv-rows");
  const surfEl = document.getElementById("pv-surf");
  const noteEl = document.getElementById("pv-note");
  const fmtEur = (v) => Number(v || 0).toLocaleString("de-DE",
    {minimumFractionDigits: 2, maximumFractionDigits: 2}) + " €";
  const clearRest = () => {
    if (rowsEl) rowsEl.innerHTML = "";
    if (surfEl) surfEl.innerHTML = "";
    if (noteEl) noteEl.textContent = "";
  };
  if (!d) {
    // 401 / network failure: no identity for this browser
    card.hidden = false;
    if (rowsEl) rowsEl.innerHTML =
      '<span class="muted">Bitte mit API-Key anmelden ' +
      '(Anmeldekarte auf dieser Seite), um die PV- und Quota-Daten zu sehen.</span>';
    clearRest();
    return;
  }
  if (d.enabled === false) {
    card.hidden = false;
    if (rowsEl) rowsEl.innerHTML =
      '<span class="muted">' + (d.message || "PV-Dienst ist deaktiviert.") + '</span>';
    clearRest();
    return;
  }
  card.hidden = false;
  const q = d.quota || {};
  const soc = d.soc || {};
  const badge = document.getElementById("pv-badge");
  if (badge) {
    if (q.set && (q.wh || 0) > 0) {
      badge.textContent = "Quota aktiv";
      badge.className = "badge ok";
    } else if (q.set) {
      badge.textContent = "keine Quota – alles Netzpreis";
      badge.className = "badge warn";
    } else {
      badge.textContent = "Quota wird berechnet …";
      badge.className = "badge warn";
    }
  }
  // top row: monthly cost (Anton: "immer für den Monat aufsummiert")
  // + the daily quota
  const m = d.monthly || {};
  const items = [];
  if (d.master) {
    const byUser = m.by_user || {};
    const monthTotal = Object.values(byUser).reduce((a, b) => a + Number(b || 0), 0);
    items.push(["Tages-Quota", q.set ? fmtWh(q.wh) : "–"]);
    items.push(["Stromkosten (Monat, alle)", fmtEur(monthTotal)]);
  } else {
    items.push(["meine Stromkosten (Monat)", fmtEur(m.me_eur)]);
    items.push(["Tages-Quota", q.set ? fmtWh(q.wh) : "–"]);
  }
  if (soc.pct != null) {
    items.push(["Batterie", Number(soc.pct).toLocaleString("de-DE",
      {maximumFractionDigits: 0}) + " %" + (soc.ok ? "" : " (Fallback)")]);
  }
  if (rowsEl) rowsEl.innerHTML = items.map(([k, v]) =>
    '<div><span class="k">' + k + '</span>' + v + '</div>').join("");
  // 3-day surplus: expected available (PV-priced) quota per user and day
  if (surfEl) {
    const days = d.surplus || [];
    if (!days.length) {
      surfEl.innerHTML =
        '<p class="muted">Keine Quota-Daten (noch kein Fenster beendet).</p>';
    } else {
      const names = d.master
        ? Array.from(new Set(days.flatMap((x) => Object.keys(x.per_user || {}))))
          .sort()
        : [];
      let html = '<table><thead><tr><th>Tag</th><th>verfügbar (gesamt)</th>';
      if (names.length) {
        names.forEach((n) => { html += "<th>" + n + "</th>"; });
      } else {
        html += "<th>mein Anteil</th>";
      }
      html += "</tr></thead><tbody>";
      for (const x of days) {
        const dt = new Date(x.date + "T00:00:00");
        const lab = dt.toLocaleDateString("de-DE",
          {weekday: "short", day: "2-digit", month: "2-digit"});
        html += "<tr><td>" + lab + "</td><td>" +
          fmtWh(x.remaining_wh) + "</td>";
        if (names.length) {
          for (const n of names) {
            html += "<td>" + fmtWh(((x.per_user) || {})[n]) + "</td>";
          }
        } else {
          html += "<td>" + fmtWh(((x.per_user) || {})[d.user]) + "</td>";
        }
        html += "</tr>";
      }
      surfEl.innerHTML = html + "</tbody></table>";
    }
  }
  if (noteEl) {
    const p = d.prices || {};
    let t = "Tages-Quota = 70 % des 3-Tage-PV-Überschusses ÷ 3 " +
      "(Batterie-Ziel-SoC und Haushaltsverbrauch abgezogen); aufgebraucht → " +
      "Netzpreis. Verfügbare Überschüsse = Erwartung (Quota-Anteil je nach " +
      "Vergeben nach dem Verbrauch, kleine zuerst), neu entschieden jeden " +
      "Tag um 05:00. Preise: PV " +
      Number(p.pv_eur_kwh || 0).toLocaleString("de-DE",
        {minimumFractionDigits: 2, maximumFractionDigits: 2}) + " € · Netz " +
      Number(p.grid_eur_kwh || 0).toLocaleString("de-DE",
        {minimumFractionDigits: 2, maximumFractionDigits: 2}) + " € je kWh.";
    if (soc.source === "fallback")
      t += "  ⚠ Batterie-SoC nicht erreichbar – Fallback-Wert verwendet.";
    noteEl.textContent = t;
  }
  // Bookkeeping card (admin page only; defined in _ADMIN_JS)
  if (typeof renderBookkeeping === "function")
    renderBookkeeping(d.bookkeeping || null);
}
// 30-day consumption chart (Anton 02.12.): one bar per day, colored by
// source — solar (PV-priced quota share, green) vs. grid (blue). `d` is
// the /pv/energy payload (or null -> hint shown).
function renderEnergy(d) {
  const el = document.getElementById("energy-chart");
  const noteEl = document.getElementById("energy-note");
  if (!el) return;
  const legend =
    '<div class="en-legend"><span><span class="dist-dot" ' +
    'style="background:#2e9e5b"></span>Solar (PV-Preis)</span>' +
    '<span><span class="dist-dot" style="background:#4a7dd8"></span>' +
    "Netz</span></div>";
  if (!d) {
    el.innerHTML =
      '<p class="muted">Keine Daten (Netzwerkfehler o. ä.).</p>' + legend;
    if (noteEl) noteEl.textContent = "";
    return;
  }
  const rows = d.rows || [];
  const byDate = {};
  for (const r of rows) byDate[r.date] = r;
  const n = d.days || 30;
  // Rechtskante = heute (lokal) → "heute" steht immer am rechten Rand
  const end = new Date();
  const pad = (v) => String(v).padStart(2, "0");
  const cells = [];
  let max = 0;
  for (let i = n - 1; i >= 0; i--) {
    const dt = new Date(end);
    dt.setDate(end.getDate() - i);
    const key = dt.getFullYear() + "-" + pad(dt.getMonth() + 1) + "-" +
      pad(dt.getDate());
    const r = byDate[key] || { solar_wh: 0, grid_wh: 0 };
    const s = Number(r.solar_wh) || 0;
    const g = Number(r.grid_wh) || 0;
    const tot = s + g;
    if (tot > max) max = tot;
    cells.push({ key, s, g, tot });
  }
  // Y-Achse: Maximum auf eine runde Größe (1/1.5/2/2.5/3/4/5/6/8 × 10^k)
  const niceCeil = (v) => {
    const b = Math.pow(10, Math.floor(Math.log10(v)));
    for (const f of [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10])
      if (v <= f * b) return f * b;
    return 10 * b;
  };
  const amax = max > 0 ? niceCeil(max) : 1;  // Wh
  const fmtK = (v) =>
    Number(v.toFixed(2)).toLocaleString("de-DE", {maximumFractionDigits: 2});
  const kwh = (v) => (v / 1000).toLocaleString("de-DE",
    {maximumFractionDigits: 2});
  // Y-Achse: 5 Ticks von 0 bis amax (in kWh)
  const yaxis =
    '<div class="en-yaxis">' +
    [0, 0.25, 0.5, 0.75, 1]
      .map((f) =>
        '<span style="bottom:' + f * 100 + '%">' + fmtK((f * amax) / 1000) +
        "</span>"
      ).join("") +
    "</div>";
  // Balken (gestapelt: Solar unten, Netz oben), Skala = amax
  const chart =
    '<div class="en-chart">' +
    cells
      .map((c) => {
        const title = c.key + " · " + kwh(c.tot) + " kWh gesamt · Solar " +
          kwh(c.s) + " · Netz " + kwh(c.g);
        return (
          '<div class="en-day" title="' + title + '">' +
          (c.s > 0
            ? '<div class="en-seg solar" style="height:' +
              Math.max(2, Math.round((c.s / amax) * 100)) + '%"></div>'
            : "") +
          (c.g > 0
            ? '<div class="en-seg grid" style="height:' +
              Math.max(2, Math.round((c.g / amax) * 100)) + '%"></div>'
            : "") +
          "</div>"
        );
      })
      .join("") +
    "</div>";
  // X-Achse: erst/letzter Tag immer, sonst ~alle 5. Tage (TT.MM)
  const step = Math.max(1, Math.ceil(n / 6));
  const xaxis =
    '<div class="en-xaxis"><div class="en-xcells">' +
    cells
      .map((c, i) => {
        if (i % step !== 0 && i !== n - 1) return "<span></span>";
        const dt = new Date(c.key + "T00:00:00");
        const t = pad(dt.getDate()) + "." + pad(dt.getMonth() + 1);
        const align = i === 0 ? "left" : i === n - 1 ? "right" : "center";
        return '<span style="text-align:' + align + '">' + t + "</span>";
      })
      .join("") +
    "</div></div>";
  el.innerHTML =
    '<div class="en-yunit">kWh</div>' +
    '<div class="en-plot">' + yaxis + chart + "</div>" +
    xaxis + legend;
  if (noteEl) {
    const scope = d.scope === "all"
      ? "Alle Nutzer zusammen (Master-Ansicht)."
      : "Nur deine eigene Nutzung.";
    noteEl.textContent = rows.length ? scope : "Kein Verbrauch. " + scope;
  }
}
function initActionBtn(btnId, url, label) {
  const btn = document.getElementById(btnId);
  if (!btn) return;
  btn.addEventListener("click", async () => {
    btn.disabled = true;
    const msg = document.getElementById("action-msg");
    msg.textContent = label + " …";
    try {
      const r = await fetch(url, { method: "POST" });
      let b = {};
      try { b = await r.json(); } catch (e) { /* ignore */ }
      msg.textContent = (b && b.message) || (r.ok ? "OK" : "Fehler (" + r.status + ")");
      refreshShared(localStorage.getItem(KEY_SLOT));
    } catch (e) {
      msg.textContent = "Fehler: " + e;
    }
    btn.disabled = false;
  });
}
function initWake() {
  initActionBtn("wake-btn", "/wake", "Starte Wake-on-LAN");
  initActionBtn("idle-reset-btn", "/reset-idle", "Setze Abschaltung zurück");
}
// "Server abschalten": unlike /wake and /reset-idle this turns the server
// OFF, so an identity is required: the stored key (if any) is sent, and in
// the LAN the server-side fallback identity (anton) applies.
function initStop() {
  const btn = document.getElementById("stop-btn");
  if (!btn) return;
  btn.addEventListener("click", async () => {
    if (!confirm("Soll der LLM-Server abgeschaltet werden?\\n\\n" +
      "Läuft gerade ein Job, geht der Server erst danach aus.\\n" +
      "Ist noch ein anderer Nutzer im 20-Minuten-Fenster aktiv, muss " +
      "er den Stopp ebenfalls bestätigen.")) {
      return;
    }
    btn.disabled = true;
    const msg = document.getElementById("action-msg");
    msg.textContent = "Frage Abschaltung ab …";
    try {
      const key = localStorage.getItem(KEY_SLOT);
      const headers = key ? { Authorization: "Bearer " + key } : {};
      const r = await fetch("/stop", { method: "POST", headers });
      let b = {};
      try { b = await r.json(); } catch (e) { /* ignore */ }
      msg.textContent = (b && b.message) || (r.ok ? "OK" : "Fehler (" + r.status + ")");
      refreshShared(key);
    } catch (e) {
      msg.textContent = "Fehler: " + e;
    }
    btn.disabled = false;
  });
}
"""

# "Wartungsmodus" (admin only): the server stays on for good while active -
# idle shutdown and "Server abschalten" are blocked, and the server is woken
# up if it is off (Anton 28.11.). Toggled via POST /admin/maintenance.
_MAINTENANCE_JS = """
function initMaintenance() {
  const btn = document.getElementById("maintenance-btn");
  if (!btn) return;
  btn.addEventListener("click", async () => {
    const active = btn.classList.contains("active");
    const text = active
      ? "Wartungsmodus beenden? Der Server darf dann wieder nach der " +
        "Idle-Zeit abschalten."
      : "Wartungsmodus einschalten? Der Server bleibt dann dauerhaft an: " +
        "Idle-Abschaltung und 'Server abschalten' sind gesperrt. " +
        "Ist der Server aus, wird er geweckt.";
    if (!confirm(text)) return;
    btn.disabled = true;
    const msg = document.getElementById("action-msg");
    msg.textContent = "Wechsle Wartungsmodus …";
    try {
      const key = localStorage.getItem(KEY_SLOT);
      const headers = { "Content-Type": "application/json" };
      if (key) headers.Authorization = "Bearer " + key;
      const r = await fetch("/admin/maintenance", {
        method: "POST",
        headers: headers,
        body: JSON.stringify({ enabled: !active }),
      });
      let b = {};
      try { b = await r.json(); } catch (e) { /* ignore */ }
      const fallback = r.ok ? "OK" : "Fehler (" + r.status + ")";
      msg.textContent =
        (b && (b.message || (b.error && b.error.message))) || fallback;
      refreshShared(localStorage.getItem(KEY_SLOT));
    } catch (e) {
      msg.textContent = "Fehler: " + e;
    }
    btn.disabled = false;
  });
}
"""

_PERSONAL_JS = """
const KEY_SLOT = "llama_proxy_key";
let days = 30;
const $ = (id) => document.getElementById(id);

// "Prompt (neu)": fresh prompt tokens only — cached tokens are shown in
// their own column and not counted twice here (Anton: "nur frische sehen")
function freshPrompt(r) { return Math.max(0, (r.prompt || 0) - (r.cached || 0)); }
function usageCells(r) {
  return "<td>" + r.day + "</td><td>" + fmtInt(freshPrompt(r)) + "</td><td>" +
    fmtInt(r.completion) + "</td><td>" + fmtInt(r.cached) + "</td><td>" +
    fmtInt(r.requests) + "</td><td>" + fmtSecs(r.compute_seconds) + "</td>" +
    "<td>" + fmtSecs(r.idle_seconds) + "</td><td>" + fmtWh(r.energy_wh) + "</td>";
}
function renderUsage(d) {
  $("user-badge").textContent = d.user;
  const t = d.totals || {};
  const rows = d.daily || [];
  renderDist(d.today);
  const tbody = $("usage-tbody");
  tbody.innerHTML = "";
  if (!rows.length) {
    tbody.innerHTML =
      '<tr><td colspan="8" class="muted">Noch keine Nutzung in dem Zeitraum.</td></tr>';
  }
  for (const r of rows.slice().reverse()) {
    const tr = document.createElement("tr");
    tr.innerHTML = usageCells(r);
    tbody.appendChild(tr);
  }
  const tsum = {day: "Summe (" + days + " Tage)"};
  for (const k of ["prompt","completion","cached","requests","compute_seconds",
                   "idle_seconds","energy_wh"]) {
    tsum[k] = t[k] || 0;
  }
  $("usage-tfoot").innerHTML = "<tr>" + usageCells(tsum) + "</tr>";
}

function setLoginVisible(v) {
  $("login-card").hidden = !v;
  $("usage-card").hidden = v;
  $("dist-card").hidden = v;
  const pvCard = $("pv-card");
  if (pvCard) pvCard.hidden = v;
  const enCard = $("energy-card");
  if (enCard) enCard.hidden = v;
}

async function refresh() {
  const key = localStorage.getItem(KEY_SLOT);
  const r = await api("/usage/me?days=" + days, key);
  if (r.ok) {
    const d = await r.json();
    renderUsage(d);
    renderAccessLink(d.access_link);
    setLoginVisible(false);
    $("login-error").textContent = "";
  } else {
    renderAccessLink(null);
    setLoginVisible(true);
    let msg = "Anmeldung erforderlich.";
    try {
      const b = await r.json();
      if (b && b.error && b.error.message) msg = b.error.message;
    } catch (e) { /* keep default */ }
    $("login-error").textContent = msg;
  }
  await refreshShared(key);
}

$("login-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const key = $("login-key").value.trim();
  if (!key) return;
  localStorage.setItem(KEY_SLOT, key);
  refresh();
});
$("logout-btn").addEventListener("click", () => {
  localStorage.removeItem(KEY_SLOT);
  refresh();
});
$("days-select").addEventListener("change", (e) => {
  days = Number(e.target.value);
  refresh();
});

// --- access link ("🔗 Zugangslink"): <page>#a=<token> ----------------------
// The token is a web-only login (not the API key); the head script has
// already taken it out of the address bar.
function fmtDateTime(iso) {
  if (!iso) return "";
  return new Date(iso).toLocaleString("de-DE", {dateStyle: "medium", timeStyle: "short"});
}
function showLinkNote(ok, text) {
  const n = $("link-note");
  n.className = "card " + (ok ? "note-ok" : "note-bad");
  n.textContent = text;
  n.hidden = false;
}
function renderAccessLink(a) {
  const card = $("link-card");
  if (!a || !a.enabled || !(a.can_create || a.via_link)) {
    card.hidden = true;
    return;
  }
  card.hidden = false;
  $("link-create-btn").hidden = !a.can_create;
  $("link-logout-btn").hidden = !a.via_link;
  $("link-ttl").textContent = a.ttl_days;
  let status;
  if (a.via_link) {
    status = "Du bist über einen Zugangslink angemeldet (gültig bis " +
      fmtDateTime(a.expires_at) + "). „Abmelden“ vergisst ihn in diesem Browser.";
  } else {
    status = "Ein Link, der diesen Browser ohne API-Key anmeldet – z. B. auf dem Handy. " +
      "Gilt " + a.ttl_days + " Tage, nur für diese Seite.";
  }
  if (a.active) status += " Aktive Zugangslinks: " + a.active + ".";
  $("link-status").textContent = status;
}
async function useAccessLink(token) {
  const r = await api("/usage/me?days=" + days, token);
  if (r.ok) {
    const d = await r.json();
    localStorage.setItem(KEY_SLOT, token);
    const exp = d.access_link && d.access_link.expires_at;
    showLinkNote(true, "🔗 Mit einem Zugangslink angemeldet. Er ist jetzt in diesem " +
      "Browser gespeichert" + (exp ? " (gültig bis " + fmtDateTime(exp) + ")" : "") +
      " – „Abmelden“ vergisst ihn.");
  } else {
    // keep whatever was stored before; just say why the link did not work
    let msg = "Der Zugangslink ist ungültig, abgelaufen oder widerrufen.";
    try {
      const b = await r.json();
      if (b && b.error && b.error.message) msg = b.error.message;
    } catch (e) { /* keep default */ }
    showLinkNote(false, "🔗 " + msg);
  }
}
function linkFromHash() {
  const m = /(?:^|[#&])a=([^&]*)/.exec(location.hash);
  if (!m) return "";
  try { history.replaceState(history.state, "", location.pathname + location.search); }
  catch (e) { location.hash = ""; }
  try { return decodeURIComponent(m[1]); } catch (e) { return ""; }
}
// a link pasted into a tab that already shows the page only changes the hash
window.addEventListener("hashchange", () => {
  const token = linkFromHash();
  if (token) useAccessLink(token).then(refresh);
});

const linkDialog = $("link-dialog");
function resetLinkDialog() {
  $("link-step1").hidden = false;
  $("link-step2").hidden = true;
  $("link-url").value = "";  // closing forgets the link
  $("link-expiry").textContent = "";
  $("link-error").textContent = "";
  $("link-confirm-btn").disabled = false;
}
$("link-create-btn").addEventListener("click", () => {
  resetLinkDialog();  // every opening shows the warning again
  linkDialog.showModal();
});
linkDialog.addEventListener("close", resetLinkDialog);
$("link-confirm-btn").addEventListener("click", async () => {
  const btn = $("link-confirm-btn");
  btn.disabled = true;
  $("link-error").textContent = "";
  const key = localStorage.getItem(KEY_SLOT);
  try {
    const r = await fetch("/access-link", {
      method: "POST",
      headers: key ? { Authorization: "Bearer " + key } : {},
      cache: "no-store",
    });
    const b = await r.json().catch(() => null);
    if (!r.ok || !b || !b.token) {
      $("link-error").textContent = (b && b.error && b.error.message) ||
        "Zugangslink konnte nicht erzeugt werden (HTTP " + r.status + ").";
      btn.disabled = false;
      return;
    }
    $("link-url").value = location.origin + location.pathname + "#a=" + b.token;
    $("link-expiry").textContent = "Gültig bis " + fmtDateTime(b.expires_at) + ".";
    $("link-step1").hidden = true;
    $("link-step2").hidden = false;
    $("link-url").select();
    refresh();
  } catch (e) {
    $("link-error").textContent = "Netzwerkfehler – bitte erneut versuchen.";
    btn.disabled = false;
  }
});
$("link-copy-btn").addEventListener("click", async () => {
  const input = $("link-url");
  try {
    await navigator.clipboard.writeText(input.value);
  } catch (e) {
    input.select();  // http (no secure context): fall back to execCommand
    document.execCommand("copy");
  }
  $("link-copy-btn").textContent = "Kopiert";
  setTimeout(() => { $("link-copy-btn").textContent = "Kopieren"; }, 1500);
});
$("link-revoke-btn").addEventListener("click", async () => {
  if (!confirm("Alle deine Zugangslinks widerrufen? Browser, die damit " +
               "angemeldet sind, werden abgemeldet.")) return;
  const key = localStorage.getItem(KEY_SLOT);
  const r = await fetch("/access-link", {
    method: "DELETE",
    headers: key ? { Authorization: "Bearer " + key } : {},
    cache: "no-store",
  });
  const b = await r.json().catch(() => null);
  const msg = (b && (b.message || (b.error && b.error.message))) || "HTTP " + r.status;
  $("link-msg").textContent = msg;
  if (r.ok && key && key.startsWith("lpl-")) {
    // a link session has just revoked itself: forget it here as well
    localStorage.removeItem(KEY_SLOT);
    showLinkNote(true, "🔗 " + msg + " – du bist in diesem Browser abgemeldet.");
  } else if (r.ok) {
    $("link-note").hidden = true;
  }
  refresh();
});
$("link-logout-btn").addEventListener("click", () => {
  localStorage.removeItem(KEY_SLOT);
  $("link-note").hidden = true;
  refresh();
});

initWake();
initStop();
const startToken = window.__accessLinkToken || "";
window.__accessLinkToken = "";
(startToken ? useAccessLink(startToken) : Promise.resolve()).then(refresh);
setInterval(refresh, 15000);
"""

_PERSONAL_HTML = """<!doctype html>
<html lang="de">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>llama-proxy – meine Nutzung</title>
<script>
// Access link "#a=<token>": take it out of the address bar (and the history
// entry) at once, before anything else runs; keep it only in memory.
(function () {
  var m = /(?:^|[#&])a=([^&]*)/.exec(location.hash);
  if (!m) return;
  try { window.__accessLinkToken = decodeURIComponent(m[1]); } catch (e) { /* bad % */ }
  try { history.replaceState(history.state, "", location.pathname + location.search); }
  catch (e) { location.hash = ""; }
})();
</script>
<style>__CSS__</style>
</head>
<body>
<header>
  <h1>llama-proxy</h1>
  <span id="user-badge" class="badge user"></span>
</header>
<main>
  <p class="card" id="link-note" hidden></p>
  <section class="card" id="dist-card" hidden>
    <h2>Heute
      <span class="muted" style="font-size:.8rem;font-weight:400">· meine Server-an-Zeit</span>
    </h2>
    <div class="dist-track" id="dist-track">
      <div class="dist-seg prefill" id="dist-prefill"></div>
      <div class="dist-seg generation" id="dist-generation"></div>
      <div class="dist-seg idle" id="dist-idle"></div>
    </div>
    <div class="dist-legend muted" id="dist-legend"></div>
    <p class="muted" style="margin:.6rem 0 0">
      Verteilung meiner Server-an-Zeit heute: Prefill (Prompt-Verarbeitung),
      Generation (Antwort), Idle (Server an, nicht rechnend). Zeiträume,
      in denen der Server ausgeschaltet war, sind nicht enthalten.
    </p>
  </section>

  <section class="card">
    <h2>Live-Status</h2>
    <div class="row">
      <div><span class="k">Server</span><span id="st-state" class="badge">…</span></div>
      <div><span class="k">Modell</span><span id="st-model">…</span></div>
      <div><span class="k">Queue</span><span id="st-queue">…</span></div>
      <div><span class="k">Idle</span><span id="st-idle">…</span></div>
    </div>
    <p class="muted" style="margin:.6rem 0 0">
      <span id="st-boot">–</span> · Abschaltung in: <span id="st-shutdown">…</span><span id="st-pause"></span><span id="st-stop"></span>
    </p>
    <p class="row" style="margin:.7rem 0 0">
      <button id="wake-btn" type="button">Server wecken</button>
      <button id="stop-btn" type="button" class="danger">Server abschalten</button>
      <button id="idle-reset-btn" type="button" class="secondary">Abschaltung zurücksetzen</button>
      <span id="action-msg" class="muted"></span>
    </p>
  </section>

  <section class="card">
    <h2>Auslastung (letzte 12 Std.)</h2>
    <div class="row">
      <div><span class="k">GPU-Busy</span><span id="ld-busy">…</span></div>
      <div><span class="k">Jobs</span><span id="ld-jobs">…</span></div>
    </div>
    <div id="ld-graph" style="margin-top:.5rem"></div>
    <p class="muted" style="margin:.6rem 0 0">
      GPU-Auslastung je 5-Minuten-Bucket (Busy-Sekunden ÷ 5 min, max. 100 %)
      über die letzten 12 Stunden – alle Nutzer zusammen, rollierendes Fenster.
    </p>
  </section>

  <section class="card" id="pv-card" hidden>
    <h2>
      Strom &amp; PV
      <span id="pv-badge" class="badge" style="margin-left:.4rem"></span>
    </h2>
    <div class="row" id="pv-rows"></div>
    <div id="pv-surf" style="margin-top:.6rem"></div>
    <p class="muted" id="pv-note" style="margin:.6rem 0 0"></p>
  </section>

  <section class="card" id="energy-card" hidden>
    <h2>
      Verbrauch – letzte 30 Tage
      <span class="muted" style="font-size:.8rem;font-weight:400">· Solar vs. Netz</span>
    </h2>
    <div id="energy-chart"></div>
    <p class="muted" id="energy-note" style="margin:.5rem 0 0"></p>
  </section>

  <section class="card" id="usage-card" hidden>
    <h2>
      <span style="float:right"><label class="k">Zeitraum
        <select id="days-select">
          <option value="7">7 Tage</option>
          <option value="30" selected>30 Tage</option>
          <option value="90">90 Tage</option>
        </select>
      </label></span>
      Meine Nutzung
    </h2>
    <table>
      <thead>
        <tr><th>Datum</th><th>Prompt (neu)</th><th>Completion</th><th>Cached</th><th>Anfragen</th>
        <th>Rechenzeit</th><th>Idle</th><th>Strom</th></tr>
      </thead>
      <tbody id="usage-tbody"></tbody>
      <tfoot id="usage-tfoot"></tfoot>
    </table>
    <p class="muted" style="margin:.6rem 0 0">
      Rechenzeit = GPU-Berechnungszeit des LLM (llama.cpp timings,
      Prefill + Generation), pro Tag.
      Prompt (neu) = frische Prompt-Tokens (Cache-Treffer abgezogen);
      Cached = Prompt-Tokens, die der Server aus dem KV-Cache bedient hat.
      Idle = Zeit, in der der Server für dich an war, aber nicht rechnete
      (bei mehreren aktiven Nutzern anteilig aufgeteilt).
      Strom = Näherung aus den konfigurierten Durchschnittsverbräuchen
      (idle / prefill / generation in W) – später durch Messwerte ersetzt.
    </p>
  </section>

  <section class="card" id="link-card" hidden>
    <h2>Zugangslink</h2>
    <p class="muted" id="link-status" style="margin:0"></p>
    <p class="row" style="margin:.7rem 0 0">
      <button type="button" id="link-create-btn" aria-haspopup="dialog">🔗 Zugangslink</button>
      <button type="button" id="link-revoke-btn" class="secondary">
        Alle meine Zugangslinks widerrufen</button>
      <button type="button" id="link-logout-btn" class="secondary" hidden>Abmelden</button>
      <span id="link-msg" class="muted"></span>
    </p>
  </section>

  <dialog id="link-dialog" aria-labelledby="link-dialog-title">
    <form method="dialog" class="dialog-close">
      <button class="secondary" aria-label="Schließen">×</button>
    </form>
    <h2 id="link-dialog-title">Zugangslink erzeugen</h2>
    <p>
      Ein Zugangslink meldet einen Browser auf dieser Seite an, ohne dass du
      deinen API-Key eintippen musst – praktisch fürs Handy. Das ist bequemer,
      aber ein bisschen unsicherer.
    </p>
    <div class="warnbox">
      <p><strong>Bitte bedenke:</strong></p>
      <ul>
        <li>Wer den Link hat, sieht deine Nutzung und kann in deinem Namen
          „Server abschalten“ anmelden – auch wenn der Link weitergeleitet wird
          oder in einem Gruppenchat landet.</li>
        <li>Der Link bleibt in Chatverläufen, E-Mails, im Browserverlauf und in
          Lesezeichen gespeichert.</li>
        <li>Er gilt <span id="link-ttl">30</span> Tage – oder bis du ihn mit
          „Alle meine Zugangslinks widerrufen“ zurücknimmst. Löschen oder Sperren
          deines Keys macht ihn ebenfalls ungültig.</li>
        <li>Er gilt nur für diese Seite – nicht für die API (<code>/v1/…</code>)
          und nicht für die Admin-Seite. Dein API-Key steht nicht darin.</li>
      </ul>
    </div>
    <p class="muted">
      Gut zu wissen: Den Teil hinter <code>#</code> schickt der Browser nicht an
      den Server (nicht in Server-Logs, nicht im Referer), und die Seite nimmt
      ihn beim Öffnen sofort aus der Adresszeile.
    </p>
    <p>Sicherer bleibt: den Link nur an dich selbst schicken (z. B. aufs eigene
      Handy) und nicht mehr gebrauchte Links widerrufen.</p>
    <p id="link-step1">
      <button type="button" id="link-confirm-btn">Verstanden – Link erzeugen</button>
    </p>
    <div id="link-step2" hidden>
      <label for="link-url" class="k">Zugangslink (meldet an, solange er gilt)</label>
      <div class="row" style="margin-top:.3rem">
        <input type="text" id="link-url" readonly>
        <button type="button" id="link-copy-btn">Kopieren</button>
      </div>
      <p class="muted" id="link-expiry"></p>
    </div>
    <p class="error" id="link-error"></p>
  </dialog>

  <section class="card" id="login-card">
    <h2>Anmelden</h2>
    <p class="muted">
      Du kommst über das Tailnet. Gib deinen API-Key ein – er wird nur lokal
      in diesem Browser gespeichert und nirgends hochgeladen.
    </p>
    <form id="login-form">
      <input type="password" id="login-key" placeholder="lp-…" autocomplete="off" required>
      <button type="submit">Speichern &amp; laden</button>
      <button type="button" id="logout-btn" class="secondary">Abmelden</button>
    </form>
    <p class="error" id="login-error"></p>
  </section>
</main>
<footer>
  llama-proxy · <a href="/admin">Admin</a> · <a href="/ui">Status (alt)</a> · <a href="/healthz">healthz</a>
</footer>
<script>__STATUS_JS__
__PERSONAL_JS__</script>
</body>
</html>
"""

_ADMIN_JS = """
const KEY_SLOT = "llama_proxy_master_key";
let days = 30;
const $ = (id) => document.getElementById(id);

const USAGE_COLS = '<th>Datum</th><th>Prompt (neu)</th><th>Completion</th><th>Cached</th>' +
  '<th>Anfragen</th><th>Rechenzeit</th><th>Idle</th><th>Strom</th>';
function dailyTable(rows) {
  if (!rows.length) return '<p class="muted">keine Daten in dem Zeitraum</p>';
  let html = '<table><thead><tr>' + USAGE_COLS + '</tr></thead><tbody>';
  for (const r of rows.slice().reverse()) {
    html += "<tr>" + usageCells(r) + "</tr>";
  }
  return html + "</tbody></table>";
}
// "Prompt (neu)": fresh prompt tokens only — cached tokens are shown in
// their own column and not counted twice here (Anton: "nur frische sehen")
function freshPrompt(r) { return Math.max(0, (r.prompt || 0) - (r.cached || 0)); }
function usageCells(r) {
  return "<td>" + r.day + "</td><td>" + fmtInt(freshPrompt(r)) + "</td><td>" +
    fmtInt(r.completion) + "</td><td>" + fmtInt(r.cached) + "</td><td>" +
    fmtInt(r.requests) + "</td><td>" + fmtSecs(r.compute_seconds) + "</td>" +
    "<td>" + fmtSecs(r.idle_seconds) + "</td><td>" + fmtWh(r.energy_wh) + "</td>";
}

function renderAdmin(data, keys) {
  const users = Object.keys(data.users || {}).sort();
  renderDist(data.today);
  const fmtEur = (v) => Number(v || 0).toLocaleString("de-DE",
    {minimumFractionDigits: 2, maximumFractionDigits: 2}) + " €";
  let html = "";
  for (const name of users) {
    const t = data.users[name];
    // Stromkosten (Monat) – aktuelle Kalendermonat, unabhängig vom
    // gewählten Zeitraum (Anton 02.12.); fehlt, wenn [pv] deaktiviert ist
    const cost = t.cost_month_eur != null ? fmtEur(t.cost_month_eur) : "–";
    html += "<tr><td>" + name + "</td><td>" + fmtInt(freshPrompt(t)) + "</td><td>" +
      fmtInt(t.completion) + "</td><td>" + fmtInt(t.cached) + "</td><td>" +
      fmtInt(t.requests) + "</td><td>" + fmtSecs(t.compute_seconds) + "</td>" +
      "<td>" + fmtSecs(t.idle_seconds) + "</td><td>" + fmtWh(t.energy_wh) +
      "</td><td>" + cost + "</td></tr>";
  }
  $("users-tbody").innerHTML =
    html || '<tr><td colspan="9" class="muted">Noch keine Nutzungsdaten.</td></tr>';

  // Keep each user's <details> open/closed state across re-renders:
  // refresh() rebuilds the whole block every 15 s and used to drop the
  // "open" attribute (Anton 27.11: expanded rows collapsed on their own).
  const openNow = new Set(
    Array.from($("daily-block").querySelectorAll("details[open]"))
      .map((el) => el.getAttribute("data-user")));
  let dh = "";
  for (const name of users) {
    dh += '<details data-user="' + name + '"' + (openNow.has(name) ? " open" : "") +
      "><summary>" + name + "</summary><div class=\\\"dwrap\\\">" +
      dailyTable((data.daily || {})[name] || []) + "</div></details>";
  }
  $("daily-block").innerHTML = dh || '<p class="muted">Noch keine Nutzungsdaten.</p>';

  let kh = "";
  for (const k of (keys && keys.users) || []) {
    const rl = k.requests_per_hour ? k.requests_per_hour + " req/h" : "unbegrenzt";
    const tl = k.tokens_per_day ? fmtInt(k.tokens_per_day) + " tok/Tag" : "unbegrenzt";
    kh += "<tr><td>" + k.name + "</td><td><code>" + k.prefix + "…</code></td><td>" +
      k.priority + " (max " + k.max_priority + ")</td><td>" + rl + "</td><td>" +
      tl + "</td><td>" + (k.disabled ? "deaktiviert" : "aktiv") + "</td><td>" +
      (k.created_at || "") + "</td></tr>";
  }
  $("keys-tbody").innerHTML =
    kh || '<tr><td colspan="7" class="muted">Keine Keys angelegt.</td></tr>';
}

function setLoginVisible(v) {
  $("login-card").hidden = !v;
  $("data-cards").hidden = v;
  $("dist-card").hidden = v;
}

// llama-server Log (Admin): tail of the llama.cpp journald, polled by the
// proxy via SSH (setup: README "llama-server-Log abholen"). Hidden while the
// poll is disabled in the config.
async function refreshLlamaLogs(key) {
  const card = document.getElementById("log-card");
  if (!card) return;
  const r = await api("/admin/llama-logs?n=300", key);
  if (!r.ok) { card.style.display = "none"; return; }
  const d = await r.json();
  card.style.display = d.enabled ? "" : "none";
  if (!d.enabled) return;
  const st = d.state || {};
  const meta = document.getElementById("log-meta");
  const t = st.last_fetch_at
    ? new Date(st.last_fetch_at * 1000).toLocaleTimeString("de-DE") : "–";
  let m = "Abruf " + t + " · " + d.lines.length + " Zeilen"
    + " · gesamt " + (st.lines_total || 0);
  if (st.last_error) m += " · FEHLER: " + st.last_error;
  meta.textContent = m;
  meta.className = st.last_error ? "error" : "muted";
  const el = document.getElementById("log-view");
  // autoscroll nur, wenn der Leser schon unten ist (nicht mitten im Lesen yanken)
  const stick = el.scrollTop + el.clientHeight >= el.scrollHeight - 24;
  el.textContent = d.lines.join("\\n");
  if (stick) el.scrollTop = el.scrollHeight;
}

async function refresh() {
  const key = localStorage.getItem(KEY_SLOT);
  let ok = false;
  const r1 = await api("/admin/usage?days=" + days, key);
  const r2 = await api("/admin/keys", key);
  if (r1.ok && r2.ok) {
    renderAdmin(await r1.json(), await r2.json());
    ok = true;
  }
  if (!ok) {
    setLoginVisible(true);
    $("admin-error").textContent =
      "Master-Key erforderlich – wird nur lokal in diesem Browser gespeichert.";
  } else {
    setLoginVisible(false);
    $("admin-error").textContent = "";
  }
  await refreshLlamaLogs(key);
  await refreshShared(key);
}

$("login-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const key = $("login-key").value.trim();
  if (!key) return;
  localStorage.setItem(KEY_SLOT, key);
  refresh();
});
$("logout-btn").addEventListener("click", () => {
  localStorage.removeItem(KEY_SLOT);
  refresh();
});
$("days-select").addEventListener("change", (e) => {
  days = Number(e.target.value);
  refresh();
});
initWake();
initStop();
initMaintenance();
initPvRefresh();
initPayments();
refresh();
setInterval(refresh, 15000);
// Buchhaltung (Anton 02.12.): Kosten/Monat, Zahlungen/Monat, offener Stand
// (alle Kosten − alle Zahlungen) + manuelle Zahlungs-Erfassung.
function renderBookkeeping(bk) {
  const card = document.getElementById("book-card");
  if (!card) return;
  card.style.display = bk ? "" : "none";
  if (!bk) return;
  const fmtEur = (v) => Number(v || 0).toLocaleString("de-DE",
    {minimumFractionDigits: 2, maximumFractionDigits: 2}) + " €";
  const names = Object.keys(bk.users || {}).sort();
  document.getElementById("book-tbody").innerHTML = names.map((u) => {
    const r = bk.users[u];
    return "<tr><td>" + u + "</td><td>" + fmtEur(r.cost_month_eur) + "</td>" +
      "<td>" + fmtEur(r.paid_month_eur) + "</td><td>" +
      fmtEur(r.open_eur) + "</td></tr>";
  }).join("") ||
    '<tr><td colspan="4" class="muted">Noch keine Kosten oder Zahlungen.</td></tr>';
  // user select of the payment form
  const sel = document.getElementById("pay-user");
  const cur = sel.value;
  sel.innerHTML = names
    .map((u) => '<option value="' + u + '">' + u + "</option>")
    .join("");
  if (names.indexOf(cur) >= 0) sel.value = cur;
  // last payments (with delete for corrections)
  const ptbody = document.getElementById("pay-tbody");
  const pays = bk.payments || [];
  ptbody.innerHTML = pays.map((p) =>
    "<tr><td>" + p.date + "</td><td>" + p.user + "</td><td>" +
    fmtEur(p.amount_eur) + "</td><td>" + (p.note || "") + "</td><td>" +
    '<button type="button" class="secondary pay-del" data-id="' + p.id +
    '" title="Zahlung löschen">✕</button></td></tr>'
  ).join("") ||
    '<tr><td colspan="5" class="muted">Noch keine Zahlungen erfasst.</td></tr>';
  ptbody.querySelectorAll(".pay-del").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const id = btn.getAttribute("data-id");
      const key = localStorage.getItem(KEY_SLOT);
      const r = await fetch("/admin/payments/" + encodeURIComponent(id), {
        method: "DELETE",
        headers: key ? { Authorization: "Bearer " + key } : {},
      });
      if (r.ok) refresh();
    });
  });
}
function initPayments() {
  const form = document.getElementById("pay-form");
  if (!form) return;
  const dateEl = document.getElementById("pay-date");
  const pad = (v) => String(v).padStart(2, "0");
  const now = new Date();
  dateEl.value = now.getFullYear() + "-" + pad(now.getMonth() + 1) + "-" +
    pad(now.getDate());
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const user = document.getElementById("pay-user").value;
    const amount = Number(document.getElementById("pay-amount").value);
    const date = dateEl.value;
    const note = document.getElementById("pay-note").value.trim();
    const msg = document.getElementById("pay-msg");
    if (!user || !amount || amount <= 0 || !date) {
      msg.textContent = "Bitte Nutzer, Betrag (> 0) und Datum angeben.";
      return;
    }
    const key = localStorage.getItem(KEY_SLOT);
    const headers = { "Content-Type": "application/json" };
    if (key) headers.Authorization = "Bearer " + key;
    const r = await fetch("/admin/payments", {
      method: "POST",
      headers: headers,
      body: JSON.stringify({user: user, amount_eur: amount, date: date, note: note}),
    });
    let b = {};
    try { b = await r.json(); } catch (err) { /* ignore */ }
    if (r.ok) {
      msg.textContent = "Zahlung erfasst: " + amount.toLocaleString("de-DE") +
        " € (" + user + ")";
      document.getElementById("pay-amount").value = "";
      document.getElementById("pay-note").value = "";
      refresh();
    } else {
      msg.textContent = (b && b.error && b.error.message) ||
        "Fehler (" + r.status + ")";
    }
  });
}
// "Prognose neu laden" (master): force-refresh weather + SoC and re-set
// the current window's quota (e.g. after HA was down at the 05:00 rollover).
function initPvRefresh() {
  const btn = document.getElementById("pv-refresh-btn");
  if (!btn) return;
  btn.addEventListener("click", async () => {
    btn.disabled = true;
    const msg = document.getElementById("pv-refresh-msg");
    msg.textContent = "Lade Prognose + SoC neu …";
    try {
      const key = localStorage.getItem(KEY_SLOT);
      const headers = key ? { Authorization: "Bearer " + key } : {};
      const r = await fetch("/admin/pv/refresh", { method: "POST", headers });
      let b = {};
      try { b = await r.json(); } catch (e) { /* ignore */ }
      if (r.ok) {
        const q = b.quota || {};
        msg.textContent = "OK – Quota jetzt " +
          (q.quota_wh != null ? (q.quota_wh / 1000).toLocaleString("de-DE",
            {maximumFractionDigits: 2}) + " kWh/Tag" : "–");
      } else {
        msg.textContent = (b && b.error && b.error.message) ||
          "Fehler (" + r.status + ")";
      }
      refresh();
    } catch (e) {
      msg.textContent = "Fehler: " + e;
    }
    btn.disabled = false;
  });
}
"""

_ADMIN_HTML = """<!doctype html>
<html lang="de">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>llama-proxy – Admin</title>
<style>__CSS__</style>
</head>
<body>
<header>
  <h1>llama-proxy – Admin</h1>
  <a href="/" class="badge user">zurück</a>
</header>
<main>
  <p class="card" id="link-note" hidden></p>
  <section class="card" id="dist-card" hidden>
    <h2>Heute
      <span class="muted" style="font-size:.8rem;font-weight:400">· alle Nutzer</span>
    </h2>
    <div class="dist-track" id="dist-track">
      <div class="dist-seg prefill" id="dist-prefill"></div>
      <div class="dist-seg generation" id="dist-generation"></div>
      <div class="dist-seg idle" id="dist-idle"></div>
    </div>
    <div class="dist-legend muted" id="dist-legend"></div>
    <p class="muted" style="margin:.6rem 0 0">
      Verteilung der Server-an-Zeit heute (alle Nutzer): Prefill
      (Prompt-Verarbeitung), Generation (Antwort), Idle (Server an, nicht
      rechnend). Zeiträume, in denen der Server ausgeschaltet war, sind
      nicht enthalten.
    </p>
  </section>

  <section class="card">
    <h2>Live-Status</h2>
    <div class="row">
      <div><span class="k">Server</span><span id="st-state" class="badge">…</span></div>
      <div><span class="k">Modell</span><span id="st-model">…</span></div>
      <div><span class="k">Queue</span><span id="st-queue">…</span></div>
      <div><span class="k">Idle</span><span id="st-idle">…</span></div>
    </div>
    <p class="muted" style="margin:.6rem 0 0">
      <span id="st-boot">–</span> · Abschaltung in: <span id="st-shutdown">…</span><span id="st-pause"></span><span id="st-stop"></span>
    </p>
    <p class="row" style="margin:.7rem 0 0">
      <button id="wake-btn" type="button">Server wecken</button>
      <button id="stop-btn" type="button" class="danger">Server abschalten</button>
      <button id="idle-reset-btn" type="button" class="secondary">Abschaltung zurücksetzen</button>
      <button id="maintenance-btn" type="button" class="secondary"
        title="Server bleibt dauerhaft an – Abschaltung wird gesperrt.">Wartungsmodus</button>
      <span id="action-msg" class="muted"></span>
    </p>
  </section>

  <section class="card">
    <h2>Auslastung (letzte 12 Std.)</h2>
    <div class="row">
      <div><span class="k">GPU-Busy</span><span id="ld-busy">…</span></div>
      <div><span class="k">Jobs</span><span id="ld-jobs">…</span></div>
    </div>
    <div id="ld-graph" style="margin-top:.5rem"></div>
    <p class="muted" style="margin:.6rem 0 0">
      GPU-Auslastung je 5-Minuten-Bucket (Busy-Sekunden ÷ 5 min, max. 100 %)
      über die letzten 12 Stunden – alle Nutzer zusammen, rollierendes Fenster.
    </p>
  </section>

  <div id="data-cards">
    <section class="card">
      <h2>
        <span style="float:right"><label class="k">Zeitraum
          <select id="days-select">
            <option value="7">7 Tage</option>
            <option value="30" selected>30 Tage</option>
            <option value="90">90 Tage</option>
          </select>
        </label></span>
        Nutzer – Summe
      </h2>
      <table>
        <thead>
          <tr><th>User</th><th>Prompt (neu)</th><th>Completion</th><th>Cached</th><th>Anfragen</th>
          <th>Rechenzeit</th><th>Idle</th><th>Strom</th><th>Stromkosten (Monat)</th></tr>
        </thead>
        <tbody id="users-tbody"></tbody>
      </table>
      <p class="muted" style="margin:.6rem 0 0">
        Rechenzeit = GPU-Berechnungszeit des LLM (Prefill + Generation).
        Prompt (neu) = frische Prompt-Tokens (Cache-Treffer abgezogen);
        Cached = Prompt-Tokens, die der Server aus dem KV-Cache bedient hat.
        Idle = Server an, aber nicht rechnend; anteilig auf kürzlich aktive
        Nutzer aufgeteilt. Strom = Näherung aus konfigurierten
        Durchschnittsverbräuchen (idle / prefill / generation in W) –
        später durch Messwerte ersetzt.
      </p>
    </section>

    <section class="card">
      <h2>Nutzer – pro Tag</h2>
      <div id="daily-block"></div>
    </section>

    <section class="card" id="pv-card">
      <h2>
        <span style="float:right">
          <button id="pv-refresh-btn" type="button" class="secondary">Prognose neu laden</button>
          <span id="pv-refresh-msg" class="muted"></span>
        </span>
        Strom &amp; PV
      </h2>
      <div class="row" id="pv-rows"></div>
      <div id="pv-surf" style="margin-top:.6rem"></div>
      <p class="muted" id="pv-note" style="margin:.6rem 0 0"></p>
    </section>

    <section class="card" id="book-card">
      <h2>Buchhaltung – Strom</h2>
      <table>
        <thead>
          <tr><th>User</th><th>Kosten (Monat)</th><th>Zahlungen (Monat)</th>
          <th>offener Stand (Gesamt)</th></tr>
        </thead>
        <tbody id="book-tbody"></tbody>
      </table>
      <p class="muted" style="margin:.5rem 0 0">
        Kosten = Verbrauch zum PV-/Netzpreis, aktueller Kalendermonat.
        Offener Stand = alle Kosten − alle Zahlungen (seit Beginn).
        Zahlungen werden unten manuell erfasst.
      </p>
      <h3 style="margin:.9rem 0 .4rem;font-size:.9rem">Zahlung erfassen</h3>
      <form id="pay-form">
        <select id="pay-user" required></select>
        <input type="number" id="pay-amount" step="0.01" min="0.01"
          placeholder="Betrag (€)" required>
        <input type="date" id="pay-date" required>
        <input type="text" id="pay-note" placeholder="Notiz (optional)"
          style="flex:1 1 140px;padding:.55rem .7rem;font-size:.95rem;
          border:1px solid var(--line);border-radius:8px">
        <button type="submit">Erfassen</button>
        <span id="pay-msg" class="muted"></span>
      </form>
      <h3 style="margin:.9rem 0 .4rem;font-size:.9rem">Letzte Zahlungen</h3>
      <table>
        <thead>
          <tr><th>Datum</th><th>User</th><th>Betrag</th><th>Notiz</th><th></th></tr>
        </thead>
        <tbody id="pay-tbody"></tbody>
      </table>
    </section>

    <section class="card" id="energy-card">
      <h2>
        Verbrauch – letzte 30 Tage
        <span class="muted" style="font-size:.8rem;font-weight:400">
          · alle Nutzer, Solar vs. Netz</span>
      </h2>
      <div id="energy-chart"></div>
      <p class="muted" id="energy-note" style="margin:.5rem 0 0"></p>
    </section>

    <section class="card">
      <h2>Keys</h2>
      <table>
        <thead>
          <tr><th>Name</th><th>Präfix</th><th>Prio</th><th>Req-Limit</th><th>Token-Limit</th><th>Status</th><th>Erstellt</th></tr>
        </thead>
        <tbody id="keys-tbody"></tbody>
      </table>
      <p class="muted" style="margin:.6rem 0 0">
        Verwaltung über die Admin-API: <code>POST /admin/keys</code>,
        <code>PATCH/DELETE /admin/keys/&lt;name&gt;</code> (Master-Key).
      </p>
    </section>

    <section class="card" id="log-card" style="display:none">
      <h2>llama-server Log
        <span id="log-meta" class="muted"
          style="float:right;font-size:.8rem;font-weight:400"></span>
      </h2>
      <pre id="log-view" style="max-height:420px;overflow:auto;font-size:.78rem;line-height:1.35;
        padding:.7rem;background:rgba(0,0,0,.25);border:1px solid var(--line);border-radius:8px;
        white-space:pre-wrap;word-break:break-word"></pre>
      <p class="muted" style="margin:.6rem 0 0">
        Konsolenausgabe des llama.cpp-Servers (journald des Containers), vom Proxy
        über SSH abgeholt — lückenlos per journald-Cursor, ohne Duplikate. Lokal
        weggespeichert im data-Verzeichnis (<code>llama-server.log</code>, rotiert).
        Einrichtung: README „llama-server-Log abholen“.
      </p>
    </section>
  </div>

  <section class="card" id="login-card" hidden>
    <h2>Admin-Anmeldung</h2>
    <p class="muted">
      Diese Übersicht ist nur mit dem Master-Key erreichbar.
      Der Key wird nur lokal in diesem Browser gespeichert.
    </p>
    <form id="login-form">
      <input type="password" id="login-key" placeholder="Master-Key" autocomplete="off" required>
      <button type="submit">Speichern &amp; laden</button>
      <button type="button" id="logout-btn" class="secondary">Abmelden</button>
    </form>
    <p class="error" id="admin-error"></p>
  </section>
</main>
<footer>
  llama-proxy · <a href="/">persönliche Seite</a> · <a href="/ui">Status (alt)</a>
</footer>
<script>__STATUS_JS__
__MAINTENANCE_JS__
__ADMIN_JS__</script>
</body>
</html>
"""

PERSONAL_HTML = (
    _PERSONAL_HTML.replace("__CSS__", _CSS).replace("__STATUS_JS__", _STATUS_JS).replace(
        "__PERSONAL_JS__", _PERSONAL_JS
    )
)
ADMIN_HTML = (
    _ADMIN_HTML.replace("__CSS__", _CSS)
    .replace("__STATUS_JS__", _STATUS_JS)
    .replace("__MAINTENANCE_JS__", _MAINTENANCE_JS)
    .replace("__ADMIN_JS__", _ADMIN_JS)
)
