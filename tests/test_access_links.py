"""Access links ("Zugangslinks"): store, identity, endpoints, page."""
from __future__ import annotations

import json
import time

import aiohttp.web_request
import pytest
from conftest import chat_payload

from llama_proxy.access_links import MAX_PER_USER, TOKEN_PREFIX, AccessLinkStore
from llama_proxy.config import Config, ConfigError
from llama_proxy.routes_web import resolve_web_identity


def _bearer(token: str) -> dict:
    return {"Authorization": "Bearer " + token}


def _setup(app) -> str:
    """Master key + user "falko"; returns falko's API key."""
    app["cfg"].proxy.master_api_key = "mkey"
    _, key = app["keys"].create("falko")
    app["keys"].create("leo")
    return key


async def _create_link(client, key: str) -> str:
    resp = await client.post("/access-link", headers=_bearer(key))
    assert resp.status == 201, await resp.text()
    assert resp.headers["Cache-Control"] == "no-store"
    body = await resp.json()
    assert body["fragment"] == "#a=" + body["token"]
    return body["token"]


# --- store -------------------------------------------------------------------


def test_store_create_lookup_and_persist(tmp_path):
    path = tmp_path / "access_links.json"
    store = AccessLinkStore(path)
    record, token = store.create("falko", "lp-abc123456", ttl_s=3600)
    assert token.startswith(TOKEN_PREFIX)
    assert store.lookup(token) == record
    # only a salted hash is stored - never the plaintext token or secret
    raw = path.read_text()
    secret = token.split(".", 1)[1]
    assert secret not in raw and token not in raw
    # survives a restart
    again = AccessLinkStore(path)
    assert again.lookup(token) is not None


def test_store_rejects_wrong_and_malformed(tmp_path):
    store = AccessLinkStore(tmp_path / "l.json")
    _, token = store.create("falko", "lp-abc123456", ttl_s=3600)
    link_id = token[len(TOKEN_PREFIX):].split(".")[0]
    for bad in (
        "",
        "lp-not-a-link",
        TOKEN_PREFIX,
        TOKEN_PREFIX + link_id,
        TOKEN_PREFIX + link_id + ".",
        TOKEN_PREFIX + link_id + ".wrong-secret",
        TOKEN_PREFIX + "000000000000." + token.split(".", 1)[1],
    ):
        assert store.lookup(bad) is None, bad


def test_store_expiry_and_revoke(tmp_path, monkeypatch):
    store = AccessLinkStore(tmp_path / "l.json")
    _, token = store.create("falko", "lp-abc123456", ttl_s=60)
    _, other = store.create("leo", "lp-def123456", ttl_s=3600)
    now = time.time()
    monkeypatch.setattr("llama_proxy.access_links.time.time", lambda: now + 61)
    assert store.lookup(token) is None  # expired
    assert store.lookup(other) is not None
    assert store.revoke_user("leo") == 1
    assert store.lookup(other) is None


def test_store_limit_per_user(tmp_path):
    store = AccessLinkStore(tmp_path / "l.json")
    for _ in range(MAX_PER_USER):
        store.create("falko", "lp-abc123456", ttl_s=3600)
    with pytest.raises(ValueError):
        store.create("falko", "lp-abc123456", ttl_s=3600)
    store.create("leo", "lp-def123456", ttl_s=3600)  # other users unaffected


def test_store_unreadable_file_fails_closed(tmp_path):
    path = tmp_path / "l.json"
    path.write_text("{not json")
    store = AccessLinkStore(path)
    assert store.lookup(TOKEN_PREFIX + "abc.def") is None


# --- config ------------------------------------------------------------------


def test_config_defaults_and_validation(tmp_path):
    cfg = Config.defaults()
    assert cfg.proxy.access_links is True
    assert cfg.proxy.access_link_ttl_days == 30
    f = tmp_path / "config.toml"
    f.write_text("[proxy]\naccess_links = false\naccess_link_ttl_days = 7\n")
    cfg = Config.load(f)
    assert cfg.proxy.access_links is False
    assert cfg.proxy.access_link_ttl_days == 7
    f.write_text("[proxy]\naccess_link_ttl_days = 0\n")
    with pytest.raises(ConfigError):
        Config.load(f)


# --- identity ----------------------------------------------------------------


async def test_link_logs_into_web_identity(app_env):
    app, client = app_env
    key = _setup(app)
    token = await _create_link(client, key)
    ident = resolve_web_identity(app["auth"], app["cfg"], token, "127.0.0.1")
    assert ident is not None
    assert ident.name == "falko"
    assert ident.via_link and not ident.master
    resp = await client.get("/usage/me", headers=_bearer(token))
    assert resp.status == 200
    body = await resp.json()
    assert body["user"] == "falko"
    assert body["access_link"]["via_link"] is True
    assert body["access_link"]["can_create"] is False
    assert body["access_link"]["expires_at"]


async def test_link_is_not_an_api_or_admin_key(app_env):
    app, client = app_env
    key = _setup(app)
    token = await _create_link(client, key)
    resp = await client.post("/v1/chat/completions", json=chat_payload(), headers=_bearer(token))
    assert resp.status == 401
    resp = await client.get("/admin/keys", headers=_bearer(token))
    assert resp.status == 403


async def test_invalid_link_from_lan_fails_closed(app_env, monkeypatch):
    app, client = app_env
    _setup(app)
    monkeypatch.setattr(
        aiohttp.web_request.BaseRequest, "remote", property(lambda self: "10.99.5.50")
    )
    resp = await client.get("/usage/me", headers=_bearer(TOKEN_PREFIX + "abc.def"))
    assert resp.status == 401  # no fallback to the LAN identity
    body = await resp.json()
    assert body["error"]["access_link_invalid"] is True
    assert "Zugangslink" in body["error"]["message"]


async def test_link_dies_with_its_key(app_env):
    app, client = app_env
    key = _setup(app)
    token = await _create_link(client, key)
    app["keys"].set_disabled("falko", True)
    assert (await client.get("/usage/me", headers=_bearer(token))).status == 401
    app["keys"].set_disabled("falko", False)
    assert (await client.get("/usage/me", headers=_bearer(token))).status == 200
    # re-created user with the same name: the old link must not revive.
    # Use the key store directly to keep the link record (the admin API
    # would revoke it on removal).
    app["keys"].remove("falko")
    app["keys"].create("falko")
    assert app["access_links"].active("falko")
    assert (await client.get("/usage/me", headers=_bearer(token))).status == 401


async def test_switch_off_rejects_existing_links(app_env):
    app, client = app_env
    key = _setup(app)
    token = await _create_link(client, key)
    app["cfg"].proxy.access_links = False
    resp = await client.get("/usage/me", headers=_bearer(token))
    assert resp.status == 401
    assert "ausgeschaltet" in (await resp.json())["error"]["message"]
    resp = await client.post("/access-link", headers=_bearer(key))
    assert resp.status == 403
    body = await (await client.get("/usage/me", headers=_bearer(key))).json()
    assert body["access_link"]["enabled"] is False
    assert body["access_link"]["can_create"] is False


# --- who may create links ------------------------------------------------------


async def test_create_requires_own_user_key(app_env, monkeypatch):
    app, client = app_env
    key = _setup(app)
    body = await (await client.get("/usage/me", headers=_bearer(key))).json()
    assert body["access_link"]["can_create"] is True
    # master key: no admin links
    assert (await client.post("/access-link", headers=_bearer("mkey"))).status == 403
    # a link session cannot mint new links (no endless extension)
    token = await _create_link(client, key)
    assert (await client.post("/access-link", headers=_bearer(token))).status == 403
    # no key at all (tailnet) -> 401; LAN fallback without key -> 401 as well
    assert (await client.post("/access-link")).status == 401
    monkeypatch.setattr(
        aiohttp.web_request.BaseRequest, "remote", property(lambda self: "10.99.5.50")
    )
    assert (await client.post("/access-link")).status == 401


# --- revocation ------------------------------------------------------------------


async def test_user_revokes_own_links(app_env):
    app, client = app_env
    key = _setup(app)
    t1 = await _create_link(client, key)
    t2 = await _create_link(client, key)
    body = await (await client.get("/usage/me", headers=_bearer(key))).json()
    assert body["access_link"]["active"] == 2
    # also possible from a link session (which ends with it)
    resp = await client.delete("/access-link", headers=_bearer(t1))
    assert resp.status == 200
    assert (await resp.json())["revoked"] == 2
    for t in (t1, t2):
        assert (await client.get("/usage/me", headers=_bearer(t))).status == 401
    # the API key itself is untouched
    assert (await client.get("/usage/me", headers=_bearer(key))).status == 200


async def test_admin_revokes_and_lists(app_env):
    app, client = app_env
    key = _setup(app)
    token = await _create_link(client, key)
    users = (await (await client.get("/admin/keys", headers=_bearer("mkey"))).json())["users"]
    assert {u["name"]: u["access_links"] for u in users} == {"falko": 1, "leo": 0}
    # only the master key may revoke other users' links
    resp = await client.delete("/admin/access-links/falko", headers=_bearer(key))
    assert resp.status == 403
    resp = await client.delete("/admin/access-links/falko", headers=_bearer("mkey"))
    assert resp.status == 200
    assert (await resp.json())["revoked"] == 1
    assert (await client.get("/usage/me", headers=_bearer(token))).status == 401


async def test_admin_key_removal_drops_links(app_env):
    app, client = app_env
    key = _setup(app)
    await _create_link(client, key)
    resp = await client.delete("/admin/keys/falko", headers=_bearer("mkey"))
    assert resp.status == 204
    assert app["access_links"].active("falko") == []
    raw = json.loads((app["access_links"]._path).read_text())
    assert raw["links"] == []


# --- page ----------------------------------------------------------------------


async def test_page_strips_fragment_first_and_warns(app_env):
    _, client = app_env
    html = await (await client.get("/")).text()
    head = html.split("</head>", 1)[0]
    # the fragment is removed in <head>, before the page's own scripts run
    assert "history.replaceState" in head and "a=" in head
    assert head.index("replaceState") < html.index("__accessLinkToken = \"\"")
    # warning dialog: explains the risk before a link is shown
    assert '<dialog id="link-dialog"' in html
    assert "Verstanden – Link erzeugen" in html
    assert "Wer den Link hat" in html
    assert 'id="link-step2" hidden' in html
    # the token never goes into a query string
    assert "?a=" not in html
