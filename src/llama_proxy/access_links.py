"""Access links ("Zugangslinks") for the personal web page.

A logged-in user (own API key) can create a link ``<page>/#a=<token>`` that
logs a browser in without typing the API key - e.g. on the phone. The token
is a dedicated, web-only credential:

  * format ``lpl-<id>.<secret>``: the id selects the record, the secret is
    checked against a salted SHA-256 hash with a constant-time comparison;
    the plaintext token is shown exactly once, at creation
  * valid for the web identity only (``/usage/me``, ``/stop``, ``/pv/*``) -
    never for the OpenAI API (``/v1/*``) or the admin API
  * expires after ``proxy.access_link_ttl_days``; revocable by the user
    (all own links) and by the admin (all links of a user)
  * bound to the issuing user key (its display prefix): removing and
    re-creating a user, or disabling it, invalidates its links

Records live in ``data/access_links.json`` (git-ignored like keys.json).
The token travels in the URL *fragment*, which browsers never send to the
server - so it is not in access logs or Referer headers.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
import time
from dataclasses import asdict, dataclass
from pathlib import Path

log = logging.getLogger("llama_proxy.access_links")

TOKEN_PREFIX = "lpl-"
ID_BYTES = 6
SECRET_BYTES = 24
MAX_PER_USER = 10


@dataclass
class AccessLink:
    id: str  # public handle (hex), not secret
    user: str
    key_prefix: str  # UserKey.prefix of the issuing key (binds link to that key)
    secret_hash: str
    created_at: float  # unix timestamp
    expires_at: float  # unix timestamp


def is_access_token(token: str) -> bool:
    return token.startswith(TOKEN_PREFIX)


class AccessLinkStore:
    """Create / verify / revoke access-link tokens (small JSON file)."""

    def __init__(self, path: str | os.PathLike) -> None:
        self._path = Path(path)
        self._salt = b""
        self._links: dict[str, AccessLink] = {}
        self._load()

    # -- file I/O -----------------------------------------------------------

    def _load(self) -> None:
        if not self._path.is_file():
            return
        try:
            with self._path.open("r", encoding="utf-8") as fh:
                raw = json.load(fh)
            salt = bytes.fromhex(raw.get("salt", ""))
            links = {
                meta["id"]: AccessLink(**meta) for meta in (raw.get("links") or [])
            }
        except (OSError, ValueError, TypeError, KeyError) as exc:
            # fail closed: an unreadable file means no valid links
            log.warning("access link file unreadable (%s); starting with none", exc)
            return
        self._salt = salt
        self._links = links

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "salt": self._salt.hex(),
            "links": [asdict(link) for link in self._links.values()],
        }
        tmp = self._path.with_name(self._path.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self._path)

    # -- helpers ------------------------------------------------------------

    def _hash(self, secret: str) -> str:
        return hashlib.sha256(self._salt + secret.encode("utf-8")).hexdigest()

    def _prune(self, now: float) -> bool:
        expired = [i for i, link in self._links.items() if link.expires_at <= now]
        for i in expired:
            del self._links[i]
        return bool(expired)

    # -- API ----------------------------------------------------------------

    def create(self, user: str, key_prefix: str, ttl_s: float) -> tuple[AccessLink, str]:
        """Create a link token; returns (record, plaintext token). One-shot."""
        now = time.time()
        self._prune(now)
        if len(self.active(user, now)) >= MAX_PER_USER:
            raise ValueError(
                f"zu viele aktive Zugangslinks (max. {MAX_PER_USER}) – "
                "bitte erst die alten widerrufen"
            )
        if not self._salt:
            self._salt = secrets.token_bytes(16)
        link_id = secrets.token_hex(ID_BYTES)
        while link_id in self._links:
            link_id = secrets.token_hex(ID_BYTES)
        secret = secrets.token_urlsafe(SECRET_BYTES)
        record = AccessLink(
            id=link_id,
            user=user,
            key_prefix=key_prefix,
            secret_hash=self._hash(secret),
            created_at=now,
            expires_at=now + ttl_s,
        )
        self._links[link_id] = record
        self._save()
        log.info("created access link %s for user %s", link_id, user)  # never the secret
        return record, f"{TOKEN_PREFIX}{link_id}.{secret}"

    def lookup(self, token: str) -> AccessLink | None:
        """Verify a token; None when malformed, unknown, wrong or expired."""
        if not is_access_token(token):
            return None
        link_id, sep, secret = token[len(TOKEN_PREFIX):].partition(".")
        if not sep or not link_id or not secret:
            return None
        record = self._links.get(link_id)
        if record is None:
            return None
        if not secrets.compare_digest(record.secret_hash, self._hash(secret)):
            return None
        if record.expires_at <= time.time():
            return None
        return record

    def active(self, user: str, now: float | None = None) -> list[AccessLink]:
        now = time.time() if now is None else now
        return [
            link
            for link in self._links.values()
            if link.user == user and link.expires_at > now
        ]

    def revoke_user(self, user: str) -> int:
        """Revoke all links of a user; returns the number removed."""
        ids = [i for i, link in self._links.items() if link.user == user]
        for i in ids:
            del self._links[i]
        pruned = self._prune(time.time())
        if ids or pruned:
            self._save()
        if ids:
            log.info("revoked %d access link(s) of user %s", len(ids), user)
        return len(ids)
