"""Authentication and limit enforcement (phase 2).

Resolves the caller of a request (master key, user key, or the open dev
mode) and checks the per-user rate limits before a job is enqueued.
"""
from __future__ import annotations

import secrets
import time
from dataclasses import dataclass

from aiohttp import web

from .access_links import AccessLinkStore
from .keys import KeyStore, UserKey
from .ratelimit import RateLimiter
from .timeutil import local_midnight_ts
from .usage import UsageTracker


@dataclass
class Identity:
    name: str
    master: bool = False
    key: UserKey | None = None
    # logged in via an access link (web page only, see access_links.py)
    via_link: bool = False
    link_expires_at: float | None = None


def token_from_header(header: str) -> str:
    return header[7:] if header.startswith("Bearer ") else header


class Auth:
    def __init__(
        self,
        keys: KeyStore,
        limiter: RateLimiter,
        usage: UsageTracker,
        links: AccessLinkStore | None = None,
    ) -> None:
        self._keys = keys
        self._limiter = limiter
        self._usage = usage
        self._links = links

    def auth_required(self, master_key: str) -> bool:
        """Auth is required once any key (master or user) is configured."""
        return bool(master_key) or len(self._keys) > 0

    def resolve(self, request: web.Request, master_key: str) -> Identity | None:
        """Return the caller's identity, or None when the key is invalid."""
        token = token_from_header(request.headers.get("Authorization", ""))
        return self.resolve_token(token, master_key)

    def resolve_token(self, token: str, master_key: str) -> Identity | None:
        """Resolve a raw bearer token to an identity (no request needed)."""
        if not self.auth_required(master_key):
            return Identity(name="default")  # dev mode: no keys configured at all
        if master_key and secrets.compare_digest(token, master_key):
            return Identity(name="master", master=True)
        user = self._keys.lookup(token)
        if user is None or user.disabled:
            return None
        return Identity(name=user.name, master=False, key=user)

    def resolve_access_link(self, token: str) -> Identity | None:
        """Resolve an access-link token (web page only) to an identity.

        Valid only while the issuing user key still exists unchanged and is
        not disabled - removing/re-creating the user invalidates its links.
        Never grants master rights.
        """
        if self._links is None:
            return None
        link = self._links.lookup(token)
        if link is None:
            return None
        self._keys.reload_if_changed()
        user = self._keys.get(link.user)
        if user is None or user.disabled or user.prefix != link.key_prefix:
            return None
        return Identity(
            name=user.name, key=user, via_link=True, link_expires_at=link.expires_at
        )

    def rate_limit_error(self, ident: Identity, est_tokens: int) -> tuple[bool, int]:
        """Check the per-hour and per-day limits.

        Returns (violated, retry_after_s).
        """
        key = ident.key
        if ident.master or key is None:
            return False, 0
        ok, retry_after = self._limiter.allow(ident.name, key.requests_per_hour)
        if not ok:
            return True, retry_after
        if key.tokens_per_day > 0:
            used = self._usage.today_total(ident.name)
            if used + est_tokens > key.tokens_per_day:
                # limits reset at the next LOCAL (Europe/Berlin) midnight
                retry = int(local_midnight_ts(1) - time.time())
                return True, max(1, retry)
        return False, 0
