"""Minimal Supabase (PostgREST) client over httpx.

The official supabase-py package pulls in auth, storage and realtime clients the
service never uses; three REST calls are all this project needs, and a thin
wrapper is easy to fake in tests.
"""
from __future__ import annotations

import os
from typing import Any, Iterable

import httpx


def clean_secret(value: str) -> str:
    """Drop whitespace and invisible characters (BOM, zero-width spaces, non-breaking
    spaces) that copying a key through chat apps or Windows editors can insert."""
    return "".join(ch for ch in (value or "") if ch.isprintable() and not ch.isspace() and ch not in "\u200b\u200c\u200d\u2060\ufeff")


class SupabaseError(RuntimeError):
    """Raised for any failed call, so callers can handle an outage in one place."""


class SupabaseREST:
    def __init__(self, url: str, key: str, timeout: float = 8.0, client: httpx.Client | None = None):
        url, key = clean_secret(url), clean_secret(key)
        if not url or not key:
            raise SupabaseError("SUPABASE_URL and a Supabase key are required")
        self.base = url.rstrip("/") + "/rest/v1"
        self._headers = {
            "apikey": key,
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }
        self._client = client or httpx.Client(timeout=timeout)

    @classmethod
    def from_env(cls, key_var: str = "SUPABASE_SERVICE_ROLE_KEY") -> "SupabaseREST":
        return cls(os.environ.get("SUPABASE_URL", ""), os.environ.get(key_var, ""))

    def _call(self, method: str, table: str, **kw: Any) -> Any:
        headers = {**self._headers, **kw.pop("headers", {})}
        try:
            r = self._client.request(method, f"{self.base}/{table}", headers=headers, **kw)
        except httpx.HTTPError as exc:  # DNS, timeout, connection refused, ...
            raise SupabaseError(f"{method} {table}: {exc.__class__.__name__}: {exc}") from exc
        if r.status_code >= 400:
            raise SupabaseError(f"{method} {table}: HTTP {r.status_code}: {r.text[:300]}")
        return r.json() if r.content else None

    def select(self, table: str, params: dict[str, str] | None = None) -> list[dict]:
        return self._call("GET", table, params=params or {"select": "*"})

    def insert(self, table: str, rows: dict | list[dict], upsert_on: str | None = None) -> list[dict]:
        prefer = "return=representation"
        params = {}
        if upsert_on:
            prefer += ",resolution=merge-duplicates"
            params["on_conflict"] = upsert_on
        return self._call("POST", table, json=rows, params=params, headers={"Prefer": prefer})

    def update(self, table: str, match: dict[str, str], values: dict) -> list[dict]:
        params = {k: f"eq.{v}" for k, v in match.items()}
        return self._call("PATCH", table, json=values, params=params, headers={"Prefer": "return=representation"})

    def insert_batched(self, table: str, rows: Iterable[dict], batch: int = 500, upsert_on: str | None = None) -> int:
        buf: list[dict] = []
        n = 0
        for row in rows:
            buf.append(row)
            if len(buf) >= batch:
                self._call("POST", table, json=buf, params={"on_conflict": upsert_on} if upsert_on else {},
                           headers={"Prefer": "return=minimal" + (",resolution=merge-duplicates" if upsert_on else "")})
                n += len(buf)
                buf = []
        if buf:
            self._call("POST", table, json=buf, params={"on_conflict": upsert_on} if upsert_on else {},
                       headers={"Prefer": "return=minimal" + (",resolution=merge-duplicates" if upsert_on else "")})
            n += len(buf)
        return n
