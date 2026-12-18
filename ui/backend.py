"""Network access for the FleetDeck dashboard.

The dashboard tier holds no model weights and issues no SQL writes:
  * predictions go to the Render FastAPI service over HTTPS;
  * the experiments table and the latency summary view are read from Supabase's
    REST API with the anon key, which row-level security limits to SELECT.
Only GET requests are ever sent to Supabase from this file.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import httpx


@dataclass
class Result:
    ok: bool
    data: Any = None
    state: str = "ok"          # ok | cold_start | outage | rejected | error
    message: str = ""
    status_code: int | None = None
    fetched_at: float = field(default_factory=time.time)


class FleetBackend:
    def __init__(self, api_base: str, supabase_url: str, anon_key: str):
        api_base, supabase_url, anon_key = (_clean(x) for x in (api_base, supabase_url, anon_key))
        self.api = api_base.rstrip("/")
        self.sb = supabase_url.rstrip("/") + "/rest/v1"
        self._sb_headers = {"apikey": anon_key, "Authorization": f"Bearer {anon_key}"}

    # ---- FastAPI on Render --------------------------------------------------
    def _api(self, method: str, path: str, timeout: float, **kw) -> Result:
        try:
            r = httpx.request(method, self.api + path, timeout=timeout, **kw)
        except httpx.TimeoutException:
            return Result(False, state="cold_start",
                          message="The service did not answer in time. Render's free plan sleeps after 15 idle "
                                  "minutes and takes about a minute to wake up.")
        except httpx.HTTPError as exc:
            return Result(False, state="outage", message=f"Could not reach the service ({exc.__class__.__name__}).")
        if r.status_code in (502, 503, 504):
            detail = _detail(r)
            if detail.get("error") in ("models_loading",) or r.status_code in (502, 504):
                return Result(False, state="cold_start", status_code=r.status_code,
                              message=detail.get("message", "The service is starting up."))
            return Result(False, state="outage", status_code=r.status_code,
                          message=detail.get("message", f"The service returned HTTP {r.status_code}."))
        if r.status_code == 422:
            return Result(False, state="rejected", status_code=422, message="The service rejected the input: " + _first_error(r))
        if r.status_code == 429:
            return Result(False, state="rejected", status_code=429, message="Rate limit reached. Wait a minute and try again.")
        if r.status_code >= 400:
            return Result(False, state="error", status_code=r.status_code, message=f"HTTP {r.status_code}: {r.text[:200]}")
        return Result(True, data=r.json(), status_code=r.status_code)

    def health(self, timeout: float = 8.0) -> Result:
        res = self._api("GET", "/healthz", timeout)
        if res.ok and res.data.get("status") == "loading":
            return Result(False, data=res.data, state="cold_start", message="The service is up and loading its models.")
        if res.ok and res.data.get("status") == "error":
            return Result(False, data=res.data, state="outage", message=res.data.get("detail") or "Model loading failed.")
        return res

    def version(self) -> Result:
        return self._api("GET", "/version", 10)

    def predict(self, text: str) -> Result:
        return self._api("POST", "/predict", 90, json={"text": text, "include_baseline": True, "client": "fleetdeck"})

    def predict_batch(self, texts: list[str]) -> Result:
        return self._api("POST", "/predict_batch", 180, json={"texts": texts, "client": "fleetdeck"})

    def api_leaderboard(self) -> Result:
        return self._api("GET", "/experiments", 20)

    # ---- Supabase, anon key, read only ---------------------------------------
    def _sb_get(self, table: str, params: dict) -> Result:
        try:
            r = httpx.get(f"{self.sb}/{table}", params=params, headers=self._sb_headers, timeout=15)
        except httpx.HTTPError as exc:
            return Result(False, state="outage", message=f"Could not reach Supabase ({exc.__class__.__name__}).")
        if r.status_code >= 400:
            return Result(False, state="error", status_code=r.status_code, message=f"Supabase HTTP {r.status_code}: {r.text[:200]}")
        return Result(True, data=r.json())

    def experiments(self) -> Result:
        return self._sb_get("experiments", {"select": "*", "order": "headline_metric.desc"})

    def latency_summary(self) -> Result:
        return self._sb_get("prediction_latency_summary", {"select": "*"})


def _clean(value: str) -> str:
    """Remove whitespace and invisible characters pasted along with a secret."""
    return "".join(ch for ch in (value or "") if ch.isprintable() and not ch.isspace() and ch not in "\u200b\u200c\u200d\u2060\ufeff")


def _detail(r: httpx.Response) -> dict:
    try:
        d = r.json().get("detail", {})
        return d if isinstance(d, dict) else {"message": str(d)}
    except Exception:
        return {}


def _first_error(r: httpx.Response) -> str:
    try:
        e = r.json()["detail"][0]
        return f"{'.'.join(str(x) for x in e.get('loc', [])[1:])}: {e.get('msg')}"
    except Exception:
        return r.text[:150]
