"""InboxBrief API: fine-tuned t5-small e-mail summarizer vs. zero-shot t5-small.

Endpoints
  POST /predict            fine-tuned summary (optionally with the baseline); logs one predictions row
  POST /predict_zero_shot  zero-shot baseline summary; logs one predictions row
  POST /predict_batch      a batch through both models (used by FleetDeck's Cost & Latency tab)
  GET  /experiments        leaderboard read from Supabase, with 95% CIs
  GET  /healthz            liveness and readiness (distinguishes "loading" from "error")
  GET  /version            build, models and served experiment ids
  GET  /metrics            request counts, latency percentiles, logging health, memory
"""
from __future__ import annotations

import os
import statistics
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager, contextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

try:  # Unix only (Render); absent on Windows
    import resource
except ImportError:  # pragma: no cover
    resource = None

from app.config import APP_VERSION, Settings
from app.models import Summarizer, T5Summarizer
from app.schemas import (BatchItem, BatchRequest, BatchResponse, Health, ModelOutput, PredictRequest,
                         PredictResponse, ZeroShotRequest, ZeroShotResponse)
from app.store import Store
from app.text_utils import request_hash
from db.supabase_rest import SupabaseError, SupabaseREST


class ServiceState:
    """Everything the endpoints need. Tests build one with fake models and a fake store."""

    def __init__(self, settings: Settings, store: Store,
                 fine_tuned: Summarizer | None = None, zero_shot: Summarizer | None = None):
        self.settings = settings
        self.store = store
        self.fine_tuned = fine_tuned
        self.zero_shot = zero_shot
        self.load_error: str | None = None
        # Render's 512 MB instance holds torch plus ONE int8 t5-small comfortably, not two.
        # With MAX_RESIDENT_MODELS=1 the models take turns: the one a request needs is loaded
        # (about a second from the pre-quantized file) and the other is freed first.
        self.max_resident = int(os.environ.get("MAX_RESIDENT_MODELS", "1"))
        self.swaps = 0
        self.swap_ms = 0.0
        self._infer_lock = threading.RLock()
        self.started = time.time()
        self.ft_exp_id = settings.fine_tuned_experiment_id
        self.zs_exp_id = settings.zero_shot_experiment_id
        self.latencies: dict[str, deque] = defaultdict(lambda: deque(maxlen=1000))
        self.requests: dict[str, int] = defaultdict(int)
        self.errors: dict[str, int] = defaultdict(int)
        self._hits: dict[str, deque] = defaultdict(deque)

    @property
    def ready(self) -> bool:
        return self.fine_tuned is not None and self.zero_shot is not None

    def load_models(self) -> None:
        try:
            s = self.settings
            ft = T5Summarizer("fine_tuned", s.fine_tuned_model, s.quantize).load()
            zs = T5Summarizer("zero_shot", s.zero_shot_model, s.quantize, tokenizer=ft.tokenizer)
            if self.max_resident >= 2:
                zs.load()
            self.fine_tuned, self.zero_shot = ft, zs
        except Exception as exc:  # surfaced through /healthz instead of crashing the process
            self.load_error = f"{exc.__class__.__name__}: {exc}"

    @contextmanager
    def using(self, role: str):
        """Hold the inference lock and make sure `role`'s model is in memory."""
        with self._infer_lock:
            model = getattr(self, role)
            if not getattr(model, "loaded", True):
                other = self.zero_shot if role == "fine_tuned" else self.fine_tuned
                if self.max_resident < 2 and getattr(other, "loaded", False):
                    other.unload()
                t0 = time.perf_counter()
                model.load()
                self.swaps += 1
                self.swap_ms += (time.perf_counter() - t0) * 1000
            yield model

    def resolve_experiment_ids(self) -> None:
        if self.ft_exp_id and self.zs_exp_id:
            return
        try:
            ids = self.store.served_experiment_ids()
        except SupabaseError:
            return
        self.ft_exp_id = self.ft_exp_id or ids.get("fine_tuned")
        self.zs_exp_id = self.zs_exp_id or ids.get("zero_shot")

    def allow(self, ip: str) -> bool:
        """Sliding one-minute window per client address (abuse and cost control)."""
        now = time.monotonic()
        q = self._hits[ip]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= self.settings.rate_limit_per_minute:
            return False
        q.append(now)
        return True


def input_warnings(text: str) -> list[str]:
    """Flags inputs outside what the model was trained on (see the model card)."""
    w: list[str] = []
    words = len(text.split())
    letters = [c for c in text if c.isalpha()]
    if letters and sum(1 for c in letters if not c.isascii()) / len(letters) > 0.2:
        w.append("non_english_text: the model was trained on English business e-mail only; the summary may be wrong")
    if words < 5:
        w.append("very_short_input: fewer than 5 words; the summary may just repeat the input")
    if words > 250:
        w.append("long_input: over 250 words; only the first ~256 tokens are read")
    return w


def create_app(state: ServiceState | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        st: ServiceState = app.state.svc
        if not st.ready and st.settings.load_models_on_startup:
            # Load in the background so the port opens at once and /healthz can report "loading"
            # during a cold start, rather than the platform seeing a dead process.
            threading.Thread(target=st.load_models, daemon=True).start()
        threading.Thread(target=st.resolve_experiment_ids, daemon=True).start()
        yield

    app = FastAPI(title="InboxBrief API", version=APP_VERSION, lifespan=lifespan,
                  description="Fine-tuned t5-small e-mail subject-line summarizer vs. a zero-shot baseline.")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])

    if state is None:
        settings = Settings()
        db = SupabaseREST(settings.supabase_url, settings.supabase_key) if settings.supabase_url and settings.supabase_key else None
        state = ServiceState(settings, Store(db))
    app.state.svc = state

    def svc(request: Request) -> ServiceState:
        return request.app.state.svc

    def ready_models(request: Request, st: ServiceState = Depends(svc)) -> ServiceState:
        ip = request.client.host if request.client else "unknown"
        if not st.allow(ip):
            raise HTTPException(429, detail={"error": "rate_limited", "message": "Too many requests; wait a minute."})
        if st.load_error:
            raise HTTPException(503, detail={"error": "model_load_failed", "message": st.load_error})
        if not st.ready:
            raise HTTPException(503, detail={"error": "models_loading",
                                             "message": "The service is starting and loading its models. Retry in about 30 seconds."},
                                headers={"Retry-After": "30"})
        return st

    def _track(st: ServiceState, endpoint: str, ms: float) -> None:
        st.requests[endpoint] += 1
        st.latencies[endpoint].append(ms)

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest, st: ServiceState = Depends(ready_models)):
        roles = ["fine_tuned"] + (["zero_shot"] if req.include_baseline else [])
        if getattr(st.zero_shot, "loaded", False) and len(roles) == 2:
            roles.reverse()  # use the model already in memory first: one swap per call, not two
        out = {}
        for role in roles:
            with st.using(role) as m:
                out[role] = m.summarize([req.text])[0]
        ft, zs = out["fine_tuned"], out.get("zero_shot")
        h = request_hash(req.text, st.settings.hash_secret)
        logged, pid = st.store.log_prediction({
            "request_hash": h,
            "fine_tuned_output": ft.text,
            "zero_shot_output": zs.text if zs else None,
            "latency_ms": round(ft.latency_ms, 2),
            "zero_shot_latency_ms": round(zs.latency_ms, 2) if zs else None,
            "served_by_experiment_id": st.ft_exp_id,
            "endpoint": "/predict",
            "input_chars": len(req.text),
            "client": req.client,
        })
        _track(st, "/predict", ft.latency_ms)
        return PredictResponse(
            fine_tuned=ModelOutput(summary=ft.text, latency_ms=round(ft.latency_ms, 1), experiment_id=st.ft_exp_id, model=st.fine_tuned.name),
            zero_shot=ModelOutput(summary=zs.text, latency_ms=round(zs.latency_ms, 1), experiment_id=st.zs_exp_id, model=st.zero_shot.name) if zs else None,
            request_hash=h, logged=logged, prediction_id=pid, warnings=input_warnings(req.text))

    @app.post("/predict_zero_shot", response_model=ZeroShotResponse)
    def predict_zero_shot(req: ZeroShotRequest, st: ServiceState = Depends(ready_models)):
        with st.using("zero_shot") as m:
            zs = m.summarize([req.text])[0]
        h = request_hash(req.text, st.settings.hash_secret)
        logged, pid = st.store.log_prediction({
            "request_hash": h,
            "fine_tuned_output": None,
            "zero_shot_output": zs.text,
            "latency_ms": round(zs.latency_ms, 2),
            "zero_shot_latency_ms": round(zs.latency_ms, 2),
            "served_by_experiment_id": st.zs_exp_id,
            "endpoint": "/predict_zero_shot",
            "input_chars": len(req.text),
            "client": req.client,
        })
        _track(st, "/predict_zero_shot", zs.latency_ms)
        return ZeroShotResponse(
            zero_shot=ModelOutput(summary=zs.text, latency_ms=round(zs.latency_ms, 1), experiment_id=st.zs_exp_id, model=st.zero_shot.name),
            request_hash=h, logged=logged, prediction_id=pid, warnings=input_warnings(req.text))

    @app.post("/predict_batch", response_model=BatchResponse)
    def predict_batch(req: BatchRequest, st: ServiceState = Depends(ready_models)):
        t0 = time.perf_counter()
        order = ["zero_shot", "fine_tuned"] if getattr(st.zero_shot, "loaded", False) else ["fine_tuned", "zero_shot"]
        res = {}
        for role in order:
            with st.using(role) as m:
                res[role] = m.summarize(req.texts)
        fts, zss = res["fine_tuned"], res["zero_shot"]
        items = []
        for text, ft, zs in zip(req.texts, fts, zss):
            logged, _ = st.store.log_prediction({
                "request_hash": request_hash(text, st.settings.hash_secret),
                "fine_tuned_output": ft.text, "zero_shot_output": zs.text,
                "latency_ms": round(ft.latency_ms, 2), "zero_shot_latency_ms": round(zs.latency_ms, 2),
                "served_by_experiment_id": st.ft_exp_id, "endpoint": "/predict_batch",
                "input_chars": len(text), "client": req.client,
            })
            _track(st, "/predict_batch", ft.latency_ms)
            items.append(BatchItem(
                fine_tuned=ModelOutput(summary=ft.text, latency_ms=round(ft.latency_ms, 1), experiment_id=st.ft_exp_id, model="fine_tuned"),
                zero_shot=ModelOutput(summary=zs.text, latency_ms=round(zs.latency_ms, 1), experiment_id=st.zs_exp_id, model="zero_shot"),
                logged=logged))
        return BatchResponse(items=items, n=len(items),
                             fine_tuned_mean_ms=round(statistics.fmean(f.latency_ms for f in fts), 1),
                             zero_shot_mean_ms=round(statistics.fmean(z.latency_ms for z in zss), 1),
                             wall_ms=round((time.perf_counter() - t0) * 1000, 1))

    @app.get("/experiments")
    def experiments(st: ServiceState = Depends(svc)):
        try:
            rows = st.store.leaderboard()
        except SupabaseError as exc:
            return JSONResponse(status_code=503, content={"error": "experiment_store_unavailable", "message": str(exc)[:300]})
        # Comparable rows are those scored on the same split; flag any whose CI overlaps the best one's.
        best_by_split: dict[str, dict] = {}
        for r in rows:
            if r.get("headline_metric") is not None and r["eval_split"] not in best_by_split:
                best_by_split[r["eval_split"]] = r
        for r in rows:
            best = best_by_split.get(r["eval_split"])
            r["rank_in_split"] = 1 + sum(1 for o in rows if o["eval_split"] == r["eval_split"] and o["headline_metric"] > r["headline_metric"])
            r["ci_overlaps_best"] = bool(best and r["id"] != best["id"] and r.get("ci_high") is not None
                                         and best.get("ci_low") is not None and r["ci_high"] >= best["ci_low"])
        return {"metric": "rougeL", "n": len(rows), "experiments": rows}

    @app.get("/healthz", response_model=Health)
    def healthz(st: ServiceState = Depends(svc)):
        if st.load_error:
            return Health(status="error", models_ready=False, supabase_configured=st.store.configured, detail=st.load_error)
        if not st.ready:
            return Health(status="loading", models_ready=False, supabase_configured=st.store.configured,
                          detail=f"loading models for {int(time.time() - st.started)} s")
        status = "ok" if st.store.configured and not st.store.outbox else "degraded"
        detail = (None if status == "ok" else "Supabase is not configured; predictions are not being logged"
                  if not st.store.configured else f"{len(st.store.outbox)} prediction rows waiting to be logged")
        return Health(status=status, models_ready=True, supabase_configured=st.store.configured, detail=detail)

    @app.get("/version")
    def version(st: ServiceState = Depends(svc)):
        s = st.settings
        return {"app_version": APP_VERSION, "git_commit": s.git_commit, "task": "email-summarization (variant B)",
                "fine_tuned_model": s.fine_tuned_model, "zero_shot_model": s.zero_shot_model,
                "quantization": s.quantize, "fine_tuned_experiment_id": st.ft_exp_id,
                "zero_shot_experiment_id": st.zs_exp_id}

    @app.get("/metrics")
    def metrics(st: ServiceState = Depends(svc)):
        def pct(xs, q):
            xs = sorted(xs)
            return round(xs[min(len(xs) - 1, int(q * len(xs)))], 1) if xs else None

        per_endpoint = {ep: {"requests": st.requests[ep], "p50_ms": pct(lat, 0.5), "p95_ms": pct(lat, 0.95),
                             "mean_ms": round(statistics.fmean(lat), 1) if lat else None}
                        for ep, lat in st.latencies.items()}
        try:
            db_summary = st.store.latency_summary()
        except SupabaseError:
            db_summary = None
        rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource else None
        return {"uptime_s": round(time.time() - st.started), "models_ready": st.ready,
                "since_start": per_endpoint,
                "logging": {"rows_written": st.store.rows_written, "write_failures": st.store.write_failures,
                            "outbox_pending": len(st.store.outbox)},
                "predictions_last_30d": db_summary,
                "peak_memory_mb": round(rss_kb / 1024, 1) if rss_kb else None,
                "max_resident_models": st.max_resident,
                "model_swaps": st.swaps,
                "mean_swap_ms": round(st.swap_ms / st.swaps, 1) if st.swaps else None,
                "cpu_count": os.cpu_count()}

    return app


app = create_app() if os.environ.get("INBOXBRIEF_NO_AUTOAPP") != "1" else None
