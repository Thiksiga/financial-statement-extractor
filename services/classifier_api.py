"""HTTP service for the D3 classifier: load the model once, then answer requests.

Run (one process = one copy of the model in memory):

    uvicorn services.classifier_api:app --host 0.0.0.0 --port 8000

Lifecycle
  startup   load weights -> build JSON-enforcer vocabulary -> warm-up generation -> ready
  running   POST /v1/classify, /v1/classify/batch, /v1/approve; no per-request model load
  shutdown  uvicorn drains in-flight requests

Standard production pieces
  /healthz   liveness  - process is up (always 200)
  /readyz    readiness - 200 only once the model is loaded and warm, else 503
  /v1/info   model, adapter, device, load count, catalogue versions
  bounded queue: when more than `max_queue` requests are in flight the service answers 503 +
  Retry-After instead of growing an unbounded backlog; model calls are serialised by a lock
  inside the client, quick-accepted / cached lines never wait for the model
  per-request timeout (504), X-Request-ID on every response, one access-log line per request
  configuration from environment variables (CLASSIFIER_*) or a .env file

Two backends (CLASSIFIER_BACKEND):
  hf      the model lives in this process (loaded once at startup; one generation at a time)
  server  the model lives in a llama.cpp / vLLM server (see scripts/run_llama_server.ps1); this
          service holds no weights, so any number of workers/replicas share ONE model copy and
          the server decodes several requests in parallel (llama-server --parallel N)

With backend=hf, scale out with replicas, not uvicorn workers: each worker would load its own
copy of the weights. With backend=server, workers are cheap.
"""
from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from services.metrics import Metrics
from services.tracking import Tracker, llama_slots_fn
from utilities.classifier import (SYSTEM_PROMPT, Assignment, BatchResult, HFTransformersClient,
                                  LineContext, LLMClient, LRUCache, OpenAICompatClient,
                                  TemplateClassifier, build_user_prompt, load_templates)

logging.basicConfig(level=os.environ.get("CLASSIFIER_LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("classifier_api")
ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CLASSIFIER_", env_file=".env", extra="ignore")

    backend: Literal["hf", "server"] = "hf"          # hf = in-process Transformers
    model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    adapter: str = "none"
    cache_dir: Optional[str] = None                   # Hugging Face download folder
    load_in_4bit: bool = False
    llm_url: Optional[str] = None                     # backend=server: llama.cpp / vLLM / Ollama, e.g. http://127.0.0.1:8080/v1
    llm_timeout_s: float = Field(120.0, gt=0)         # per call to the model server
    backend_wait_s: float = Field(120.0, ge=0)        # at startup, wait this long for the model server
    templates_db: Path = ROOT / "db" / "templates.db"
    use_quick_accept: bool = True
    warmup: bool = True
    max_queue: int = Field(32, ge=1)                  # in-flight requests per API process before 503
    cache_max_entries: int = Field(10_000, ge=1)      # answer cache size (least recently used evicted)
    cache_ttl_s: float = Field(0.0, ge=0)             # answer cache expiry in seconds; 0 = never expire
    # MLflow tracking (services/tracking.py). Off unless a tracking URI is set.
    mlflow_tracking_uri: Optional[str] = None         # e.g. sqlite:///mlflow.db or http://host:5000
    mlflow_experiment: str = "template-classifier"
    mlflow_run_name: Optional[str] = None
    mlflow_flush_s: float = Field(10.0, gt=0)         # how often buffered requests and metrics are uploaded
    mlflow_log_text: bool = True                      # False: log hashes instead of the requested text
    mlflow_sample_rate: float = Field(1.0, ge=0, le=1)  # share of accepted requests logged (rejections always are)
    api_workers: int = Field(1, ge=1)                 # how many uvicorn workers you started (logged only)
    request_timeout_s: float = Field(180.0, gt=0)     # per request, then 504
    max_batch: int = Field(200, ge=1)


# --------------------------------------------------------------------------- API models
class ClassifyResponse(BaseModel):
    request_id: str
    assignment: Assignment
    latency_ms: float


class BatchRequest(BaseModel):
    lines: list[LineContext] = Field(min_length=1)


class BatchResponse(BaseModel):
    request_id: str
    result: BatchResult
    latency_ms: float


class ApproveRequest(BaseModel):
    company: str = Field(min_length=1)
    table: Literal["PL", "BS"] = "PL"
    label: str = Field(min_length=1)
    template_id: str


# --------------------------------------------------------------------------- app factory
def build_llm(s: Settings) -> LLMClient:
    if s.backend == "server":
        if not s.llm_url:
            raise RuntimeError("CLASSIFIER_LLM_URL is required when CLASSIFIER_BACKEND=server")
        return OpenAICompatClient(s.llm_url, s.model, s.adapter, timeout=s.llm_timeout_s)
    return HFTransformersClient(s.model, s.adapter, s.cache_dir, load_in_4bit=s.load_in_4bit)


class Rejected(HTTPException):
    """A request refused before or during classification; `reason` feeds the metrics and MLflow."""

    def __init__(self, status_code: int, detail: str, reason: str, headers: dict | None = None) -> None:
        super().__init__(status_code, detail, headers=headers)
        self.reason = reason


def build_tracker(s: Settings, model, classifiers: dict, metrics: Metrics, cache) -> Tracker:
    slots_fn = llama_slots_fn(s.llm_url) if s.backend == "server" and s.llm_url else None
    slots = slots_fn() if slots_fn else None
    params = {
        "model": s.model, "adapter": s.adapter, "backend": s.backend, "llm_url": s.llm_url,
        "model_slots": slots["slots_total"] if slots else None,
        "queue_limit": s.max_queue, "request_timeout_s": s.request_timeout_s, "llm_timeout_s": s.llm_timeout_s,
        "max_batch": s.max_batch, "use_quick_accept": s.use_quick_accept,
        "cache_max_entries": s.cache_max_entries, "cache_ttl_s": s.cache_ttl_s,
        "api_workers_configured": s.api_workers, "api_pid": os.getpid(),
        "catalogue_PL": classifiers["PL"].version, "catalogue_BS": classifiers["BS"].version,
        "confidence_threshold": classifiers["PL"].threshold, "quick_accept_tau": classifiers["PL"].tau,
        "quick_accept_margin": classifiers["PL"].margin,
        "track_text": s.mlflow_log_text, "track_sample_rate": s.mlflow_sample_rate,
        "track_flush_s": s.mlflow_flush_s,
    }
    templates = [t.model_dump() for c in classifiers.values() for t in c.templates]
    return Tracker(s.mlflow_tracking_uri, s.mlflow_experiment, s.mlflow_run_name, flush_s=s.mlflow_flush_s,
                   log_text=s.mlflow_log_text, sample_rate=s.mlflow_sample_rate, params=params,
                   snapshot_fn=lambda: metrics.snapshot(cache.stats()), slots_fn=slots_fn,
                   system_prompt=SYSTEM_PROMPT, templates=templates)


def create_app(settings: Settings | None = None, llm: LLMClient | None = None,
               tracker: Tracker | None = None) -> FastAPI:
    """`llm` and `tracker` let tests inject stand-ins; production leaves them None."""
    s = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        t0 = time.perf_counter()
        model = llm or build_llm(s)
        if hasattr(model, "load"):                    # in-process model: load once, here
            log.info("loading model %s ...", s.model)
            await run_in_threadpool(model.load)
            log.info("model loaded in %.1fs", time.perf_counter() - t0)
        if hasattr(model, "healthy"):                 # model server: wait until it has loaded its model
            deadline = time.monotonic() + s.backend_wait_s
            while not await run_in_threadpool(model.healthy):
                if time.monotonic() >= deadline:
                    log.warning("model server not healthy after %.0fs; starting anyway, /readyz stays 503",
                                s.backend_wait_s)
                    break
                await asyncio.sleep(2)
        classifiers: dict[str, TemplateClassifier] = {}
        cache = LRUCache(s.cache_max_entries, s.cache_ttl_s)   # one bounded cache for both tables
        for table in ("PL", "BS"):                    # one classifier per table, ONE shared model
            classifiers[table] = TemplateClassifier(
                load_templates(table, s.templates_db), model, use_quick_accept=s.use_quick_accept,
                cache=cache)
        if s.warmup and hasattr(model, "warmup"):
            pl = classifiers["PL"]
            ctx = LineContext(label="warm-up line", table="PL")
            took = await run_in_threadpool(
                model.warmup, SYSTEM_PROMPT, build_user_prompt(ctx, pl.templates),
                pl.answer_model.model_json_schema())
            log.info("warm-up generation took %.1fs", took)
        app.state.llm, app.state.classifiers, app.state.settings = model, classifiers, s
        app.state.cache = cache
        app.state.started = time.time()
        tr = tracker
        if tr is None and s.mlflow_tracking_uri:
            tr = build_tracker(s, model, classifiers, metrics, cache)
        if tr is not None:
            if tr.snapshot_fn is None:                    # an injected tracker still reports the service metrics
                tr.snapshot_fn = lambda: metrics.snapshot(cache.stats())
            try:
                await run_in_threadpool(tr.start)         # may do disk or network I/O
            except Exception as exc:                      # noqa: BLE001  (tracking must not stop the service)
                log.warning("MLflow tracking disabled, could not start: %s: %s", type(exc).__name__, exc)
                tr = None
        app.state.tracker = tr
        app.state.ready = True
        log.info("ready in %.1fs", time.perf_counter() - t0)
        yield
        app.state.ready = False
        if tr is not None:
            await run_in_threadpool(tr.stop)              # flush the last requests, close the run

    app = FastAPI(title="Template classifier (D3)", version="1.0", lifespan=lifespan)
    app.state.ready = False
    app.state.tracker = None
    metrics = app.state.metrics = Metrics(queue_limit=s.max_queue)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        request.state.request_id = rid
        t = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = rid
        seconds = time.perf_counter() - t
        metrics.request(request.url.path, response.status_code, seconds)
        log.info("%s %s -> %s %.0fms rid=%s", request.method, request.url.path,
                 response.status_code, seconds * 1000, rid)
        return response

    # -- probes ------------------------------------------------------------------------
    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz(response: Response):
        if not app.state.ready:
            response.status_code = 503
            return {"status": "loading"}
        m = app.state.llm
        if hasattr(m, "healthy") and not await run_in_threadpool(m.healthy):
            response.status_code = 503                # model server went away: stop taking traffic
            return {"status": "model server unavailable"}
        return {"status": "ready"}

    @app.get("/v1/info")
    async def info():
        _require_ready()
        m = app.state.llm
        return {
            "model": m.model, "adapter": m.adapter,
            "device": getattr(m, "device", "remote"),
            "backend": s.backend,
            "model_load_count": getattr(m, "load_count", None),
            "catalogue_versions": {t: c.version for t, c in app.state.classifiers.items()},
            "uptime_s": round(time.time() - app.state.started, 1),
            "inflight": metrics.inflight, "queue_limit": s.max_queue,
            "cache": app.state.cache.stats(),
            "tracking": app.state.tracker.status() if app.state.tracker else None,
        }

    @app.get("/v1/stats")
    async def stats():
        """Requests, rejections, answer methods, in-flight, latency percentiles and cache, as JSON."""
        return metrics.snapshot(_cache_stats())

    @app.get("/metrics", response_class=PlainTextResponse)
    async def prometheus():
        return PlainTextResponse(metrics.prometheus(_cache_stats()),
                                 media_type="text/plain; version=0.0.4")

    # -- classification ----------------------------------------------------------------
    @app.post("/v1/classify", response_model=ClassifyResponse)
    async def classify(line: LineContext, request: Request):
        t = time.perf_counter()
        clf = app.state.classifiers[line.table] if app.state.ready else None
        try:
            a = await _run(lambda: _need(clf).classify(line), request.state.request_id)
        except HTTPException as exc:
            _track(request, "/v1/classify", line, None, exc.status_code, _ms(t), getattr(exc, "reason", None))
            raise
        metrics.answers([a])
        latency = _ms(t)
        _track(request, "/v1/classify", line, a, 200, latency)
        return ClassifyResponse(request_id=request.state.request_id, assignment=a, latency_ms=latency)

    @app.post("/v1/classify/batch", response_model=BatchResponse)
    async def classify_batch(body: BatchRequest, request: Request):
        if len(body.lines) > s.max_batch:
            metrics.reject("too_large")
            raise Rejected(413, f"batch larger than {s.max_batch} lines", "too_large")
        tables = {l.table for l in body.lines}
        if len(tables) != 1:
            raise HTTPException(422, "a batch must contain lines of one table")
        t = time.perf_counter()
        clf = app.state.classifiers[tables.pop()] if app.state.ready else None
        try:
            r = await _run(lambda: _need(clf).classify_batch(body.lines), request.state.request_id)
        except HTTPException as exc:
            for i, line in enumerate(body.lines):
                _track(request, "/v1/classify/batch", line, None, exc.status_code, _ms(t),
                       getattr(exc, "reason", None), i)
            raise
        metrics.answers(r.assignments)
        latency = _ms(t)
        for i, (line, a) in enumerate(zip(body.lines, r.assignments)):
            _track(request, "/v1/classify/batch", line, a, 200, latency, None, i)
        return BatchResponse(request_id=request.state.request_id, result=r, latency_ms=latency)

    @app.post("/v1/approve", status_code=204)
    async def approve(body: ApproveRequest):
        _require_ready()
        try:
            app.state.classifiers[body.table].approve(body.company, body.label, body.template_id)
        except ValueError as exc:
            raise HTTPException(422, str(exc))

    # -- helpers -----------------------------------------------------------------------
    def _ms(t0: float) -> float:
        return round((time.perf_counter() - t0) * 1000, 1)

    def _track(request, endpoint, line, assignment, status, latency_ms, reason=None, batch_index=None):
        """Hand one request to MLflow tracking (a queue put; never blocks the request)."""
        tr = getattr(app.state, "tracker", None)
        if tr is None:
            return
        tr.record(request_id=request.state.request_id, endpoint=endpoint, status=status,
                  rejected_reason=reason, line=line.model_dump(),
                  assignment=assignment.model_dump(mode="json") if assignment is not None else None,
                  latency_ms=latency_ms, batch_index=batch_index, in_flight=metrics.inflight)

    def _cache_stats():
        cache = getattr(app.state, "cache", None)
        return cache.stats() if cache is not None else None

    def _require_ready() -> None:
        if not app.state.ready:
            metrics.reject("not_ready")
            raise Rejected(503, "model is still loading", "not_ready", {"Retry-After": "5"})

    def _need(clf):
        if clf is None:
            _require_ready()
        return clf

    async def _run(fn, rid: str = "-"):
        """Run blocking inference off the event loop, with back-pressure and a timeout."""
        _require_ready()
        if not metrics.try_admit(s.max_queue):
            metrics.reject("queue_full")
            log.warning("rejected rid=%s reason=queue_full in_flight=%d limit=%d", rid, metrics.inflight, s.max_queue)
            raise Rejected(503, "server busy", "queue_full", {"Retry-After": "2"})
        try:
            return await asyncio.wait_for(run_in_threadpool(fn), s.request_timeout_s)
        except asyncio.TimeoutError:
            metrics.reject("timeout")
            log.warning("timeout rid=%s after %.0fs", rid, s.request_timeout_s)
            raise Rejected(504, "classification timed out", "timeout")
        finally:
            metrics.release()

    return app


app = create_app()
