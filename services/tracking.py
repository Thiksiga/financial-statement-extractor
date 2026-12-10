"""MLflow tracking for the classification AI component.

What is logged (one MLflow run per API process, experiment `template-classifier` by default)

  Parameters   model, backend, model-server URL, model slots, queue limit, cache size and TTL, catalogue
               versions, configured API workers, process id, sampling and text-logging settings
  Artifacts    system_prompt.txt and templates.json (the fixed part of every prompt), written once;
               requests/requests-<n>.json - one table per flush with a row per request:
                 time, request id, endpoint, HTTP status, rejection reason, table, company, industry,
                 the requested text (label, note title, section, parent line, sign), the result
                 (template id and name, confidence, method, needs_review, reason), latency, time inside
                 the model call, prompt / completion tokens, tokens per second, requests in flight
  Metrics      per request (x axis = request number): request_latency_ms, model_ms, tokens_per_s,
               prompt_tokens, completion_tokens, confidence
               per flush (x axis = flush number): totals, admitted / rejected / reject rate, in flight and
               peak, queue limit, latency p50 / p95 / p99 / max, answers by method, model calls, share
               answered without the model, cache entries / hits / misses / hit rate, HTTP status counts,
               model slots busy (mean / max / utilisation) and the tracker's own dropped / error counters

Design rules
  * Never slow a request down: `record()` only puts a dict on a bounded queue; a background thread does
    all MLflow calls. If the queue is full the event is dropped and counted (`tracker_dropped`).
  * Never break the service: MLflow errors are caught, counted (`tracker_errors`) and the rows are kept
    and retried on the next flush (bounded by `max_buffer`).
  * MLflow is imported only when tracking is switched on, so the service runs without it.
  * Rejected requests are always recorded; accepted ones are sampled with `sample_rate`.
  * `log_text=False` replaces the requested text and the model's reason with short hashes.

Enable it for the service
    CLASSIFIER_MLFLOW_TRACKING_URI=sqlite:///mlflow.db        (or http://host:5000)
    mlflow ui --backend-store-uri sqlite:///mlflow.db         (see scripts/run_mlflow_ui.ps1)
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import queue
import random
import threading
import time
from datetime import datetime, timezone
from typing import Callable, Optional

log = logging.getLogger("classifier_tracking")

TABLE_COLUMNS = [
    "ts", "request_id", "endpoint", "batch_index", "status", "rejected_reason",
    "table", "company", "industry", "label", "note_title", "section", "parent_label",
    "parent_template_id", "sign",
    "template_id", "template_name", "confidence", "method", "needs_review", "reason",
    "latency_ms", "model_ms", "prompt_tokens", "completion_tokens", "tokens_per_s",
    "in_flight", "api_pid",
]
TEXT_COLUMNS = ("label", "note_title", "section", "parent_label", "company", "industry", "reason")
MAX_BATCH = 900            # MLflow accepts at most 1000 metrics per log_batch call


def _entities():
    """MLflow's Metric / Param classes, or look-alikes when MLflow is not installed (fake clients in tests)."""
    try:
        from mlflow.entities import Metric, Param
        return Metric, Param
    except ImportError:
        from collections import namedtuple
        return (namedtuple("Metric", "key value timestamp step"), namedtuple("Param", "key value"))


def _hash(value) -> Optional[str]:
    return None if value in (None, "") else "sha:" + hashlib.sha1(str(value).encode()).hexdigest()[:10]


# --------------------------------------------------------------------------- model slots
def llama_slots_fn(base_url: str, timeout: float = 2.0) -> Callable[[], Optional[dict]]:
    """Reads llama-server's /slots: how many model slots exist and how many are decoding right now."""
    root = base_url.rstrip("/").removesuffix("/v1")

    def read() -> Optional[dict]:
        import httpx
        try:
            r = httpx.get(f"{root}/slots", timeout=timeout)
            if r.status_code != 200:
                return None
            slots = r.json()
            return {"slots_total": len(slots), "slots_busy": sum(bool(x.get("is_processing")) for x in slots)}
        except Exception:                                    # server down or /slots disabled
            return None
    return read


# --------------------------------------------------------------------------- the tracker
class Tracker:
    def __init__(self, tracking_uri: str | None = None, experiment: str = "template-classifier",
                 run_name: str | None = None, flush_s: float = 10.0, slot_sample_s: float = 1.0,
                 log_text: bool = True, sample_rate: float = 1.0, max_buffer: int = 10_000,
                 params: dict | None = None, tags: dict | None = None,
                 snapshot_fn: Callable[[], dict] | None = None,
                 slots_fn: Callable[[], Optional[dict]] | None = None,
                 system_prompt: str | None = None, templates: list | None = None,
                 client=None) -> None:
        if not 0 <= sample_rate <= 1:
            raise ValueError("sample_rate must be between 0 and 1")
        self.tracking_uri, self.experiment = tracking_uri, experiment
        self.run_name = run_name or f"api-{os.getpid()}-{datetime.now():%Y%m%d-%H%M%S}"
        self.flush_s, self.slot_sample_s = flush_s, slot_sample_s
        self.log_text, self.sample_rate = log_text, sample_rate
        self.params, self.tags = dict(params or {}), dict(tags or {})
        self.snapshot_fn, self.slots_fn = snapshot_fn, slots_fn
        self.system_prompt, self.templates = system_prompt, templates
        self._client = client
        self._q: queue.Queue = queue.Queue(maxsize=max_buffer)
        self._retry: list[dict] = []                         # rows whose upload failed
        self._max_buffer = max_buffer
        self.run_id: Optional[str] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._flush_lock = threading.Lock()
        self._seq = 0                                        # request number (metric step)
        self._flushes = 0
        self._parts = 0
        self._slot_samples: list[dict] = []
        self.dropped = self.errors = self.recorded = self.sampled_out = 0

    # -- lifecycle ---------------------------------------------------------------------
    def start(self) -> "Tracker":
        if self._client is None:
            import mlflow
            from mlflow.tracking import MlflowClient
            if self.tracking_uri:
                mlflow.set_tracking_uri(self.tracking_uri)
            self._client = MlflowClient(tracking_uri=self.tracking_uri)
        exp = self._client.get_experiment_by_name(self.experiment)
        exp_id = exp.experiment_id if exp else self._client.create_experiment(self.experiment)
        tags = {"mlflow.runName": self.run_name, "component": "template-classifier", **self.tags}
        run = self._client.create_run(exp_id, tags=tags)
        self.run_id = run.info.run_id
        self._log_params(self.params)
        if self.system_prompt:
            self._client.log_text(self.run_id, self.system_prompt, "system_prompt.txt")
        if self.templates:
            self._client.log_text(self.run_id, json.dumps(self.templates, indent=2), "templates.json")
        self._thread = threading.Thread(target=self._loop, name="mlflow-tracker", daemon=True)
        self._thread.start()
        log.info("MLflow tracking on: experiment=%s run=%s", self.experiment, self.run_id)
        return self

    def stop(self) -> None:
        """Flush what is buffered and close the run. Safe to call twice."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(5.0, self.flush_s * 2))
            self._thread = None
        if self.run_id:
            self.flush()
            try:
                self._client.set_terminated(self.run_id, "FINISHED")
            except Exception as exc:                          # noqa: BLE001
                self._error("closing the run", exc)
            self.run_id = None

    def status(self) -> dict:
        return {"tracking_uri": self.tracking_uri, "experiment": self.experiment, "run_id": self.run_id,
                "recorded": self.recorded, "sampled_out": self.sampled_out, "dropped": self.dropped,
                "errors": self.errors, "buffered": self._q.qsize() + len(self._retry)}

    # -- the only call on the request path ---------------------------------------------
    def record(self, **event) -> None:
        """Queue one request event; never blocks and never raises."""
        try:
            rejected = event.get("status", 200) != 200
            if not rejected and self.sample_rate < 1.0 and random.random() >= self.sample_rate:
                self.sampled_out += 1
                return
            event["ts"] = time.time()
            self._q.put_nowait(event)
            self.recorded += 1
        except queue.Full:
            self.dropped += 1
        except Exception:                                     # noqa: BLE001  (tracking must not hurt requests)
            self.dropped += 1

    # -- background thread --------------------------------------------------------------
    def _loop(self) -> None:
        last = time.monotonic()
        while not self._stop.wait(self.slot_sample_s):
            self._sample_slots()
            if time.monotonic() - last >= self.flush_s:
                self.flush()
                last = time.monotonic()

    def _sample_slots(self) -> None:
        if self.slots_fn is None:
            return
        try:
            s = self.slots_fn()
            if s:
                self._slot_samples.append(s)
        except Exception:                                     # noqa: BLE001
            pass

    def flush(self) -> None:
        """Upload buffered requests and a metrics snapshot. Called by the thread, at stop and in tests."""
        from_queue = []
        while True:
            try:
                from_queue.append(self._q.get_nowait())
            except queue.Empty:
                break
        with self._flush_lock:
            if not self.run_id:
                return
            events = self._retry + from_queue
            self._retry = []
            try:
                self._upload(events)
            except Exception as exc:                          # noqa: BLE001
                self._error("uploading", exc)
                self._retry = events[-self._max_buffer:]      # keep for the next attempt, bounded

    # -- upload --------------------------------------------------------------------------
    def _upload(self, events: list[dict]) -> None:
        Metric, _ = _entities()
        now_ms = int(time.time() * 1000)
        metrics: list = []

        rows = [self._row(e) for e in events]
        for row, e in zip(rows, events):
            self._seq += 1
            ts = int(e["ts"] * 1000)
            for key in ("latency_ms", "model_ms", "tokens_per_s", "prompt_tokens", "completion_tokens", "confidence"):
                v = row.get(key)
                if v is not None:
                    metrics.append(Metric("request_" + key if key == "latency_ms" else key, float(v), ts, self._seq))
        if rows:
            data = {c: [r.get(c) for r in rows] for c in TABLE_COLUMNS}
            self._parts += 1
            self._client.log_table(self.run_id, data, f"requests/requests-{self._parts:05d}.json")

        self._flushes += 1
        snap = self._snapshot_metrics()
        metrics += [Metric(k, float(v), now_ms, self._flushes) for k, v in snap.items() if v is not None]
        for i in range(0, len(metrics), MAX_BATCH):
            self._client.log_batch(self.run_id, metrics=metrics[i:i + MAX_BATCH])

    def _row(self, e: dict) -> dict:
        line, a = e.get("line") or {}, e.get("assignment") or {}
        latency, model_ms, completion = e.get("latency_ms"), a.get("model_ms"), a.get("completion_tokens")
        row = {
            "ts": datetime.fromtimestamp(e["ts"], timezone.utc).isoformat(timespec="milliseconds"),
            "request_id": e.get("request_id"), "endpoint": e.get("endpoint"),
            "batch_index": e.get("batch_index"), "status": e.get("status", 200),
            "rejected_reason": e.get("rejected_reason"),
            "table": line.get("table"), "company": line.get("company"), "industry": line.get("industry"),
            "label": line.get("label"), "note_title": line.get("note_title"), "section": line.get("section"),
            "parent_label": line.get("parent_label"), "parent_template_id": line.get("parent_template_id"),
            "sign": line.get("sign"),
            "template_id": a.get("template_id"), "template_name": a.get("template_name"),
            "confidence": a.get("confidence"), "method": a.get("method"),
            "needs_review": a.get("needs_review"), "reason": a.get("reason"),
            "latency_ms": latency, "model_ms": model_ms,
            "prompt_tokens": a.get("prompt_tokens"), "completion_tokens": completion,
            "tokens_per_s": round(completion / (model_ms / 1000), 2) if completion and model_ms else None,
            "in_flight": e.get("in_flight"), "api_pid": os.getpid(),
        }
        if not self.log_text:
            for c in TEXT_COLUMNS:
                row[c] = _hash(row[c])
        return row

    def _snapshot_metrics(self) -> dict:
        out: dict = {"tracker_dropped": self.dropped, "tracker_errors": self.errors,
                     "tracker_sampled_out": self.sampled_out, "tracker_buffered": self._q.qsize() + len(self._retry)}
        if self.snapshot_fn:
            try:
                out.update(_flatten(self.snapshot_fn()))
            except Exception as exc:                          # noqa: BLE001
                self._error("reading service metrics", exc)
        samples, self._slot_samples = self._slot_samples, []
        if samples:
            busy = [s["slots_busy"] for s in samples]
            total = max(s["slots_total"] for s in samples)
            out.update({"slots_total": total, "slots_busy_mean": round(sum(busy) / len(busy), 3),
                        "slots_busy_max": max(busy),
                        "slots_utilisation_mean": round(sum(busy) / len(busy) / total, 4) if total else None})
        return out

    def _log_params(self, params: dict) -> None:
        _, Param = _entities()
        items = [Param(str(k), str(v)[:500]) for k, v in params.items() if v is not None]
        for i in range(0, len(items), 100):                   # MLflow: at most 100 params per call
            self._client.log_batch(self.run_id, params=items[i:i + 100])

    def _error(self, what: str, exc: Exception) -> None:
        self.errors += 1
        if self.errors <= 3 or self.errors % 50 == 0:         # do not flood the log if MLflow is down
            log.warning("MLflow tracking error while %s: %s: %s", what, type(exc).__name__, str(exc)[:200])


def _flatten(snap: dict) -> dict:
    """Turn the service's /v1/stats snapshot into flat numeric MLflow metrics."""
    out: dict = {}
    for k in ("requests_total", "admitted", "rejected", "reject_rate", "in_flight", "in_flight_peak",
              "queue_limit", "answers", "needs_review", "model_calls", "answered_without_model_share", "uptime_s"):
        out[k] = snap.get(k)
    for k, v in (snap.get("latency_s") or {}).items():
        if k != "window":
            out["latency_" + k + "_s"] = v
    for k, v in (snap.get("answers_by_method") or {}).items():
        out["answers_" + k] = v
    for k, v in (snap.get("requests_by_status") or {}).items():
        out["http_" + str(k)] = v
    for k, v in (snap.get("rejected_by_reason") or {}).items():
        out["rejected_" + k] = v
    for k, v in (snap.get("cache") or {}).items():
        if k in ("entries", "hits", "misses", "evictions", "expired", "hit_rate"):
            out["cache_" + k] = v
    return out
