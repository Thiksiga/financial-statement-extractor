"""Tests for MLflow tracking (services/tracking.py and its wiring into the service).

Sections
  1. Fake MLflow client - records every call so the tests can read back what would be logged
  2. Tracker            - parameters, artifacts, request rows, per-request and per-flush metrics,
                          model slots, text redaction, sampling
  3. Safety             - record() never blocks, bounded buffer, MLflow errors do not lose or crash
  4. Service wiring     - requests, rejections, cache hits and batch lines reach the tracker
  5. Real MLflow        - optional; runs when mlflow is installed, against a temporary SQLite store

Run:  python -m pytest tests/test_tracking.py -v
"""
from __future__ import annotations

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from services.classifier_api import Settings, create_app            # noqa: E402
from services.tracking import TABLE_COLUMNS, Tracker, llama_slots_fn  # noqa: E402
from test_classifier_api import (AMBIGUOUS, QUICK, FakeHF, _distinct, make_client,   # noqa: E402,F401
                                 templates_db)


# =========================================================================== 1. fake client
class FakeMlflow:
    """Stands in for MlflowClient."""

    def __init__(self, delay: float = 0.0, fail_first: int = 0):
        self.delay, self.fail_first = delay, fail_first
        self.params: dict = {}
        self.metrics: list = []                  # (key, value, step)
        self.tables: dict[str, dict] = {}        # artifact file -> column dict
        self.texts: dict[str, str] = {}
        self.runs, self.terminated, self.experiments = [], [], []
        self.calls = 0
        self._lock = threading.Lock()

    def _maybe_fail(self):
        with self._lock:
            self.calls += 1
            if self.fail_first > 0:
                self.fail_first -= 1
                raise ConnectionError("mlflow down")
        time.sleep(self.delay)

    def get_experiment_by_name(self, name):
        return None

    def create_experiment(self, name):
        self.experiments.append(name)
        return "exp-1"

    def create_run(self, experiment_id, tags=None):
        self.runs.append((experiment_id, tags))
        return SimpleNamespace(info=SimpleNamespace(run_id="run-1"))

    def log_batch(self, run_id, metrics=(), params=(), tags=()):
        self._maybe_fail()
        assert len(metrics) <= 1000 and len(params) <= 100        # MLflow's own limits
        for p in params:
            self.params[p.key] = p.value
        self.metrics += [(m.key, m.value, m.step) for m in metrics]

    def log_table(self, run_id, data, artifact_file):
        self._maybe_fail()
        self.tables[artifact_file] = data

    def log_text(self, run_id, text, artifact_file):
        self.texts[artifact_file] = text

    def set_terminated(self, run_id, status):
        self.terminated.append(status)

    # helpers for assertions
    def rows(self):
        out = []
        for name in sorted(self.tables):
            d = self.tables[name]
            n = len(d["ts"])
            out += [{c: d[c][i] for c in d} for i in range(n)]
        return out

    def series(self, key):
        return [(v, step) for k, v, step in self.metrics if k == key]


def tracker(client=None, **kw):
    kw.setdefault("flush_s", 3600)               # the tests flush by hand
    kw.setdefault("slot_sample_s", 3600)
    return Tracker(client=client or FakeMlflow(), experiment="exp", **kw)


LINE = {"table": "PL", "label": "Bank charges", "note_title": "Expenses", "company": "Acme", "industry": "Mfg"}
ASSIGN = {"template_id": "PL_6", "template_name": "Other Expenses", "confidence": 0.95, "method": "llm",
          "reason": "operating cost", "needs_review": False, "model_ms": 2000.0,
          "prompt_tokens": 500, "completion_tokens": 40}


# =========================================================================== 2. tracker
def test_start_creates_run_and_logs_params_and_fixed_prompt_artifacts():
    fc = FakeMlflow()
    t = tracker(fc, params={"model": "qwen", "model_slots": 8, "queue_limit": 32, "skipped": None},
                system_prompt="You assign lines", templates=[{"template_id": "PL_1"}])
    t.start()
    assert fc.experiments == ["exp"] and fc.runs[0][1]["component"] == "template-classifier"
    assert fc.params == {"model": "qwen", "model_slots": "8", "queue_limit": "32"}     # None is skipped
    assert fc.texts["system_prompt.txt"] == "You assign lines"
    assert json.loads(fc.texts["templates.json"])[0]["template_id"] == "PL_1"
    t.stop()


def test_a_request_becomes_a_row_with_text_result_and_timing():
    fc = FakeMlflow(); t = tracker(fc).start()
    t.record(request_id="r1", endpoint="/v1/classify", status=200, line=LINE, assignment=ASSIGN,
             latency_ms=2100.0, in_flight=3)
    t.flush()
    (row,) = fc.rows()
    assert list(fc.tables["requests/requests-00001.json"]) == TABLE_COLUMNS
    assert (row["label"], row["note_title"], row["company"], row["table"]) == ("Bank charges", "Expenses", "Acme", "PL")
    assert (row["template_id"], row["template_name"], row["method"], row["confidence"]) == ("PL_6", "Other Expenses", "llm", 0.95)
    assert (row["latency_ms"], row["model_ms"], row["in_flight"]) == (2100.0, 2000.0, 3)
    assert row["prompt_tokens"] == 500 and row["completion_tokens"] == 40 and row["tokens_per_s"] == 20.0
    assert row["status"] == 200 and row["rejected_reason"] is None and row["request_id"] == "r1"
    assert row["ts"].endswith("+00:00")
    t.stop()


def test_per_request_metrics_use_the_request_number_as_step():
    fc = FakeMlflow(); t = tracker(fc).start()
    for i in range(3):
        t.record(request_id=f"r{i}", endpoint="/v1/classify", status=200, line=LINE,
                 assignment=ASSIGN | {"model_ms": 1000.0 * (i + 1)}, latency_ms=1000.0 * (i + 1) + 50)
    t.flush()
    assert fc.series("request_latency_ms") == [(1050.0, 1), (2050.0, 2), (3050.0, 3)]
    assert [v for v, _ in fc.series("model_ms")] == [1000.0, 2000.0, 3000.0]
    assert len(fc.series("tokens_per_s")) == 3 and len(fc.series("confidence")) == 3
    t.stop()


def test_requests_that_skipped_the_model_have_no_model_timing_metrics():
    fc = FakeMlflow(); t = tracker(fc).start()
    t.record(request_id="q", endpoint="/v1/classify", status=200, line=QUICK,
             assignment={"template_id": "PL_8", "confidence": 0.69, "method": "quick_accept", "needs_review": False},
             latency_ms=1.2)
    t.flush()
    assert fc.series("model_ms") == [] and fc.series("tokens_per_s") == []
    assert fc.series("request_latency_ms") == [(1.2, 1)]
    assert fc.rows()[0]["tokens_per_s"] is None
    t.stop()


def test_rejected_request_row_has_status_and_reason_but_no_result():
    fc = FakeMlflow(); t = tracker(fc).start()
    t.record(request_id="x", endpoint="/v1/classify", status=503, rejected_reason="queue_full",
             line=LINE, assignment=None, latency_ms=0.4, in_flight=32)
    t.flush()
    (row,) = fc.rows()
    assert (row["status"], row["rejected_reason"], row["template_id"], row["method"]) == (503, "queue_full", None, None)
    assert row["label"] == "Bank charges" and row["in_flight"] == 32
    t.stop()


def test_service_snapshot_is_flattened_into_metrics_each_flush():
    snap = {"requests_total": 10, "admitted": 8, "rejected": 2, "reject_rate": 0.2, "in_flight": 1,
            "in_flight_peak": 5, "queue_limit": 32, "model_calls": 4, "answered_without_model_share": 0.5,
            "needs_review": 1, "answers": 8, "uptime_s": 12.0,
            "latency_s": {"window": 8, "p50": 0.1, "p95": 2.0, "p99": 3.0, "max": 4.0},
            "answers_by_method": {"llm": 4, "cache": 3, "quick_accept": 1},
            "requests_by_status": {"200": 8, "503": 2}, "rejected_by_reason": {"queue_full": 2},
            "cache": {"entries": 5, "hits": 3, "misses": 5, "evictions": 0, "expired": 0, "hit_rate": 0.375,
                      "max_entries": 10, "ttl_s": 0}}
    fc = FakeMlflow(); t = tracker(fc, snapshot_fn=lambda: snap).start()
    t.flush(); t.flush()
    want = {"requests_total": 10, "admitted": 8, "rejected": 2, "reject_rate": 0.2, "in_flight_peak": 5,
            "latency_p95_s": 2.0, "latency_p50_s": 0.1, "answers_llm": 4, "answers_cache": 3, "http_503": 2,
            "rejected_queue_full": 2, "cache_hits": 3, "cache_hit_rate": 0.375, "model_calls": 4,
            "answered_without_model_share": 0.5, "queue_limit": 32}
    for k, v in want.items():
        assert fc.series(k) == [(v, 1), (v, 2)], k                  # step = flush number
    assert fc.series("latency_window_s") == [] and fc.series("cache_max_entries") == []
    t.stop()


def test_model_slot_usage_is_sampled_and_averaged_per_flush():
    readings = iter([{"slots_total": 8, "slots_busy": 2}, {"slots_total": 8, "slots_busy": 6},
                     {"slots_total": 8, "slots_busy": 4}])
    fc = FakeMlflow(); t = tracker(fc, slots_fn=lambda: next(readings)).start()
    for _ in range(3):
        t._sample_slots()
    t.flush()
    assert fc.series("slots_total") == [(8.0, 1)]
    assert fc.series("slots_busy_mean") == [(4.0, 1)] and fc.series("slots_busy_max") == [(6.0, 1)]
    assert fc.series("slots_utilisation_mean") == [(0.5, 1)]
    t.flush()                                                        # no samples since: nothing logged
    assert len(fc.series("slots_busy_mean")) == 1
    t.stop()


def test_slot_reader_failures_are_ignored():
    def boom():
        raise ConnectionError("no server")
    fc = FakeMlflow(); t = tracker(fc, slots_fn=boom).start()
    t._sample_slots(); t.flush()
    assert fc.series("slots_busy_mean") == [] and t.errors == 0
    t.stop()


def test_llama_slots_reader_counts_busy_slots(monkeypatch):
    import httpx

    class R:
        status_code = 200
        def json(self): return [{"id": 0, "is_processing": True}, {"id": 1, "is_processing": False},
                                {"id": 2, "is_processing": True}]
    seen = []
    monkeypatch.setattr(httpx, "get", lambda url, **kw: seen.append(url) or R())
    assert llama_slots_fn("http://h:8080/v1")() == {"slots_total": 3, "slots_busy": 2}
    assert seen == ["http://h:8080/slots"]                           # /slots is at the server root


def test_llama_slots_reader_returns_none_when_unavailable(monkeypatch):
    import httpx
    monkeypatch.setattr(httpx, "get", lambda url, **kw: SimpleNamespace(status_code=501))
    assert llama_slots_fn("http://h:8080/v1")() is None
    monkeypatch.setattr(httpx, "get", lambda url, **kw: (_ for _ in ()).throw(ConnectionError()))
    assert llama_slots_fn("http://h:8080/v1")() is None


def test_text_can_be_replaced_by_hashes():
    fc = FakeMlflow(); t = tracker(fc, log_text=False).start()
    t.record(request_id="r", endpoint="/v1/classify", status=200, line=LINE, assignment=ASSIGN, latency_ms=5.0)
    t.flush()
    row = fc.rows()[0]
    for col in ("label", "note_title", "company", "industry", "reason"):
        assert row[col].startswith("sha:") and "Bank" not in row[col] and "Acme" not in row[col]
    assert row["template_id"] == "PL_6" and row["table"] == "PL"       # results stay readable
    t.stop()


def test_sampling_skips_accepted_requests_but_never_rejections():
    fc = FakeMlflow(); t = tracker(fc, sample_rate=0.0).start()
    for i in range(20):
        t.record(request_id=f"ok{i}", endpoint="/v1/classify", status=200, line=LINE, assignment=ASSIGN, latency_ms=1.0)
    for i in range(3):
        t.record(request_id=f"no{i}", endpoint="/v1/classify", status=503, rejected_reason="queue_full", line=LINE, latency_ms=0.1)
    t.flush()
    assert [r["status"] for r in fc.rows()] == [503, 503, 503] and t.sampled_out == 20
    assert fc.series("tracker_sampled_out")[0][0] == 20
    t.stop()


def test_sample_rate_must_be_between_zero_and_one():
    with pytest.raises(ValueError):
        Tracker(sample_rate=1.5, client=FakeMlflow())


def test_each_flush_writes_a_new_table_part_so_artifacts_do_not_grow():
    fc = FakeMlflow(); t = tracker(fc).start()
    for batch in range(3):
        t.record(request_id=f"b{batch}", endpoint="/v1/classify", status=200, line=LINE, assignment=ASSIGN, latency_ms=1.0)
        t.flush()
    assert sorted(fc.tables) == [f"requests/requests-0000{i}.json" for i in (1, 2, 3)]
    assert all(len(d["ts"]) == 1 for d in fc.tables.values())
    t.stop()


def test_a_flush_with_no_requests_still_logs_the_snapshot_but_no_table():
    fc = FakeMlflow(); t = tracker(fc, snapshot_fn=lambda: {"requests_total": 0}).start()
    t.flush()
    assert fc.tables == {} and fc.series("requests_total") == [(0.0, 1)]
    t.stop()


def test_large_flushes_are_split_to_respect_mlflows_batch_limit():
    fc = FakeMlflow(); t = tracker(fc, max_buffer=5000).start()      # log_batch asserts <= 1000 metrics per call
    for i in range(400):
        t.record(request_id=f"r{i}", endpoint="/v1/classify", status=200, line=LINE, assignment=ASSIGN, latency_ms=1.0)
    t.flush()
    assert len(fc.series("request_latency_ms")) == 400 and len(fc.series("model_ms")) == 400
    t.stop()


def test_stop_flushes_what_is_buffered_and_closes_the_run():
    fc = FakeMlflow(); t = tracker(fc).start()
    t.record(request_id="last", endpoint="/v1/classify", status=200, line=LINE, assignment=ASSIGN, latency_ms=1.0)
    t.stop()
    assert [r["request_id"] for r in fc.rows()] == ["last"] and fc.terminated == ["FINISHED"]
    t.stop()                                                          # second call is harmless
    assert fc.terminated == ["FINISHED"]


def test_background_thread_flushes_on_its_own_schedule():
    fc = FakeMlflow(); t = Tracker(client=fc, flush_s=0.2, slot_sample_s=0.05, experiment="e").start()
    t.record(request_id="auto", endpoint="/v1/classify", status=200, line=LINE, assignment=ASSIGN, latency_ms=1.0)
    deadline = time.time() + 3
    while not fc.rows() and time.time() < deadline:
        time.sleep(0.05)
    assert [r["request_id"] for r in fc.rows()] == ["auto"]
    t.stop()


def test_status_reports_counters():
    fc = FakeMlflow(); t = tracker(fc).start()
    t.record(request_id="a", endpoint="/v1/classify", status=200, line=LINE, assignment=ASSIGN, latency_ms=1.0)
    st = t.status()
    assert st["run_id"] == "run-1" and st["recorded"] == 1 and st["buffered"] == 1 and st["dropped"] == 0
    t.stop()


# =========================================================================== 3. safety
def test_record_never_blocks_even_when_mlflow_is_slow():
    fc = FakeMlflow(delay=0.5); t = tracker(fc).start()
    started = time.perf_counter()
    for i in range(2000):
        t.record(request_id=f"r{i}", endpoint="/v1/classify", status=200, line=LINE, assignment=ASSIGN, latency_ms=1.0)
    assert time.perf_counter() - started < 0.5                        # 2000 calls, MLflow call takes 0.5 s each
    t.stop()


def test_full_buffer_drops_events_and_counts_them():
    t = tracker(FakeMlflow(), max_buffer=5).start()
    for i in range(12):
        t.record(request_id=f"r{i}", endpoint="/v1/classify", status=200, line=LINE, assignment=ASSIGN, latency_ms=1.0)
    assert t.dropped == 7 and t.status()["buffered"] == 5
    t.stop()


def test_mlflow_errors_do_not_raise_and_rows_are_retried_next_flush():
    fc = FakeMlflow(fail_first=0); t = tracker(fc).start()
    fc.fail_first = 1                                                 # next upload fails once
    t.record(request_id="keep", endpoint="/v1/classify", status=200, line=LINE, assignment=ASSIGN, latency_ms=1.0)
    t.flush()
    assert t.errors == 1 and fc.rows() == []
    t.flush()                                                         # MLflow is back
    assert [r["request_id"] for r in fc.rows()] == ["keep"]           # nothing was lost


def test_retry_buffer_is_bounded_when_mlflow_stays_down():
    fc = FakeMlflow(); t = tracker(fc, max_buffer=10).start()
    fc.fail_first = 10 ** 6
    for round_ in range(5):
        for i in range(10):
            t.record(request_id=f"{round_}-{i}", endpoint="/v1/classify", status=200, line=LINE, assignment=ASSIGN, latency_ms=1.0)
        t.flush()
    assert t.status()["buffered"] <= 10 and t.errors == 5


def test_a_broken_snapshot_function_does_not_stop_logging():
    def boom():
        raise RuntimeError("bad stats")
    fc = FakeMlflow(); t = tracker(fc, snapshot_fn=boom).start()
    t.record(request_id="r", endpoint="/v1/classify", status=200, line=LINE, assignment=ASSIGN, latency_ms=1.0)
    t.flush()
    assert len(fc.rows()) == 1 and t.errors == 1
    t.stop()


def test_record_is_safe_from_many_threads():
    fc = FakeMlflow(); t = tracker(fc, max_buffer=50_000).start()

    def work(i):
        for j in range(250):
            t.record(request_id=f"{i}-{j}", endpoint="/v1/classify", status=200, line=LINE, assignment=ASSIGN, latency_ms=1.0)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(work, range(8)))
    t.flush()
    assert len(fc.rows()) == 2000 and t.dropped == 0
    t.stop()


# =========================================================================== 4. service wiring
def traced_client(templates_db, fc, llm=None, **settings):
    tr = Tracker(client=fc, experiment="exp", flush_s=3600, slot_sample_s=3600)
    llm = llm or FakeHF()
    s = Settings(templates_db=templates_db, backend="hf", warmup=False, **settings)
    return TestClient(create_app(s, llm=llm, tracker=tr)), tr


def test_service_logs_each_classification_with_text_result_and_timing(templates_db):
    fc = FakeMlflow()
    c, tr = traced_client(templates_db, fc)
    with c:
        r = c.post("/v1/classify", json=AMBIGUOUS, headers={"X-Request-ID": "abc"}).json()
        c.post("/v1/classify", json=QUICK)
        tr.flush()
        rows = {row["request_id"]: row for row in fc.rows()}
        row = rows["abc"]
        assert row["label"] == "Finance costs" and row["company"] == "Acme" and row["endpoint"] == "/v1/classify"
        assert row["template_id"] == "PL_7" and row["method"] == "llm" and row["status"] == 200
        assert row["latency_ms"] == r["latency_ms"] and row["api_pid"] > 0
        quick = [x for x in fc.rows() if x["method"] == "quick_accept"][0]
        assert quick["template_id"] == "PL_8" and quick["model_ms"] is None
    assert fc.terminated == ["FINISHED"]                              # closed with the service


def test_service_logs_cache_hits_and_snapshot_metrics(templates_db):
    fc = FakeMlflow()
    c, tr = traced_client(templates_db, fc)
    with c:
        for _ in range(3):
            c.post("/v1/classify", json=AMBIGUOUS)
        tr.flush()
        assert [r["method"] for r in fc.rows()] == ["llm", "cache", "cache"]
        assert fc.series("requests_total")[-1][0] >= 3 and fc.series("cache_hits")[-1][0] == 2
        assert fc.series("answers_cache")[-1][0] == 2 and fc.series("model_calls")[-1][0] == 1


def test_service_logs_rejections_with_their_reason(templates_db):
    fc = FakeMlflow()
    llm = FakeHF(delay=0.6)
    c, tr = traced_client(templates_db, fc, llm, max_queue=2)
    with c:
        with ThreadPoolExecutor(6) as ex:
            codes = list(ex.map(lambda i: c.post("/v1/classify", json=_distinct(i)).status_code, range(6)))
        tr.flush()
        rej = [r for r in fc.rows() if r["status"] == 503]
        assert len(rej) == codes.count(503) >= 1
        assert {r["rejected_reason"] for r in rej} == {"queue_full"} and all(r["template_id"] is None for r in rej)
        assert fc.series("rejected_queue_full")[-1][0] == len(rej)


def test_service_logs_timeouts_and_oversized_batches(templates_db):
    fc = FakeMlflow()
    c, tr = traced_client(templates_db, fc, FakeHF(delay=1.0), request_timeout_s=0.2, max_batch=1)
    with c:
        assert c.post("/v1/classify", json=AMBIGUOUS).status_code == 504
        assert c.post("/v1/classify/batch", json={"lines": [AMBIGUOUS, QUICK]}).status_code == 413
        tr.flush()
        reasons = sorted((r["status"], r["rejected_reason"]) for r in fc.rows() if r["status"] != 200)
        assert (504, "timeout") in reasons


def test_service_logs_one_row_per_batch_line(templates_db):
    fc = FakeMlflow()
    c, tr = traced_client(templates_db, fc)
    with c:
        c.post("/v1/classify/batch", json={"lines": [AMBIGUOUS, QUICK]})
        tr.flush()
        rows = fc.rows()
        assert [(r["endpoint"], r["batch_index"]) for r in rows] == [("/v1/classify/batch", 0), ("/v1/classify/batch", 1)]
        assert len({r["request_id"] for r in rows}) == 1


def test_service_works_with_tracking_off(templates_db):
    with make_client(templates_db)[0] as c:
        assert c.post("/v1/classify", json=AMBIGUOUS).status_code == 200
        assert c.get("/v1/info").json()["tracking"] is None


def test_info_shows_tracking_status(templates_db):
    c, tr = traced_client(templates_db, FakeMlflow())
    with c:
        c.post("/v1/classify", json=AMBIGUOUS)
        t = c.get("/v1/info").json()["tracking"]
        assert t["run_id"] == "run-1" and t["recorded"] == 1 and t["dropped"] == 0


def test_a_tracker_that_cannot_start_does_not_stop_the_service(templates_db):
    class Broken(FakeMlflow):
        def create_run(self, *a, **k):
            raise ConnectionError("mlflow unreachable")
    c, tr = traced_client(templates_db, Broken())
    with c:
        assert c.get("/readyz").status_code == 200
        assert c.post("/v1/classify", json=AMBIGUOUS).status_code == 200
        assert c.get("/v1/info").json()["tracking"] is None


def test_tracking_does_not_slow_requests_down_when_mlflow_is_slow(templates_db):
    c, tr = traced_client(templates_db, FakeMlflow(delay=1.0))
    with c:
        t0 = time.perf_counter()
        for i in range(20):
            c.post("/v1/classify", json=QUICK | {"label": f"Income tax expense {i}"})
        assert time.perf_counter() - t0 < 3.0                          # MLflow calls take 1 s each, requests do not wait


# =========================================================================== 5. real MLflow
try:
    import mlflow as _mlflow                                           # noqa: F401
    HAVE_MLFLOW = True
except Exception:                                                      # noqa: BLE001
    HAVE_MLFLOW = False


@pytest.mark.skipif(not HAVE_MLFLOW, reason="mlflow is not installed")
def test_real_mlflow_run_contains_params_metrics_and_request_tables(tmp_path):
    import mlflow
    from mlflow.tracking import MlflowClient
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    t = Tracker(uri, experiment="unit-test", flush_s=3600, slot_sample_s=3600,
                params={"model": "qwen", "model_slots": 8}, system_prompt="sys", templates=[{"template_id": "PL_1"}],
                snapshot_fn=lambda: {"requests_total": 3, "admitted": 3, "latency_s": {"p95": 1.5}}).start()
    run_id = t.run_id
    for i in range(3):
        t.record(request_id=f"r{i}", endpoint="/v1/classify", status=200, line=LINE,
                 assignment=ASSIGN | {"model_ms": 1000.0 + i}, latency_ms=1100.0 + i)
    t.record(request_id="rej", endpoint="/v1/classify", status=503, rejected_reason="queue_full", line=LINE, latency_ms=0.2)
    t.stop()

    client = MlflowClient(tracking_uri=uri)
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED" and run.data.params["model_slots"] == "8"
    assert run.data.metrics["requests_total"] == 3 and run.data.metrics["latency_p95_s"] == 1.5
    hist = client.get_metric_history(run_id, "request_latency_ms")
    assert sorted(m.value for m in hist) == [0.2, 1100.0, 1101.0, 1102.0]
    arts = {a.path for a in client.list_artifacts(run_id)}
    assert {"system_prompt.txt", "templates.json", "requests"} <= arts
    parts = client.list_artifacts(run_id, "requests")
    assert [a.path for a in parts] == ["requests/requests-00001.json"]
    local = client.download_artifacts(run_id, "requests/requests-00001.json")
    table = json.loads(Path(local).read_text())
    assert len(table["data"]) == 4 and table["columns"] == TABLE_COLUMNS
    labels = [dict(zip(table["columns"], row))["label"] for row in table["data"]]
    assert labels.count("Bank charges") == 4
