"""Tests for the classifier HTTP service (services/classifier_api.py).

Sections
  1. Fixtures      - FakeHF: the real HFTransformersClient with only the heavy parts replaced, so
                     the real lock, load() and load_count are what get tested
  2. Load once     - the model is loaded at startup, exactly once, never per request
  3. Probes        - liveness / readiness before and after the model is loaded
  4. Endpoints     - classify, batch, approve, info; input validation; request IDs
  5. Concurrency   - model calls are serialised; quick-accept lines are not blocked; back-pressure
                     (503) and timeout (504)
  6. Server backend - llama.cpp-style model server (faked): readiness follows the server, requests
                     run in parallel, no model in the API process
  7. Real model    - optional; CLASSIFIER_HF=1 starts the service on the real Qwen model

Run:  python -m pytest tests/test_classifier_api.py -v
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from services.classifier_api import Settings, create_app            # noqa: E402
from test_classifier import catalogue                                # noqa: E402
from utilities.classifier import HFTransformersClient                # noqa: E402

AMBIGUOUS = {"table": "PL", "label": "Finance costs", "company": "Acme", "industry": "Mfg"}
QUICK = {"table": "PL", "label": "Income tax expense", "company": "Acme"}


# =========================================================================== 1. fixtures
class FakeHF(HFTransformersClient):
    """Real client logic (lock, load(), load_count); no weights, no torch."""

    def __init__(self, reply=None, delay: float = 0.0, load_delay: float = 0.0, **kw):
        super().__init__("fake-qwen", "none", **kw)
        self.reply = reply or {"template_id": "PL_7", "confidence": 0.95, "reason": "interest"}
        self.delay, self.load_delay = delay, load_delay
        self.generations = 0
        self._active = self.max_active = 0
        self._count_lock = threading.Lock()

    def _load_weights(self):
        time.sleep(self.load_delay)
        self._lm = object()

    def _enforcer_data(self):
        self._enf_data = self._enf_data or object()
        return self._enf_data

    def _generate(self, system, user, schema):      # called while the real lock is held
        with self._count_lock:
            self._active += 1
            self.max_active = max(self.max_active, self._active)
            self.generations += 1
        time.sleep(self.delay)
        with self._count_lock:
            self._active -= 1
        return json.dumps(self.reply)


@pytest.fixture(scope="module")
def templates_db(tmp_path_factory):
    db = tmp_path_factory.mktemp("db") / "templates.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE template (template_id TEXT PRIMARY KEY, statement_type TEXT, "
                "name TEXT, description TEXT)")
    for t in ("PL", "BS"):
        con.executemany("INSERT INTO template VALUES (?,?,?,?)",
                        [(x.template_id, x.statement_type, x.name, x.description) for x in catalogue(t)])
    con.commit(); con.close()
    return db


def make_client(templates_db, llm=None, **settings):
    llm = llm or FakeHF()
    s = Settings(templates_db=templates_db, backend="hf", warmup=True, **settings)
    return TestClient(create_app(s, llm=llm)), llm


# =========================================================================== 2. load once
def test_model_is_loaded_once_at_startup_not_per_request(templates_db):
    llm = FakeHF()
    with make_client(templates_db, llm)[0] as c:
        assert llm.load_count == 1 and llm.is_loaded      # loaded before any request
        for _ in range(5):
            assert c.post("/v1/classify", json=AMBIGUOUS | {"label": f"Line {_}"}).status_code == 200
        assert llm.load_count == 1                         # still once after 5 requests
        assert c.get("/v1/info").json()["model_load_count"] == 1


def test_both_tables_share_one_model_instance(templates_db):
    llm = FakeHF()
    with make_client(templates_db, llm)[0] as c:
        c.post("/v1/classify", json=AMBIGUOUS)
        c.post("/v1/classify", json={"table": "BS", "label": "Prepayments"})
        assert llm.load_count == 1
        assert c.app.state.classifiers["PL"].llm is c.app.state.classifiers["BS"].llm


def test_load_is_idempotent_and_thread_safe():
    llm = FakeHF(load_delay=0.2)
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda _: llm.load(), range(6)))
    assert llm.load_count == 1


def test_warmup_runs_before_ready(templates_db):
    llm = FakeHF()
    with make_client(templates_db, llm)[0] as c:
        assert llm.generations == 1                       # the warm-up generation only
        assert c.get("/readyz").status_code == 200


# =========================================================================== 3. probes
def test_not_ready_before_startup_but_alive(templates_db):
    c, llm = make_client(templates_db)                    # lifespan not entered: model not loaded
    assert c.get("/healthz").status_code == 200
    r = c.get("/readyz")
    assert r.status_code == 503 and r.json() == {"status": "loading"}
    r = c.post("/v1/classify", json=AMBIGUOUS)
    assert r.status_code == 503 and r.headers["retry-after"] == "5"
    assert llm.load_count == 0


def test_ready_after_startup(templates_db):
    with make_client(templates_db)[0] as c:
        assert c.get("/readyz").json() == {"status": "ready"}
        assert c.get("/healthz").json() == {"status": "ok"}


def test_slow_load_finishes_before_service_reports_ready(templates_db):
    llm = FakeHF(load_delay=1.0)
    c, _ = make_client(templates_db, llm)
    seen = []
    with c:                                               # startup blocks ~1 s in lifespan, then ready
        seen.append(c.get("/readyz").status_code)
    assert seen == [200] and llm.load_count == 1


# =========================================================================== 4. endpoints
def test_classify_returns_assignment_latency_and_request_id(templates_db):
    with make_client(templates_db)[0] as c:
        r = c.post("/v1/classify", json=AMBIGUOUS, headers={"X-Request-ID": "abc123"})
        body = r.json()
        assert r.status_code == 200 and r.headers["x-request-id"] == "abc123"
        assert body["request_id"] == "abc123" and body["latency_ms"] >= 0
        assert body["assignment"]["template_id"] == "PL_7"
        assert body["assignment"]["method"] == "llm"


def test_request_id_is_generated_when_absent(templates_db):
    with make_client(templates_db)[0] as c:
        assert len(c.get("/healthz").headers["x-request-id"]) == 12


def test_quick_accept_line_makes_no_model_call(templates_db):
    llm = FakeHF()
    with make_client(templates_db, llm)[0] as c:
        before = llm.generations
        a = c.post("/v1/classify", json=QUICK).json()["assignment"]
        assert (a["template_id"], a["method"]) == ("PL_8", "quick_accept")
        assert llm.generations == before


def test_bs_table_routes_to_bs_catalogue(templates_db):
    llm = FakeHF(reply={"template_id": "BS_2", "confidence": 0.9, "reason": "customers owe us"})
    with make_client(templates_db, llm)[0] as c:
        a = c.post("/v1/classify", json={"table": "BS", "label": "Debtors"}).json()["assignment"]
        assert a["template_id"] == "BS_2"


def test_repeat_request_is_served_from_cache(templates_db):
    llm = FakeHF()
    with make_client(templates_db, llm)[0] as c:
        c.post("/v1/classify", json=AMBIGUOUS)
        n = llm.generations
        second = c.post("/v1/classify", json=AMBIGUOUS).json()["assignment"]
        assert second["method"] == "cache" and llm.generations == n


def test_batch(templates_db):
    with make_client(templates_db)[0] as c:
        body = c.post("/v1/classify/batch", json={"lines": [AMBIGUOUS, QUICK]}).json()
        r = body["result"]
        assert [a["template_id"] for a in r["assignments"]] == ["PL_7", "PL_8"]
        assert r["status"] == "ok" and r["llm_calls"] == 1


def test_batch_with_low_confidence_marks_needs_review(templates_db):
    llm = FakeHF(reply={"template_id": "PL_7", "confidence": 0.5, "reason": "unsure"})
    with make_client(templates_db, llm)[0] as c:
        r = c.post("/v1/classify/batch", json={"lines": [AMBIGUOUS]}).json()["result"]
        assert r["status"] == "needs_review" and r["assignments"][0]["template_id"] == "PL_6"


@pytest.mark.parametrize("payload", [{"label": "x", "table": "XX"}, {"table": "PL"},
                                     {"label": 5, "table": "PL"}])
def test_invalid_classify_input_is_422(templates_db, payload):
    with make_client(templates_db)[0] as c:
        assert c.post("/v1/classify", json=payload).status_code == 422


def test_invalid_batches(templates_db):
    with make_client(templates_db, max_batch=2)[0] as c:
        assert c.post("/v1/classify/batch", json={"lines": []}).status_code == 422
        mixed = [AMBIGUOUS, {"table": "BS", "label": "Debtors"}]
        assert c.post("/v1/classify/batch", json={"lines": mixed}).status_code == 422
        assert c.post("/v1/classify/batch", json={"lines": [AMBIGUOUS] * 3}).status_code == 413


def test_approve_then_fast_path(templates_db):
    llm = FakeHF()
    with make_client(templates_db, llm)[0] as c:
        r = c.post("/v1/approve", json={"company": "Acme", "table": "PL",
                                         "label": "Finance costs", "template_id": "PL_7"})
        assert r.status_code == 204
        before = llm.generations
        a = c.post("/v1/classify", json=AMBIGUOUS).json()["assignment"]
        assert a["method"] == "approved" and llm.generations == before
        bad = c.post("/v1/approve", json={"company": "Acme", "table": "PL",
                                           "label": "x", "template_id": "BS_1"})
        assert bad.status_code == 422


def test_info(templates_db):
    with make_client(templates_db)[0] as c:
        i = c.get("/v1/info").json()
        assert i["model"] == "fake-qwen" and i["model_load_count"] == 1
        assert set(i["catalogue_versions"]) == {"PL", "BS"}


# =========================================================================== 5. concurrency
def _distinct(i):
    return AMBIGUOUS | {"label": f"Unclear line number {i}"}


def test_concurrent_requests_never_run_the_model_in_parallel(templates_db):
    llm = FakeHF(delay=0.1)
    with make_client(templates_db, llm)[0] as c:
        with ThreadPoolExecutor(6) as ex:
            codes = list(ex.map(lambda i: c.post("/v1/classify", json=_distinct(i)).status_code, range(6)))
        assert codes == [200] * 6
        assert llm.max_active == 1                        # lock held: one generation at a time
        assert llm.load_count == 1


def test_quick_accept_is_not_blocked_by_a_running_model_call(templates_db):
    llm = FakeHF(delay=1.5)
    with make_client(templates_db, llm)[0] as c:
        slow = threading.Thread(target=lambda: c.post("/v1/classify", json=_distinct(1)))
        slow.start(); time.sleep(0.3)                     # model call is now in progress
        t = time.perf_counter()
        r = c.post("/v1/classify", json=QUICK)
        fast = time.perf_counter() - t
        slow.join()
        assert r.json()["assignment"]["method"] == "quick_accept"
        assert fast < 0.75                                # answered while the model was busy


def test_back_pressure_returns_503_when_queue_is_full(templates_db):
    llm = FakeHF(delay=0.6)
    with make_client(templates_db, llm, max_queue=2)[0] as c:
        with ThreadPoolExecutor(5) as ex:
            codes = list(ex.map(lambda i: c.post("/v1/classify", json=_distinct(i)).status_code, range(5)))
        assert 503 in codes and 200 in codes              # some served, overflow rejected
        r = None
        for _ in range(20):                               # queue drains; service recovers
            r = c.post("/v1/classify", json=_distinct(99))
            if r.status_code == 200:
                break
            time.sleep(0.3)
        assert r.status_code == 200


def test_identical_concurrent_requests_make_one_model_call(templates_db):
    llm = FakeHF(delay=0.4)
    with make_client(templates_db, llm)[0] as c:
        before = llm.generations
        with ThreadPoolExecutor(8) as ex:
            res = list(ex.map(lambda _: c.post("/v1/classify", json=AMBIGUOUS).json()["assignment"], range(8)))
        assert llm.generations - before == 1                    # one generation for eight requests
        assert {a["template_id"] for a in res} == {"PL_7"}
        assert sorted(a["method"] for a in res).count("shared_in_flight") == 7


def test_slow_request_times_out_with_504(templates_db):
    llm = FakeHF(delay=1.0)
    with make_client(templates_db, llm, request_timeout_s=0.3)[0] as c:
        assert c.post("/v1/classify", json=AMBIGUOUS).status_code == 504


# =========================================================================== 5b. metrics, rejections, cache
def test_stats_count_requests_answers_and_cache_hits(templates_db):
    with make_client(templates_db)[0] as c:
        c.post("/v1/classify", json=AMBIGUOUS)                    # model
        c.post("/v1/classify", json=AMBIGUOUS)                    # cache
        c.post("/v1/classify", json=QUICK)                        # quick accept
        c.post("/v1/classify", json={"table": "XX", "label": "x"})  # 422
        st = c.get("/v1/stats").json()
        assert st["admitted"] == 3 and st["rejected"] == 0
        assert st["answers_by_method"] == {"llm": 1, "cache": 1, "quick_accept": 1}
        assert st["model_calls"] == 1 and st["answered_without_model_share"] == round(2 / 3, 4)
        assert st["requests_by_status"]["200"] >= 3 and st["requests_by_status"]["422"] == 1
        assert st["cache"]["hits"] == 1 and st["cache"]["entries"] == 2
        assert st["queue_limit"] == 32 and st["in_flight"] == 0 and st["in_flight_peak"] >= 1
        assert st["latency_s"]["p50"] is not None


def test_rejected_requests_are_counted_with_the_reason(templates_db):
    llm = FakeHF(delay=0.6)
    with make_client(templates_db, llm, max_queue=2)[0] as c:
        with ThreadPoolExecutor(6) as ex:
            codes = list(ex.map(lambda i: c.post("/v1/classify", json=_distinct(i)).status_code, range(6)))
        st = c.get("/v1/stats").json()
        assert codes.count(503) >= 1
        assert st["rejected_by_reason"]["queue_full"] == codes.count(503)
        assert st["admitted"] == codes.count(200)                  # every admitted request completed
        assert st["admitted"] + st["rejected"] == 6
        assert st["in_flight_peak"] <= 2 and st["in_flight"] == 0
        assert st["reject_rate"] == round(codes.count(503) / 6, 4)


def test_timeout_and_oversized_batch_and_not_ready_are_counted(templates_db):
    llm = FakeHF(delay=1.0)
    with make_client(templates_db, llm, request_timeout_s=0.2, max_batch=1)[0] as c:
        assert c.post("/v1/classify", json=AMBIGUOUS).status_code == 504
        assert c.post("/v1/classify/batch", json={"lines": [AMBIGUOUS, QUICK]}).status_code == 413
        rej = c.get("/v1/stats").json()["rejected_by_reason"]
        assert rej["timeout"] == 1 and rej["too_large"] == 1
    cold, _ = make_client(templates_db)                          # model not loaded yet
    assert cold.post("/v1/classify", json=AMBIGUOUS).status_code == 503
    assert cold.get("/v1/stats").json()["rejected_by_reason"]["not_ready"] == 1


def test_prometheus_endpoint_exposes_the_counters(templates_db):
    with make_client(templates_db)[0] as c:
        c.post("/v1/classify", json=AMBIGUOUS); c.post("/v1/classify", json=AMBIGUOUS)
        r = c.get("/metrics")
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
        text = r.text
        for needle in ('classifier_http_requests_total{path="/v1/classify",status="200"} 2',
                       "classifier_admitted_total 2", 'classifier_answers_total{method="cache"} 1',
                       'classifier_answers_total{method="llm"} 1', "classifier_queue_limit 32",
                       "classifier_cache_hits_total 1", "classifier_cache_entries 1",
                       'classifier_request_seconds_count{path="/v1/classify"} 2',
                       'classifier_request_seconds_bucket{path="/v1/classify",le="+Inf"} 2',
                       "# TYPE classifier_request_seconds histogram"):
            assert needle in text, needle


def test_metrics_work_before_the_model_is_ready(templates_db):
    cold, _ = make_client(templates_db)
    assert cold.get("/metrics").status_code == 200 and "classifier_queue_limit 32" in cold.get("/metrics").text


def test_pl_and_bs_share_one_bounded_cache(templates_db):
    with make_client(templates_db, cache_max_entries=3)[0] as c:
        assert c.app.state.classifiers["PL"].cache is c.app.state.classifiers["BS"].cache
        for i in range(6):
            c.post("/v1/classify", json=_distinct(i))
        st = c.get("/v1/stats").json()["cache"]
        assert st["entries"] == 3 and st["max_entries"] == 3 and st["evictions"] >= 3


def test_batch_answers_are_counted_per_line(templates_db):
    with make_client(templates_db)[0] as c:
        c.post("/v1/classify/batch", json={"lines": [AMBIGUOUS, QUICK, QUICK | {"label": "Other income"}]})
        st = c.get("/v1/stats").json()
        assert st["admitted"] == 1 and st["answers"] == 3          # one request, three answers


def test_defaults_are_queue_limit_32(templates_db):
    assert Settings(templates_db=templates_db).max_queue == 32


# =========================================================================== 6. server backend
import httpx                                                        # noqa: E402
from utilities.classifier import OpenAICompatClient                 # noqa: E402


class FakeLlamaServer:
    """Stands in for llama-server: /health, /v1/chat/completions with a per-call delay."""

    def __init__(self, delay=0.0, healthy=True):
        self.delay, self.up = delay, healthy
        self.calls = self.active = self.max_active = 0
        self._lock = threading.Lock()

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200 if self.up else 503, json={"status": "ok" if self.up else "loading"})
        with self._lock:
            self.calls += 1; self.active += 1; self.max_active = max(self.max_active, self.active)
        time.sleep(self.delay)
        with self._lock:
            self.active -= 1
        content = json.dumps({"template_id": "PL_7", "confidence": 0.95, "reason": "interest"})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


class MockedServerClient(OpenAICompatClient):
    def __init__(self, server: FakeLlamaServer):
        super().__init__("http://llama:8080/v1", "qwen-gguf")
        self._http = httpx.Client(transport=httpx.MockTransport(server.handler))


def server_app(templates_db, server, **kw):
    s = Settings(templates_db=templates_db, backend="server", llm_url="http://llama:8080/v1",
                 backend_wait_s=0, **kw)
    return TestClient(create_app(s, llm=MockedServerClient(server)))


def test_server_backend_holds_no_model_and_reports_ready(templates_db):
    srv = FakeLlamaServer()
    with server_app(templates_db, srv) as c:
        assert c.get("/readyz").json() == {"status": "ready"}
        info = c.get("/v1/info").json()
        assert info["backend"] == "server" and info["model_load_count"] is None   # nothing loaded here
        assert c.post("/v1/classify", json=AMBIGUOUS).json()["assignment"]["template_id"] == "PL_7"
        assert srv.calls == 1


def test_readiness_follows_the_model_server(templates_db):
    srv = FakeLlamaServer(healthy=False)
    with server_app(templates_db, srv) as c:
        r = c.get("/readyz")
        assert r.status_code == 503 and "unavailable" in r.json()["status"]
        srv.up = True
        assert c.get("/readyz").status_code == 200
        srv.up = False                                   # server dies later: stop taking traffic
        assert c.get("/readyz").status_code == 503
        assert c.get("/healthz").status_code == 200      # API process itself is still alive


def test_server_backend_requests_run_in_parallel(templates_db):
    srv = FakeLlamaServer(delay=0.4)
    with server_app(templates_db, srv) as c:
        t = time.perf_counter()
        with ThreadPoolExecutor(4) as ex:
            codes = list(ex.map(lambda i: c.post("/v1/classify", json=_distinct(i)).status_code, range(4)))
        took = time.perf_counter() - t
        assert codes == [200] * 4
        assert srv.max_active >= 2                       # several requests in the model server at once
        assert took < 4 * 0.4 * 0.8                      # clearly faster than one-at-a-time (1.6 s)


def test_server_down_gives_flagged_catch_all_not_an_error(templates_db):
    srv = FakeLlamaServer()
    srv.handler_orig = srv.handler

    def failing(request):
        if request.url.path == "/health":
            return httpx.Response(200)
        raise httpx.ConnectError("refused")
    client = MockedServerClient(srv)
    client._http = httpx.Client(transport=httpx.MockTransport(failing))
    s = Settings(templates_db=templates_db, backend="server", llm_url="http://llama:8080/v1", backend_wait_s=0)
    with TestClient(create_app(s, llm=client)) as c:
        r = c.post("/v1/classify", json=AMBIGUOUS)
        a = r.json()["assignment"]
        assert r.status_code == 200 and a["method"] == "catch_all" and a["needs_review"] is True


def test_server_backend_requires_a_url():
    from services.classifier_api import build_llm
    with pytest.raises(RuntimeError):
        build_llm(Settings(backend="server", llm_url=None))


# =========================================================================== 7. real model
HF_ON = os.environ.get("CLASSIFIER_HF") == "1"


@pytest.mark.skipif(not HF_ON, reason="set CLASSIFIER_HF=1 to start the service on the real model")
def test_real_model_loads_once_and_later_requests_skip_loading(templates_db):
    db = Path(templates_db)
    s = Settings(templates_db=db, backend="hf", warmup=True,
                 model=os.environ.get("CLASSIFIER_HF_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"),
                 cache_dir=os.environ.get("HF_HOME"))
    with TestClient(create_app(s)) as c:
        llm = c.app.state.llm
        assert llm.load_count == 1
        times = []
        for i in range(3):
            t = time.perf_counter()
            r = c.post("/v1/classify", json=_distinct(i) | {"label": ["Finance costs", "Auditors fees", "Bank charges"][i]})
            times.append(time.perf_counter() - t)
            assert r.status_code == 200
            assert r.json()["assignment"]["template_id"].startswith("PL_")
        assert llm.load_count == 1
        print("per-request seconds after startup:", [round(x, 1) for x in times])
