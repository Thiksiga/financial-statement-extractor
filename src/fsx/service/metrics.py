"""In-process request metrics for the classifier service (no extra dependencies).

Tracks, per API process
  requests    every HTTP request by path and status code
  admitted    requests accepted for classification
  rejected    refused requests by reason: queue_full (503), not_ready (503), timeout (504), too_large (413)
  methods     how each answer was produced: llm, quick_accept, cache, shared_in_flight, approved, catch_all
  in flight   current and peak number of requests being classified
  latency     histogram (Prometheus buckets) and a rolling window for p50 / p95 / p99

Read it as Prometheus text at GET /metrics, or as JSON at GET /v1/stats.

Counters are per process. With several API workers each keeps its own, so scrape every worker
(or run one API process per container, the recommended layout).
"""
from __future__ import annotations

import threading
import time
from collections import Counter, deque

BUCKETS = (0.005, 0.025, 0.1, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300)
KNOWN_PATHS = {"/healthz", "/readyz", "/metrics", "/v1/info", "/v1/stats", "/v1/classify",
               "/v1/classify/batch", "/v1/approve"}


def _pct(sorted_vals: list[float], p: float):
    if not sorted_vals:
        return None
    return round(sorted_vals[min(len(sorted_vals) - 1, int(round(p / 100 * (len(sorted_vals) - 1))))], 4)


class Metrics:
    def __init__(self, queue_limit: int, window: int = 2000) -> None:
        self.queue_limit = queue_limit
        self.started = time.time()
        self._lock = threading.Lock()
        self.requests: Counter = Counter()          # (path, status)
        self.rejected: Counter = Counter()          # reason
        self.methods: Counter = Counter()           # answer method
        self.needs_review = 0
        self.admitted = 0
        self.inflight = 0
        self.inflight_peak = 0
        self._bucket_counts: dict[str, list[int]] = {}   # path -> cumulative-by-bucket counts (non-cumulative here)
        self._sum: Counter = Counter()
        self._count: Counter = Counter()
        self._recent: deque = deque(maxlen=window)  # (path, seconds) of successful classifications

    # -- recording ---------------------------------------------------------------------
    def request(self, path: str, status: int, seconds: float) -> None:
        path = path if path in KNOWN_PATHS else "other"
        with self._lock:
            self.requests[(path, status)] += 1
            counts = self._bucket_counts.setdefault(path, [0] * (len(BUCKETS) + 1))
            for i, edge in enumerate(BUCKETS):
                if seconds <= edge:
                    counts[i] += 1
                    break
            else:
                counts[-1] += 1
            self._sum[path] += seconds
            self._count[path] += 1
            if status == 200 and path.startswith("/v1/classify"):
                self._recent.append(seconds)

    def reject(self, reason: str) -> None:
        with self._lock:
            self.rejected[reason] += 1

    def try_admit(self, limit: int) -> bool:
        """Atomically take one in-flight slot unless `limit` requests are already in flight."""
        with self._lock:
            if self.inflight >= limit:
                return False
            self.admitted += 1
            self.inflight += 1
            self.inflight_peak = max(self.inflight_peak, self.inflight)
            return True

    def release(self) -> None:
        with self._lock:
            self.inflight -= 1

    def answers(self, assignments) -> None:
        with self._lock:
            for a in assignments:
                self.methods[a.method.value] += 1
                self.needs_review += bool(a.needs_review)

    # -- reading -----------------------------------------------------------------------
    def snapshot(self, cache: dict | None = None) -> dict:
        with self._lock:
            by_status: Counter = Counter()
            for (_, status), n in self.requests.items():
                by_status[str(status)] += n
            total = sum(self.requests.values())
            recent = sorted(self._recent)
            rejected = sum(self.rejected.values())
            answered = sum(self.methods.values())
            model_calls = self.methods.get("llm", 0)
            return {
                "uptime_s": round(time.time() - self.started, 1),
                "requests_total": total,
                "requests_by_status": dict(by_status),
                "admitted": self.admitted,
                "rejected": rejected,
                "rejected_by_reason": dict(self.rejected),
                "reject_rate": round(rejected / (self.admitted + rejected), 4) if (self.admitted + rejected) else None,
                "in_flight": self.inflight, "in_flight_peak": self.inflight_peak,
                "queue_limit": self.queue_limit,
                "answers": answered, "answers_by_method": dict(self.methods),
                "needs_review": self.needs_review,
                "model_calls": model_calls,
                "answered_without_model_share": round(1 - model_calls / answered, 4) if answered else None,
                "latency_s": {"window": len(recent), "p50": _pct(recent, 50), "p95": _pct(recent, 95),
                              "p99": _pct(recent, 99), "max": round(recent[-1], 4) if recent else None},
                "cache": cache,
            }

    def prometheus(self, cache: dict | None = None) -> str:
        s = self.snapshot(cache)
        out: list[str] = []

        def block(name, kind, help_, rows):
            out.append(f"# HELP {name} {help_}")
            out.append(f"# TYPE {name} {kind}")
            out.extend(rows)

        with self._lock:
            req_rows = [f'classifier_http_requests_total{{path="{p}",status="{st}"}} {n}'
                        for (p, st), n in sorted(self.requests.items())]
            hist_rows = []
            for path, counts in sorted(self._bucket_counts.items()):
                cum = 0
                for edge, c in zip(BUCKETS, counts):
                    cum += c
                    hist_rows.append(f'classifier_request_seconds_bucket{{path="{path}",le="{edge}"}} {cum}')
                cum += counts[-1]
                hist_rows.append(f'classifier_request_seconds_bucket{{path="{path}",le="+Inf"}} {cum}')
                hist_rows.append(f'classifier_request_seconds_sum{{path="{path}"}} {self._sum[path]:.6f}')
                hist_rows.append(f'classifier_request_seconds_count{{path="{path}"}} {self._count[path]}')
            rej_rows = [f'classifier_rejected_total{{reason="{r}"}} {n}' for r, n in sorted(self.rejected.items())]
            meth_rows = [f'classifier_answers_total{{method="{m}"}} {n}' for m, n in sorted(self.methods.items())]

        block("classifier_http_requests_total", "counter", "HTTP requests by path and status", req_rows)
        block("classifier_admitted_total", "counter", "Requests accepted for classification",
              [f"classifier_admitted_total {s['admitted']}"])
        block("classifier_rejected_total", "counter", "Requests refused, by reason", rej_rows)
        block("classifier_answers_total", "counter", "Answers by how they were produced", meth_rows)
        block("classifier_needs_review_total", "counter", "Answers flagged for review",
              [f"classifier_needs_review_total {s['needs_review']}"])
        block("classifier_in_flight", "gauge", "Requests being classified now", [f"classifier_in_flight {s['in_flight']}"])
        block("classifier_in_flight_peak", "gauge", "Highest in-flight count since start",
              [f"classifier_in_flight_peak {s['in_flight_peak']}"])
        block("classifier_queue_limit", "gauge", "Configured in-flight limit per API process",
              [f"classifier_queue_limit {s['queue_limit']}"])
        if cache:
            for k in ("entries", "max_entries", "hits", "misses", "evictions", "expired"):
                kind = "gauge" if k in ("entries", "max_entries") else "counter"
                suffix = "" if kind == "gauge" else "_total"
                block(f"classifier_cache_{k}{suffix}", kind, f"Answer cache {k}",
                      [f"classifier_cache_{k}{suffix} {cache[k]}"])
        block("classifier_request_seconds", "histogram", "Request latency by path", hist_rows)
        return "\n".join(out) + "\n"
