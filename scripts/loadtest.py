"""Load generator for the classifier service (closed-loop: N requests, C in flight at a time).

Traffic patterns (--mix)
  llm        every line is unclear, so each one needs the model (worst case, model-bound)
  quick      every line is a clear match, decided by the shortlist with no model call (API-bound)
  mixed:0.7  70 % quick lines, 30 % model lines, shuffled (a realistic report)
  duplicate  the same line sent by everyone at once (thundering herd / single-flight check)

Every line gets a unique number so the answer cache never hides the work, except `duplicate`.

Usage:
  python scripts/loadtest.py --url http://127.0.0.1:8000 --requests 32 --concurrency 16 --mix llm
Prints throughput, latency percentiles, status codes and how each answer was produced.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
from collections import Counter

import httpx

UNCLEAR = ["Bank charges", "Staff training costs", "Legal fees paid", "Insurance premiums",
           "Courier and freight costs", "Printing and stationery", "Telephone and internet",
           "Repairs and maintenance", "Consulting fees", "Software subscriptions",
           "Auditors remuneration", "Finance costs"]
CLEAR = ["Income tax expense", "Raw materials and consumables used", "Selling and distribution expenses",
         "Other income", "Bad and doubtful debt expenses", "Interest on bank loans"]


def build_lines(n: int, mix: str, tag: str, seed: int = 7) -> list[dict]:
    rnd = random.Random(seed)
    lines = []
    quick_share = {"llm": 0.0, "quick": 1.0, "duplicate": 0.0}.get(mix)
    if quick_share is None:
        quick_share = float(mix.split(":")[1])
    for i in range(n):
        if mix == "duplicate":
            label = "Duplicate probe line " + tag
        elif rnd.random() < quick_share:
            label = f"{rnd.choice(CLEAR)} {tag}-{i}"
        else:
            label = f"{rnd.choice(UNCLEAR)} {tag}-{i}"
        lines.append({"table": "PL", "label": label, "company": "LoadTest"})
    return lines


def pct(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    values = sorted(values)
    return values[min(len(values) - 1, int(round(p / 100 * (len(values) - 1))))]


async def run(url: str, requests: int, concurrency: int, mix: str, tag: str | None = None,
              timeout: float = 600.0) -> dict:
    tag = tag or str(int(time.time()) % 100000)
    lines = build_lines(requests, mix, tag)
    sem = asyncio.Semaphore(concurrency)
    results: list[tuple[int, float, str | None]] = []

    limits = httpx.Limits(max_connections=max(concurrency, 10) * 2)
    async with httpx.AsyncClient(base_url=url, timeout=timeout, limits=limits) as client:
        async def one(line):
            async with sem:
                t = time.perf_counter()
                try:
                    r = await client.post("/v1/classify", json=line)
                    method = r.json().get("assignment", {}).get("method") if r.status_code == 200 else None
                    results.append((r.status_code, time.perf_counter() - t, method))
                except Exception as exc:                     # noqa: BLE001
                    results.append((0, time.perf_counter() - t, type(exc).__name__))
        t0 = time.perf_counter()
        await asyncio.gather(*(one(l) for l in lines))
        wall = time.perf_counter() - t0

    ok = [r for r in results if r[0] == 200]
    lat = [r[1] for r in ok]
    llm_lat = [r[1] for r in ok if r[2] == "llm"]
    quick_lat = [r[1] for r in ok if r[2] == "quick_accept"]
    rejected_lat = [r[1] for r in results if r[0] in (503, 504)]
    return {
        "requests": requests, "concurrency": concurrency, "mix": mix,
        "wall_s": round(wall, 2),
        "ok": len(ok), "status": dict(Counter(r[0] for r in results)),
        "methods": dict(Counter(r[2] for r in ok)),
        "req_per_s": round(len(ok) / wall, 2),
        "lines_per_min": round(len(ok) / wall * 60, 1),
        "latency_s": {"p50": round(pct(lat, 50), 3), "p95": round(pct(lat, 95), 3),
                      "max": round(max(lat), 3) if lat else None,
                      "mean": round(statistics.mean(lat), 3) if lat else None},
        "llm_latency_s": {"p50": round(pct(llm_lat, 50), 2), "p95": round(pct(llm_lat, 95), 2)} if llm_lat else None,
        "rejected_latency_s": ({"p50": round(pct(rejected_lat, 50), 3), "max": round(max(rejected_lat), 3)}
                               if rejected_lat else None),
        "quick_latency_s": {"p50": round(pct(quick_lat, 50), 3), "p95": round(pct(quick_lat, 95), 3)} if quick_lat else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--requests", type=int, default=32)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--mix", default="llm", help="llm | quick | mixed:<quick share> | duplicate")
    ap.add_argument("--tag", default=None, help="makes line texts unique per run (default: time based)")
    args = ap.parse_args()
    print(json.dumps(asyncio.run(run(args.url, args.requests, args.concurrency, args.mix, args.tag)), indent=2))


if __name__ == "__main__":
    main()
