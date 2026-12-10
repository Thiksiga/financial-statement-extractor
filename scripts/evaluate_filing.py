"""Evaluate the AI classifier and the calculation engine on one prepared filing.

Runs the filing twice through the calculation engine:
  1. gold      templates taken from the `reference_template` labels (my labels, the known-good assignment)
  2. ai        templates assigned by the real classifier (llama.cpp / vLLM server or Hugging Face)
and reports, as JSON (and a short text summary):
  * classification accuracy of the AI against the gold labels, per line, with the method that decided it
  * the final PL table of both runs, cell by cell, and which cells differ
  * checks, flags and status of both runs
  * timing and the number of model calls

Usage
  python scripts/evaluate_filing.py examples/ausnet.json --llm-url http://127.0.0.1:8080/v1 --model qwen-bf16 --out results/ausnet_eval.json
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import Counter
from pathlib import Path

from fsx.paths import TEMPLATES_DB


from fsx.engine import EngineConfig, FilingInput, ReferenceAssigner, render_table, run_filing
from fsx.engine.evaluation import score_lines, summarise_scores, table_diffs
from fsx.engine.models import PL_TEMPLATES
from fsx.engine.render import cell
from fsx.classifier import (HFTransformersClient, OpenAICompatClient, TemplateClassifier,
                                  load_templates)


class Counting:
    """Wraps an assigner to count calls and time them."""

    def __init__(self, fn) -> None:
        self.fn, self.calls, self.seconds = fn, 0, 0.0
        self._lock = threading.Lock()

    def __call__(self, ctx):
        t = time.perf_counter()
        a = self.fn(ctx)
        with self._lock:                                  # called from several threads with --workers > 1
            self.calls += 1
            self.seconds += time.perf_counter() - t
        return a


def summarise(result) -> dict:
    return {
        "status": result.status.value,
        "checks": {c.id: ("n/a" if not c.applicable else "pass" if c.passed else "FAIL") for c in result.checks},
        "check_detail": {c.id: c.detail for c in result.checks if c.detail},
        "flags": [f.to_dict() for f in result.flags],
        "flag_counts": dict(Counter(f.code for f in result.flags)),
        "review_count": result.review_count,
        "table": {f"{f.template_id}|{f.year}": {"state": f.state.value, "total": str(f.total), "expression": cell(result, f.template_id, f.year)}
                  for f in result.final_values},
        "tolerance": str(result.tolerance), "places": result.places,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("input", type=Path)
    ap.add_argument("--backend", choices=["server", "hf"], default="server")
    ap.add_argument("--llm-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="qwen-bf16")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--no-quick-accept", action="store_true")
    ap.add_argument("--workers", type=int, default=1, help="classifier requests in flight at once (use <= server slots)")
    ap.add_argument("--templates-db", type=Path, default=TEMPLATES_DB)
    ap.add_argument("--out", type=Path, help="write the full evaluation as JSON")
    args = ap.parse_args()

    filing = FilingInput.model_validate_json(args.input.read_text(encoding="utf-8"))

    gold = run_filing(filing, ReferenceAssigner(filing), EngineConfig())

    llm = (OpenAICompatClient(args.llm_url, args.model) if args.backend == "server"
           else HFTransformersClient(args.model, cache_dir=args.cache_dir))
    clf = TemplateClassifier(load_templates("PL", args.templates_db), llm, use_quick_accept=not args.no_quick_accept)
    counted = Counting(clf.classify)
    t0 = time.perf_counter()
    ai = run_filing(filing, counted, EngineConfig(workers=args.workers))
    wall = time.perf_counter() - t0

    # ---- classification accuracy against the gold labels, and the table differences (shared with the web app)
    rows = score_lines(gold, ai)
    scores = summarise_scores(rows)
    diffs = [{**d, "gold_total": str(d["gold_total"]), "ai_total": str(d["ai_total"])} for d in table_diffs(gold, ai)]

    out = {
        "entity": filing.entity, "years": filing.years,
        "classification": {**{k: scores[k] for k in ("all_lines", "lines_with_a_gold_template", "statement_lines",
                                                     "note_lines", "by_method", "wrong", "confusion",
                                                     "lines_without_a_gold_template")}, "all": rows},
        "classifier": {"workers": args.workers, "calls_to_classify": counted.calls, "model_calls": clf.llm_calls,
                       "seconds_in_classifier": round(counted.seconds, 1), "wall_seconds_ai_run": round(wall, 1),
                       "cache": clf.cache.stats() if hasattr(clf.cache, "stats") else None},
        "gold": summarise(gold), "ai": summarise(ai),
        "table_cells_that_differ": diffs, "cells_total": len(PL_TEMPLATES) * len(filing.years),
        "table_gold_markdown": render_table(gold), "table_ai_markdown": render_table(ai),
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    c = out["classification"]
    s = c['lines_with_a_gold_template']
    print(f"{filing.entity}: raw model answers {s['correct']}/{s['n']} ({s['accuracy']:.0%}) correct on lines with a gold template; "
          f"after the sign guard {s['correct_after_sign_guard']}/{s['n']}; "
          f"statement {c['statement_lines']['correct']}/{c['statement_lines']['n']}, notes {c['note_lines']['correct']}/{c['note_lines']['n']}")
    print(f"model calls {clf.llm_calls}, classifier time {counted.seconds:.0f}s | gold status {gold.status.value}, ai status {ai.status.value}")
    print(f"table cells that differ from the gold run: {len(diffs)} of {out['cells_total']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
