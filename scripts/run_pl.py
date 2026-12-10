"""Compute the PL template table for one filing: statement lines + note lines in, balanced table with the
calculation behind every value out.

Input is a JSON file in the engine's FilingInput format (see examples/figure1.json), or one of the bundled
examples by name: figure1 (the assignment's worked example) or yhi_full (the design document's section 14).

Template IDs come from an assigner:
  reference   the labelled templates written in the input (default; no model needed)
  server      the AI classifier through a local llama.cpp / vLLM server        (--llm-url)
  hf          the AI classifier through Hugging Face Transformers, in process  (--model, --cache-dir)

Usage
  python scripts/run_pl.py figure1
  python scripts/run_pl.py yhi_full --mode printed
  python scripts/run_pl.py my_filing.json --bundle runs/my_filing
  python scripts/run_pl.py figure1 --assigner server --llm-url http://127.0.0.1:8080/v1
"""
from __future__ import annotations

import argparse
import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import EngineConfig, FilingInput, ReferenceAssigner, render_report, run_filing    # noqa: E402
from engine.bundle import write_bundle                                                        # noqa: E402
from engine.render import render_table                                                        # noqa: E402


def load(arg: str) -> FilingInput:
    path = Path(arg)
    if not path.exists():
        path = ROOT / "examples" / f"{arg}.json"
    if not path.exists():
        sys.exit(f"input not found: {arg} (give a JSON file, or figure1 / yhi_full)")
    return FilingInput.model_validate_json(path.read_text(encoding="utf-8"))


def build_assigner(args, filing: FilingInput):
    if args.assigner == "reference":
        return ReferenceAssigner(filing)
    from utilities.classifier import (HFTransformersClient, OpenAICompatClient, TemplateClassifier,
                                      load_templates)
    templates = load_templates("PL", args.templates_db)
    if args.assigner == "server":
        if not args.llm_url:
            sys.exit("--llm-url is required with --assigner server")
        llm = OpenAICompatClient(args.llm_url, args.model)
    else:
        llm = HFTransformersClient(args.model, cache_dir=args.cache_dir)
    return TemplateClassifier(templates, llm).classify


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("input", help="filing JSON, or figure1 / yhi_full")
    ap.add_argument("--assigner", choices=["reference", "server", "hf"], default="reference")
    ap.add_argument("--llm-url", help="OpenAI-compatible base URL (assigner=server)")
    ap.add_argument("--model", default="qwen2.5-1.5b-instruct-bf16")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--templates-db", type=Path, default=ROOT / "db" / "templates.db")
    ap.add_argument("--mode", choices=["signed", "printed"], default="signed",
                    help="signed: terms keep their sign (design section 14); printed: as in the assignment's table")
    ap.add_argument("--no-totals", action="store_true", help="show only the expressions, not the totals")
    ap.add_argument("--unresolved", choices=["add", "flag"], default="add",
                    help="leftover note line whose owner line is not in the statement: add it to its own template "
                         "(assignment's Figure 1) or flag it and leave it (design's LEFTOVER_UNRESOLVED)")
    ap.add_argument("--markdown", action="store_true", help="print only the markdown table")
    ap.add_argument("--bundle", type=Path, help="write the run bundle (ledger, checks, final values...) to this folder")
    args = ap.parse_args()

    filing = load(args.input)
    result = run_filing(filing, build_assigner(args, filing), EngineConfig(unresolved_leftover=args.unresolved))
    if args.markdown:
        print(render_table(result, args.mode))
    else:
        print(render_report(result, args.mode, totals=not args.no_totals))
    if args.bundle:
        print(f"\nrun bundle written to {write_bundle(result, args.bundle)}")
    return 0 if result.status.value != "failed_checks" else 1


if __name__ == "__main__":
    raise SystemExit(main())
