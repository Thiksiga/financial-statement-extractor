"""Run the D3 classifier over the sample statement and compare with the labelled templates.

Reads db/samples.db (statement lines + note lines with their reference template_id) and
db/templates.db, classifies every line with a local model, and prints top-1 accuracy, the
per-line result, and which lines were flagged for review (EV-01 style baseline).

Backends (--backend):
  hf      Hugging Face Transformers, in-process, GPU if available (default model Qwen2.5-1.5B-Instruct)
  server  a local OpenAI-compatible server (vLLM, llama.cpp, Ollama) via --llm-url
  none    embedding shortlist only; unclear lines are flagged for review

Usage:
  python scripts/classify.py --backend hf --cache-dir F:/hf_cache
  python scripts/classify.py --backend hf --model Qwen/Qwen2.5-7B-Instruct --4bit
  python scripts/classify.py --backend server --llm-url http://localhost:8000/v1 --model <name>
  python scripts/classify.py --no-quick-accept ... # send every line to the LLM
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utilities.classifier import (HFTransformersClient, LineContext, OpenAICompatClient,  # noqa: E402
                                  TemplateClassifier, load_templates)


class NoLLM:
    model, adapter = "none", "none"

    def complete(self, *a):
        raise ConnectionError("no LLM configured")


def sample_lines(samples_db: Path) -> list[tuple[LineContext, str]]:
    con = sqlite3.connect(str(samples_db))
    ent = con.execute("SELECT entity FROM statement LIMIT 1").fetchone()[0]
    out = []
    stmt_label = {}
    for label, tid in con.execute("SELECT label, template_id FROM statement_line ORDER BY line_no"):
        out.append((LineContext(table="PL", label=label, company=ent, sign=None), tid))
        stmt_label[label] = tid
    for note_title, label, tid in con.execute(
            "SELECT note_title, label, template_id FROM note_line ORDER BY note_line_id"):
        # the parent is the statement line whose title matches the note title, when there is one
        parent = next((l for l in stmt_label if l.lower().startswith(note_title.lower()[:5])), None)
        out.append((LineContext(table="PL", label=label, note_title=note_title, company=ent,
                                parent_label=parent, parent_template_id=stmt_label.get(parent)), tid))
    con.close()
    return [(c, t) for c, t in out if t]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--backend", choices=["hf", "server", "none"], default="hf")
    ap.add_argument("--llm-url", help="OpenAI-compatible base URL (backend=server)")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--cache-dir", default=os.environ.get("HF_HOME"), help="Hugging Face download folder")
    ap.add_argument("--4bit", dest="four_bit", action="store_true", help="bitsandbytes 4-bit (GPU)")
    ap.add_argument("--adapter", default="none", help="LoRA adapter version, part of the cache key")
    ap.add_argument("--table", default="PL", choices=["PL", "BS"])
    ap.add_argument("--templates-db", type=Path, default=ROOT / "db" / "templates.db")
    ap.add_argument("--samples-db", type=Path, default=ROOT / "db" / "samples.db")
    ap.add_argument("--no-quick-accept", action="store_true")
    args = ap.parse_args()

    if args.table != "PL":
        sys.exit("samples.db only carries PL reference labels; BS evaluation needs BS samples")
    if args.backend == "hf":
        llm = HFTransformersClient(args.model, args.adapter, args.cache_dir, load_in_4bit=args.four_bit)
        print(f"HF model {args.model} on {llm.device}")
    elif args.backend == "server":
        if not args.llm_url:
            sys.exit("--llm-url is required for --backend server")
        llm = OpenAICompatClient(args.llm_url, args.model, args.adapter)
    else:
        llm = NoLLM()
    clf = TemplateClassifier(load_templates(args.table, args.templates_db), llm,
                             use_quick_accept=not args.no_quick_accept)

    lines = sample_lines(args.samples_db)
    result = clf.classify_batch([c for c, _ in lines])
    right = 0
    print(f"{'label':60} {'expected':8} {'got':8} {'conf':>5}  method")
    for (ctx, want), a in zip(lines, result.assignments):
        ok = a.template_id == want
        right += ok
        flag = "" if ok else "  <-- MISS"
        if a.needs_review:
            flag += "  [review]"
        print(f"{(ctx.note_title + ' / ' if ctx.note_title else '') + ctx.label:60.60} "
              f"{want:8} {str(a.template_id):8} {a.confidence:5.2f}  {a.method.value}{flag}")
    n = len(lines)
    print(f"\ntop-1 accuracy: {right}/{n} = {right / n:.0%} | LLM calls: {result.llm_calls} | "
          f"run status: {result.status.value}")
    return 0 if right == n else 1


if __name__ == "__main__":
    raise SystemExit(main())
