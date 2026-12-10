"""The run bundle (design section 3): everything needed to audit one run, written once.

  runs/<name>/
    final_values.json   one entry per template x year: total, state, expression and every term with its source
    line_results.json   role, template and parent of every statement and note line
    assignments.json    the classifier's answer for every line: template, confidence, method, reason
    ledger.json         every anchor / move / confirm / pool_close / add entry
    checks.json         check results (C1-C7), flags and the run status
    table.md            the final table as shown to a reader
"""
from __future__ import annotations

import json
from pathlib import Path

from fsx.engine.models import RunResult
from fsx.engine.render import render_table


def write_bundle(result: RunResult, folder: str | Path) -> Path:
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    d = result.to_dict()

    def dump(name: str, obj) -> None:
        (out / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")

    dump("final_values.json", d["final_values"])
    dump("line_results.json", {"statement_lines": d["statement_lines"], "note_lines": d["note_lines"],
                               "links": d["links"]})
    dump("assignments.json", [
        {"line": s.label, "kind": "statement", "template": s.template, "confidence": s.confidence,
         "method": s.method, "reason": s.reason, "needs_review": s.needs_review}
        for s in result.statement_lines if s.method is not None] + [
        {"line": f"{n.label} (note {n.note_no})", "kind": "note", "template": n.template, "confidence": n.confidence,
         "method": n.method, "reason": n.reason, "needs_review": n.needs_review}
        for n in result.note_lines if n.method is not None])
    dump("ledger.json", d["ledger"])
    dump("checks.json", {"status": d["status"], "checks": d["checks"], "flags": d["flags"],
                         "review_count": d["review_count"]})
    (out / "table.md").write_text(render_table(result) + "\n", encoding="utf-8")
    return out
