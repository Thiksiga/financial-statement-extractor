"""Compare two runs of the same filing: the gold run (reference labels) and an AI-driven run.

Used by scripts/evaluate_filing.py and by the web app, so both report the same numbers.

`gold` is the reference LABEL (the gold run's raw assignment, not what the gold run finally used: its own sign
guard can keep a line elsewhere). `ai` is the classifier's RAW answer; `after_guard` is the template the engine
finally used for the AI run (the sign guard keeps a note line in its statement line's template when the answer
contradicts the line's sign).
"""
from __future__ import annotations

from collections import Counter

from fsx.engine.models import PL_TEMPLATES, Role, RunResult


def score_lines(gold: RunResult, ai: RunResult) -> list[dict]:
    rows: list[dict] = []
    for g, a in zip(gold.statement_lines, ai.statement_lines):
        if a.role == Role.LINE:
            rows.append({"kind": "statement", "where": "income statement", "label": a.label, "gold": g.assigned_template,
                         "ai": a.assigned_template, "after_guard": a.template, "method": a.method,
                         "confidence": a.confidence, "disposition": ""})
    for g, a in zip(gold.note_lines, ai.note_lines):
        if a.role == Role.LINE:
            rows.append({"kind": "note", "where": f"note {a.note_no}", "label": a.label, "gold": g.assigned_template,
                         "ai": a.assigned_template, "after_guard": a.template, "method": a.method,
                         "confidence": a.confidence, "disposition": a.disposition})
    for r in rows:
        r["correct"] = r["gold"] == r["ai"]
        r["correct_after_guard"] = r["gold"] == r["after_guard"]
    return rows


def accuracy(rows: list[dict]) -> dict:
    n = len(rows)
    return {"n": n, "correct": sum(r["correct"] for r in rows),
            "accuracy": round(sum(r["correct"] for r in rows) / n, 4) if n else None,
            "correct_after_sign_guard": sum(r["correct_after_guard"] for r in rows)}


def summarise_scores(rows: list[dict]) -> dict:
    """Lines with no gold template (subtotals aside, e.g. capital expenditure) cannot be answered correctly
    by a classifier that must choose one of eight IDs, so they are reported apart."""
    scored = [r for r in rows if r["gold"] is not None]
    return {
        "all_lines": accuracy(rows),
        "lines_with_a_gold_template": accuracy(scored),
        "statement_lines": accuracy([r for r in scored if r["kind"] == "statement"]),
        "note_lines": accuracy([r for r in scored if r["kind"] == "note"]),
        "by_method": {m: accuracy([r for r in scored if r["method"] == m])
                      for m in sorted({r["method"] for r in scored if r["method"]})},
        "confusion": [{"gold": g, "ai": a, "n": n} for (g, a), n in
                      Counter((r["gold"], r["ai"]) for r in scored if not r["correct"]).most_common()],
        "wrong": [r for r in rows if not r["correct"]],
        "lines_without_a_gold_template": [r for r in rows if r["gold"] is None],
    }


def table_diffs(gold: RunResult, ai: RunResult) -> list[dict]:
    from fsx.engine.render import cell
    out = []
    for t in PL_TEMPLATES:
        for y in gold.years:
            g, a = gold.value(t, y), ai.value(t, y)
            if (g.state, g.total) != (a.state, a.total):
                out.append({"template": t, "year": y, "gold": cell(gold, t, y), "gold_total": g.total,
                            "ai": cell(ai, t, y), "ai_total": a.total})
    return out
