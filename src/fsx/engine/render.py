"""Presentation of a RunResult: the final table with the calculation behind every value, as the assignment
asks ("show the calculation, not the total") and the design's section 14 prints it.

mode="signed"   every term keeps its sign:   PL_6 = -43,273 + 2,930,489 + 48,470 - 13,276
                (income-reducing lines that increase profit appear as minus terms, so the table balances)
mode="printed"  terms as printed in the report, signs left out: PL_6 = 43,273 + 2,930,489 + 48,470 + 13,276
                (the presentation used in the assignment's own example table)
"""
from __future__ import annotations

from fsx.engine.ledger import expression
from fsx.engine.models import RunResult, State

NOT_PRESENTED = "not presented"
NIL = "nil"


def cell(result: RunResult, template: str, year: int, mode: str = "signed", minus: str = "-") -> str:
    fv = result.value(template, year)
    if fv.state == State.NOT_PRESENTED:
        return NOT_PRESENTED
    if fv.state == State.NIL:
        return NIL
    return expression([v for v, _ in fv.terms], minus, magnitudes=(mode == "printed"), places=result.places)


def mapped_from(result: RunResult, template: str) -> str:
    seen: list[str] = []
    for fv in result.final_values:
        if fv.template_id == template:
            for value, source in fv.terms:
                if (value != 0 or fv.state == State.NIL) and source and source not in seen:
                    seen.append(source)
    return ", ".join(seen) if seen else "Not in this statement"


def total_cell(result: RunResult, template: str, year: int) -> str:
    fv = result.value(template, year)
    from fsx.engine.ledger import fmt
    return {State.NOT_PRESENTED: NOT_PRESENTED, State.NIL: NIL}.get(fv.state, fmt(fv.total, "-", result.places))


def render_table(result: RunResult, mode: str = "signed", minus: str = "-", totals: bool = False,
                 markdown: bool = True) -> str:
    """The final PL table: Template ID | name | one column per year | mapped from."""
    head = ["Template ID", "Template name"] + [str(y) for y in result.years] + ["Mapped from"]
    rows = []
    for t in sorted({f.template_id for f in result.final_values}):
        name = next(f.template_name for f in result.final_values if f.template_id == t)
        cols = []
        for y in result.years:
            c = cell(result, t, y, mode, minus)
            cols.append(f"{c}  =  {total_cell(result, t, y)}" if totals and c not in (NOT_PRESENTED, NIL) else c)
        rows.append([t, name] + cols + [mapped_from(result, t)])
    if markdown:
        out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
        out += ["| " + " | ".join(r) + " |" for r in rows]
        return "\n".join(out)
    widths = [max(len(r[i]) for r in [head] + rows) for i in range(len(head))]
    line = lambda r: "  ".join(c.ljust(w) for c, w in zip(r, widths))
    return "\n".join([line(head), line(["-" * w for w in widths])] + [line(r) for r in rows])


def render_report(result: RunResult, mode: str = "signed", totals: bool = True) -> str:
    """Table + status + checks + flags, for a terminal or a log."""
    out = [f"{result.entity}  |  years {', '.join(map(str, result.years))}  |  {result.currency}"
           f"{'' if result.scale == 1 else f' (values x{result.scale})'}", "",
           render_table(result, mode, totals=totals, markdown=False), "",
           f"status: {result.status.value}", "checks:"]
    for c in result.checks:
        mark = "n/a " if not c.applicable else ("pass" if c.passed else "FAIL")
        out.append(f"  {c.id} {mark}  {c.name}" + (f"  [{c.detail}]" if c.detail else ""))
    if result.flags:
        out.append("flags:")
        out += [f"  {f.severity.value:7} {f.code}: {f.message}" for f in result.flags]
    return "\n".join(out)
