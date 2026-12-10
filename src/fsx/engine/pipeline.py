"""The master flow for one filing (design section 1). Everything runs in memory; nothing is written until
the caller chooses to save the result.

  0  open run          an empty buffer for every PL template x year
  1  prepare           apply scale; a missing year becomes 0 and is flagged
  2  subtotals (D1)    SUBTOTAL / OCI rows are never mapped
  3  classify          the AI node (D3) gives every statement line a Template ID
  4  anchor            one ANCHOR ledger entry per line x year (statement values taken as printed)
  5  link notes (D4)   matching block per statement line, orientation +-1   (uses D2)
  6  classify notes    the AI node again, now with the parent line and its template as context
  7  redistribute (D5) MOVE / CONFIRM, sign guard
  8  leftovers (D6)    memo, pool carve-out, catch-all, unanchored
  9  close POOL        what is left goes to PL_6
 10  checks (D8)       C1-C7, flags, status

The classifier is any callable `LineContext -> Assignment` (fsx.classifier.TemplateClassifier.classify
fits directly), so the arithmetic never depends on a particular model.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Callable, Optional

from fsx.engine.checks import decide_status, run_checks
from fsx.engine.ledger import RunContext
from fsx.engine.models import (PL_TEMPLATES, POOL, FilingInput, FinalValue, Kind, NLine, Role, RunResult,
                           Severity, SLine, State, parse_note_refs)
from fsx.engine.notes import NoteIndex, link_notes
from fsx.engine.redistribute import close_pool, redistribute, resolve_leftovers
from fsx.engine.subtotals import detect_subtotals, is_profit_for_year
from fsx.classifier import Assignment, LineContext, Method

Assigner = Callable[[LineContext], Assignment]

BY_FUNCTION_LINE = re.compile(r"^\s*(total\s+|operating\s+)?expenses?\s*$", re.I)   # a bare "Expenses" line only
ZERO = Decimal(0)


@dataclass
class EngineConfig:
    tolerance: Decimal = Decimal(1)                  # +-1 UNIT of the report (assumption 6); a unit is one step of
                                                     # the last printed decimal place, times the scale ($M, 1 decimal: 0.1)
    confidence_threshold: float = 0.80
    unresolved_leftover: str = "add"                 # "add" (assignment's Figure 1) or "flag" (design's LEFTOVER_UNRESOLVED)
    by_function_line: re.Pattern = BY_FUNCTION_LINE  # a PL_6 line matching this feeds the POOL


def run_filing(filing: FilingInput, assigner: Assigner, config: Optional[EngineConfig] = None) -> RunResult:
    cfg = config or EngineConfig()
    years = list(filing.years)
    places, tol = _unit(filing, cfg)                                                 # rounding tolerance of this report
    ctx = RunContext(years)                                                          # step 0
    ctx.places = places

    stmt, notes = _prepare(filing, ctx)                                              # step 1
    detect_subtotals(stmt, years, ctx, tol)                                          # step 2
    review = _classify_statement(stmt, assigner, filing, ctx, cfg)                   # step 3
    _anchor(stmt, ctx, years, cfg)                                                   # step 4

    index = NoteIndex(notes, years, ctx, tol)                                        # step 5
    for note_no in index.notes:                                                      # blocks of every note (D2)
        index.blocks(note_no)
    links = link_notes(stmt, index, years, ctx, tol)

    review += _classify_notes(notes, links, assigner, filing, ctx, cfg)              # step 6
    redistribute(links, ctx, years)                                                  # step 7
    has_profit = any(s.role == Role.SUBTOTAL and is_profit_for_year(s) for s in stmt)
    resolve_leftovers(notes, stmt, ctx, years, tol, cfg.unresolved_leftover, has_profit)   # step 8
    close_pool(ctx, years)                                                           # step 9

    checks = run_checks(ctx, stmt, links, years, review, tol)                        # step 10
    status = decide_status(checks, ctx)
    return RunResult(filing.entity, years, filing.currency, filing.scale, status, _final_values(ctx, years),
                     checks, ctx.flags, ctx.ledger, stmt, notes, links, review, places, tol)


# --------------------------------------------------------------------------- rounding unit
def _unit(filing: FilingInput, cfg: EngineConfig) -> tuple[Optional[int], Decimal]:
    """Decimals the report prints and the rounding tolerance in currency units.

    The design allows +-1 "in the unit of the report" (assumption 6). In a report in $M with one decimal the
    unit is 0.1, not 1: a tolerance of 1 would hide errors of up to $1M, and would let 443.4 + 73.4 + 0.3
    pass for 516.8. So the tolerance is `cfg.tolerance` steps of the last printed decimal place, times the
    scale ($'000 reports: one step is 1,000 dollars)."""
    dp = 0
    for v in [x for s in filing.statement_lines for x in s.values.values()] + \
             [x for n in filing.note_lines for x in n.values.values()]:
        if v is not None and not isinstance(v, int):
            dp = max(dp, min(4, -v.as_tuple().exponent)) if v.as_tuple().exponent < 0 else dp
    unit = (Decimal(10) ** -dp) * Decimal(filing.scale)
    return (dp if dp and filing.scale == 1 else None), cfg.tolerance * unit


# --------------------------------------------------------------------------- step 1
def _prepare(filing: FilingInput, ctx: RunContext) -> tuple[list[SLine], list[NLine]]:
    scale, years = Decimal(filing.scale), filing.years
    stmt: list[SLine] = []
    for i, s in enumerate(filing.statement_lines, 1):
        line_no = s.line_no or i
        printed = {y: s.values.get(y) for y in years}
        heading = all(v is None for v in printed.values()) and not any(s.raw.get(y) for y in years)
        line = SLine(line_no, s.label, parse_note_refs(s.notes_raw), printed,
                     {y: (printed[y] if printed[y] is not None else ZERO) * scale for y in years},
                     {y: s.raw.get(y, "") for y in years}, s.bold, s.rule_above, s.reference_template)
        if heading:
            line.role = Role.HEADING
        else:
            for y in years:
                if printed[y] is None:
                    ctx.flag("MISSING_YEAR", Severity.WARNING,
                             f"'{s.label}' has no value for {y}; taken as 0", f"statement line {line_no}")
        stmt.append(line)

    notes: list[NLine] = []
    for i, n in enumerate(filing.note_lines):
        printed = {y: n.values.get(y) for y in years}
        for y in years:
            if printed[y] is None:
                ctx.flag("MISSING_YEAR", Severity.WARNING,
                         f"note {n.note_no} '{n.label}' has no value for {y}; taken as 0", f"note {n.note_no}")
        notes.append(NLine(i, n.note_no, n.note_title, n.section, n.label, printed,
                           {y: (printed[y] if printed[y] is not None else ZERO) * scale for y in years},
                           {y: n.raw.get(y, "") for y in years}, n.bold, n.reference_template))
    return stmt, notes


# --------------------------------------------------------------------------- step 3 and 6
def _effect_kind(values: dict[int, Decimal]) -> Optional[str]:
    first = next((v for v in values.values() if v != 0), None)
    return None if first is None else ("income" if first > 0 else "expense")


def _apply(target, a: Assignment, ctx: RunContext, cfg: EngineConfig, where: str, severity: Severity) -> int:
    """Store the classifier's answer on the line; returns 1 if the answer needs review."""
    tid = a.template_id
    if tid not in PL_TEMPLATES:
        ctx.flag("UNMAPPED_LINE", severity, f"'{target.label}' got no usable template ({tid!r})", where)
        tid = None
    target.template, target.assigned_template = tid, tid
    target.confidence, target.method = a.confidence, a.method.value
    # The D3 node decides what needs review (it sends answers below 0.80 to the catch-all and flags them).
    # A quick-accept "confidence" is a similarity score that already passed its own precision test, so a value
    # below 0.80 there is not a reason to review; for any other method the 0.80 threshold is applied here too.
    low = a.confidence < cfg.confidence_threshold and a.method.value not in ("quick_accept", "approved")
    target.reason, target.needs_review = a.reason, bool(a.needs_review) or low
    if target.needs_review and tid is not None:
        ctx.flag("LOW_CONFIDENCE", Severity.WARNING,
                 f"'{target.label}' -> {tid} with confidence {a.confidence:.2f} ({a.method.value})", where)
    return int(target.needs_review)


def _ask(assigner: Assigner, line_ctx: LineContext, ctx: RunContext, where: str) -> Assignment:
    """Call the classifier; if it raises, flag the line and carry on instead of aborting the whole run."""
    try:
        return assigner(line_ctx)
    except Exception as exc:                                    # noqa: BLE001
        ctx.flag("CLASSIFIER_ERROR", Severity.ERROR,
                 f"the classifier failed on '{line_ctx.label}': {type(exc).__name__}: {str(exc)[:120]}", where)
        return Assignment(template_id=None, confidence=0.0, method=Method.CATCH_ALL, reason="classifier error",
                          needs_review=True)


def _classify_statement(stmt: list[SLine], assigner: Assigner, filing: FilingInput, ctx: RunContext,
                        cfg: EngineConfig) -> int:
    review = 0
    for s in stmt:
        if s.role != Role.LINE:
            continue
        a = _ask(assigner, LineContext(table="PL", label=s.label, company=filing.company or filing.entity,
                                       industry=filing.industry, sign=_effect_kind(s.values)), ctx,
                 f"statement line {s.line_no}")
        review += _apply(s, a, ctx, cfg, f"statement line {s.line_no}", Severity.ERROR)
    return review


def _classify_notes(notes: list[NLine], links, assigner: Assigner, filing: FilingInput, ctx: RunContext,
                    cfg: EngineConfig) -> int:
    review = 0
    parent_of = {id(p): l for l in links for p in l.parts}
    for n in notes:
        if n.role != Role.LINE:                         # totals and reconciliation rows are never mapped
            continue
        link = parent_of.get(id(n))
        if link is not None:
            effect = {y: n.values[y] * link.orientation[y] + ZERO for y in filing.years}
            ctxline = LineContext(table="PL", label=n.label, note_title=n.note_title or None, section=n.section,
                                  parent_label=link.line.label,
                                  parent_template_id=link.line.anchored_to or link.line.template,
                                  sign=_effect_kind(effect), company=filing.company or filing.entity,
                                  industry=filing.industry)
        else:                                           # a leftover: no parent line
            ctxline = LineContext(table="PL", label=n.label, note_title=n.note_title or None, section=n.section,
                                  company=filing.company or filing.entity, industry=filing.industry)
        review += _apply(n, _ask(assigner, ctxline, ctx, n.key), ctx, cfg, n.key, Severity.WARNING)
    return review


# --------------------------------------------------------------------------- step 4
def _anchor(stmt: list[SLine], ctx: RunContext, years: list[int], cfg: EngineConfig) -> None:
    for s in stmt:
        if s.role != Role.LINE or s.template is None:
            continue
        pooled = s.template == "PL_6" and bool(cfg.by_function_line.match(s.label))
        s.anchored_to = POOL if pooled else s.template
        src = s.label + (f" (note {', '.join(s.refs)})" if s.refs else "")
        for y in years:
            ctx.post(Kind.ANCHOR, y, s.values[y], to=s.anchored_to, source=src,
                     reason=f"statement line '{s.label}' -> {s.template}" + (" (by-function: POOL)" if pooled else ""))


# --------------------------------------------------------------------------- output
def _final_values(ctx: RunContext, years: list[int]) -> list[FinalValue]:
    out: list[FinalValue] = []
    for t, name in PL_TEMPLATES.items():
        for y in years:
            b = ctx.buffers[(t, y)]
            terms = [(term.value, term.source) for term in b.terms]
            out.append(FinalValue(t, name, y, b.total, b.state, terms,
                                  b.expression(places=ctx.places) if b.state == State.PRESENTED else ""))
    return out
