"""D8 - checks and status (design section 13).

  C1 balance     the templates add up to the profit for the year, every year (+-1)
  C2 before tax  the templates without PL_8 add up to the profit before tax (+-1)
  C3 conserved   the buffers equal the anchors (plus unanchored additions), exactly
  C4 replay      the ledger replays into fresh buffers to the same terms
  C5 signs       no template shows a negative value (PL_6 and PL_8 are warnings only: a recovery in other
                 expenses, and an income tax BENEFIT, are legitimate)
  C6 note ties   each linked note block adds up to its statement line (+-1)
  C7 review      assignments below 0.80 confidence

Status: failed_checks if an error-level check fails or an error flag exists; needs_review if C7 fails
or any flag (warning) exists; otherwise ok. Every status is written so a reviewer can see failed runs.
"""
from __future__ import annotations

from decimal import Decimal

from fsx.engine.ledger import RunContext
from fsx.engine.models import POOL, Check, Kind, Link, Role, Severity, SLine, Status
from fsx.engine.subtotals import is_profit_before_tax, is_profit_for_year

ZERO = Decimal(0)


def _find(lines: list[SLine], pred) -> SLine | None:
    return next((l for l in lines if l.role == Role.SUBTOTAL and pred(l)), None)


def run_checks(ctx: RunContext, statement: list[SLine], links: list[Link], years: list[int],
               review_count: int, tol: Decimal) -> list[Check]:
    checks: list[Check] = []

    # C1 / C2: against the reported profit
    pfy = _find(statement, is_profit_for_year)
    pbt = _find(statement, is_profit_before_tax)
    checks.append(_balance("C1", "templates add up to the profit for the year", ctx, pfy, years, tol, ()))
    checks.append(_balance("C2", "templates without tax add up to the profit before tax", ctx, pbt, years, tol,
                           ("PL_8",)))

    # C3: buffers = anchors (+ unanchored additions)
    per_year = {}
    for y in years:
        expected = sum((e.amount for e in ctx.ledger if e.year == y and e.kind in (Kind.ANCHOR, Kind.ADD)), ZERO)
        per_year[y] = ctx.effect_total(year=y) == expected
    checks.append(Check("C3", "buffers equal the anchors", Severity.ERROR, all(per_year.values()),
                        detail="" if all(per_year.values()) else
                        "; ".join(f"{y}: buffers {ctx.effect_total(year=y):,} vs anchors "
                                  f"{sum((e.amount for e in ctx.ledger if e.year == y and e.kind in (Kind.ANCHOR, Kind.ADD)), ZERO):,}"
                                  for y in years if not per_year[y]),
                        per_year=per_year))

    # C4: replay
    same = ctx.same_as(ctx.replay())
    checks.append(Check("C4", "ledger replays to the live buffers", Severity.ERROR, same,
                        detail="" if same else "replayed terms differ from the live buffers"))

    # C5: signs
    negatives, pl6 = [], []
    for (t, y), b in ctx.buffers.items():
        if t == POOL or not b.terms or b.total >= 0:
            continue
        (pl6 if t in ("PL_6", "PL_8") else negatives).append(f"{t} {y}: {b.total:,}")
    per_year = {y: not any(f" {y}:" in n for n in negatives) for y in years}
    checks.append(Check("C5", "no template shows a negative value", Severity.ERROR, not negatives,
                        detail="; ".join(negatives + [f"(warning) {x}" for x in pl6]), per_year=per_year))
    if pl6:
        ctx.flag("NEGATIVE_PL6_PL8", Severity.WARNING,
                 "negative value in an expense template that can legitimately be negative: " + "; ".join(pl6))

    # C6: note ties
    bad, per_year = [], {y: True for y in years}
    for l in links:
        for y in years:
            got = sum((p.values[y] * l.orientation[y] for p in l.parts), ZERO)
            if abs(got - l.line.values[y]) > tol:
                bad.append(f"'{l.line.label}' {y}: note parts {got:,} vs line {l.line.values[y]:,}")
                per_year[y] = False
    checks.append(Check("C6", "linked note blocks tie to their statement lines", Severity.ERROR, not bad,
                        applicable=bool(links), detail="; ".join(bad), per_year=per_year))

    # C7: review
    checks.append(Check("C7", "assignments with confidence of at least 0.80", Severity.WARNING, review_count == 0,
                        detail=f"{review_count} assignment(s) need review" if review_count else ""))
    return checks


def _balance(cid: str, name: str, ctx: RunContext, target: SLine | None, years: list[int], tol: Decimal,
             exclude: tuple[str, ...]) -> Check:
    if target is None:
        return Check(cid, name, Severity.ERROR, True, applicable=False,
                     detail="no matching subtotal on the statement (excerpt): nothing to balance against")
    per_year, notes = {}, []
    for y in years:
        got = ctx.effect_total(exclude=exclude, year=y)
        per_year[y] = abs(got - target.values[y]) <= tol
        if not per_year[y]:
            notes.append(f"{y}: templates {got:,} vs '{target.label}' {target.values[y]:,}")
    return Check(cid, name, Severity.ERROR, all(per_year.values()), detail="; ".join(notes), per_year=per_year)


def decide_status(checks: list[Check], ctx: RunContext) -> Status:
    if any(c.applicable and not c.passed and c.severity == Severity.ERROR for c in checks) \
            or any(f.severity == Severity.ERROR for f in ctx.flags):
        return Status.FAILED_CHECKS
    if any(c.applicable and not c.passed for c in checks) or ctx.flags:
        return Status.NEEDS_REVIEW
    return Status.OK
