"""D5 - redistribution and D6 - leftovers and POOL (design sections 10 and 11).

D5  Every part of a linked block becomes one ledger entry per year:
      CONFIRM  when its template equals the parent's, or when the line is nil
      MOVE     from the parent's template to its own when they differ
    Two rules protect the result. Each note line can be used once (a second use is NOTE_LINE_REUSED,
    error). The sign guard refuses a move whose sign contradicts the template - income must not be
    negative, an expense or tax must not be positive - and keeps the amount in the parent's template
    with a warning (SIGN_GUARD). Sample report: "Interest income 660" inside the finance-costs note
    stays in PL_7 although its label says income.

D6  A leftover is a note line outside the matched block.
      * a statement line already has the leftover's template and is large enough -> MEMO: nothing
        moves, only a CONFIRM is recorded (superannuation 489,732 inside Employee benefits 5,160,436)
      * no owner, by-function statement -> MOVE POOL -> t (carve-out of the "Expenses" line)
      * no owner, exactly one PL_6 line named "Other ..." -> MOVE PL_6 -> t, CATCH_ALL_USED (warning)
      * otherwise the owner line is not in the statement (the assignment's Figure 1 shows an excerpt):
        the amount is ADDED to its own template and flagged LEFTOVER_UNANCHORED. It cannot be
        subtracted from a line that is not there, so the table does not balance by that amount; this is
        an error when the statement has a profit total to balance against and a warning for an excerpt.
        (policy "flag" instead raises LEFTOVER_UNRESOLVED and leaves the amount where it is.)
    Step 9 closes whatever is left in POOL into PL_6, per year (POOL_OVERDRAWN if it went negative).
"""
from __future__ import annotations

from decimal import Decimal

from fsx.engine.ledger import RunContext
from fsx.engine.models import POOL, Kind, Link, NLine, Role, Severity, SLine, display_sign, kind_sign

ZERO = Decimal(0)


def _source(nl: NLine) -> str:
    return f"{nl.label} (note {nl.note_no})"


def _sign_ok(template: str, effect: dict[int, Decimal]) -> bool:
    """Sign guard: income effect >= 0, expense / tax effect <= 0, every year."""
    if display_sign(template) == 1:
        return all(v >= 0 for v in effect.values())
    return all(v <= 0 for v in effect.values())


def redistribute(links: list[Link], ctx: RunContext, years: list[int]) -> None:
    for link in links:
        parent_t = link.line.anchored_to or link.line.template
        for nl in link.parts:
            if nl.used:
                ctx.flag("NOTE_LINE_REUSED", Severity.ERROR,
                         f"note line '{nl.label}' (note {nl.note_no}) is claimed by more than one statement line",
                         nl.key)
                continue
            nl.used = True
            nl.effect = {y: nl.values[y] * link.orientation[y] + ZERO for y in years}   # + ZERO: no negative zero
            t = nl.template
            src = _source(nl)

            if all(v == 0 for v in nl.effect.values()):
                nl.disposition = "confirm_nil"
                _confirm(ctx, years, nl, parent_t, src, "nil line")
            elif t is None or t == parent_t:
                nl.disposition = "confirm"
                _confirm(ctx, years, nl, parent_t, src, "same template as its statement line")
            elif not _sign_ok(t, nl.effect):
                ctx.flag("SIGN_GUARD", Severity.WARNING,
                         f"'{nl.label}' (note {nl.note_no}) looks like {t} but its effect "
                         f"{_fmt_effect(nl.effect)} contradicts the template; kept in {parent_t}", nl.key)
                nl.template, nl.disposition = parent_t, "sign_guard"
                _confirm(ctx, years, nl, parent_t, src, "sign guard: kept in the statement line's template")
            else:
                nl.disposition = "move"
                for y in years:
                    ctx.post(Kind.MOVE, y, nl.effect[y], to=t, frm=parent_t, source=src,
                             reason=f"note line maps to {t}, statement line is {parent_t}")


def _confirm(ctx: RunContext, years: list[int], nl: NLine, template, source: str, reason: str) -> None:
    for y in years:
        ctx.post(Kind.CONFIRM, y, nl.effect.get(y, ZERO), to=template, source=source, reason=reason)


def _fmt_effect(effect: dict[int, Decimal]) -> str:
    return "/".join(f"{v:,}" for v in effect.values())


def resolve_leftovers(notes: list[NLine], statement: list[SLine], ctx: RunContext, years: list[int],
                      tol: Decimal, policy: str, has_profit_total: bool) -> None:
    for nl in notes:
        if nl.role != Role.LINE or nl.used:
            continue
        t = nl.template
        if t is None:
            ctx.flag("NOTE_LINE_UNMAPPED", Severity.WARNING,
                     f"note line '{nl.label}' (note {nl.note_no}) has no template; left out", nl.key)
            continue
        nl.used = True
        nl.effect = {y: kind_sign(t) * nl.values[y] + ZERO for y in years}
        src = _source(nl)

        if all(v == 0 for v in nl.effect.values()):
            nl.disposition = "confirm_nil"
            _confirm(ctx, years, nl, t, src, "nil leftover")
            continue

        owners = sorted((s for s in statement if s.role == Role.LINE and s.template == t),
                        key=lambda s: (bool(s.refs), -sum(abs(v) for v in s.values.values())))
        if owners:
            fit = next((s for s in owners if all(abs(nl.effect[y]) <= abs(s.values[y]) + tol for y in years)), None)
            combined = {y: sum((abs(s.values[y]) for s in owners), ZERO) for y in years}
            if fit is not None:
                nl.disposition = "memo"
                _confirm(ctx, years, nl, t, src, f"memo: inside statement line '{fit.label}'")
            elif len(owners) > 1 and all(abs(nl.effect[y]) <= combined[y] + tol for y in years):
                # an aggregate row (a segment note's "network costs and taxes" covers several statement lines)
                nl.disposition = "memo"
                _confirm(ctx, years, nl, t, src, f"memo: inside the {len(owners)} statement lines mapped to {t}")
            else:
                nl.disposition = "memo_exceeds"
                ctx.flag("MEMO_EXCEEDS_OWNER", Severity.ERROR,
                         f"'{nl.label}' (note {nl.note_no}, {t}) is larger than every statement line with that template",
                         nl.key)
            continue

        if ctx.has_pool():
            nl.disposition = "pool"
            for y in years:
                ctx.post(Kind.MOVE, y, nl.effect[y], to=t, frm=POOL, source=src,
                         reason="carve-out from the by-function expenses line")
            continue

        others = [s for s in statement if s.role == Role.LINE and s.template == "PL_6"
                  and s.label.strip().lower().startswith("other")]
        if len(others) == 1:
            nl.disposition = "catch_all"
            ctx.flag("CATCH_ALL_USED", Severity.WARNING,
                     f"'{nl.label}' (note {nl.note_no}) taken out of '{others[0].label}'", nl.key)
            for y in years:
                ctx.post(Kind.MOVE, y, nl.effect[y], to=t, frm="PL_6", source=src,
                         reason=f"no statement line owns {t}; taken out of '{others[0].label}'")
            continue

        if policy == "add":
            nl.disposition = "add"
            ctx.flag("LEFTOVER_UNANCHORED", Severity.ERROR if has_profit_total else Severity.WARNING,
                     f"'{nl.label}' (note {nl.note_no}) maps to {t} but the statement line it belongs to is not "
                     f"in the statement, so it cannot be subtracted from it; added to {t} unbalanced", nl.key)
            for y in years:
                ctx.post(Kind.ADD, y, nl.effect[y], to=t, source=src,
                         reason="owner line not in the statement; not subtracted from anywhere")
        else:
            nl.disposition = "unresolved"
            ctx.flag("LEFTOVER_UNRESOLVED", Severity.ERROR,
                     f"'{nl.label}' (note {nl.note_no}) maps to {t} but nothing in the statement can give it up; "
                     f"left where it is", nl.key)


def close_pool(ctx: RunContext, years: list[int]) -> None:
    """Master step 9: what is left in POOL goes to PL_6, per year."""
    for y in years:
        buf = ctx.buffers.get((POOL, y))
        if buf is None or not buf.terms:
            continue
        remaining = buf.total                                  # display sign: costs positive
        if remaining < 0:
            ctx.flag("POOL_OVERDRAWN", Severity.ERROR,
                     f"{y}: carve-outs from the by-function expenses line exceed it by {-remaining:,}", f"year {y}")
            continue
        if remaining != 0:
            ctx.post(Kind.POOL_CLOSE, y, -remaining, to="PL_6", frm=POOL, source="remaining by-function expenses",
                     reason="what is left in POOL goes to PL_6")
