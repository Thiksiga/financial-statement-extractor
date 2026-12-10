"""D1 - subtotal detection (design section 6).

A subtotal must never be mapped, otherwise its amount is counted twice. D1 makes one pass over the
statement and combines three kinds of evidence; the arithmetic decides.

  label       "total", "gross profit", "profit/loss before/after/for ...", "comprehensive income"
  arithmetic  the line equals a sum of lines above it IN EVERY YEAR, within the rounding tolerance:
                cumulative  all non-subtotal lines from the top            (needs >= 2 components)
                running     previous subtotal + the lines since it
                block       only the lines since the previous subtotal     (needs >= 2 lines)
                trailing    only the last k lines before it, k >= 2        (extension, see below)

  The trailing rule is an extension found on a real report: "Total expenses excluding depreciation,
  interest and tax" adds up the eleven expense lines but not the revenue line above them, so none of the
  three rules above matches it although it is plainly a subtotal. Like D2, it tries the shortest trailing
  group first.
  layout      bold text or a rule above the line (optional evidence)

  arithmetic  label/layout   decision
  yes         yes            SUBTOTAL
  yes         no             SUBTOTAL + ARITH_ONLY  (warning: possible coincidence)
  no          yes            SUBTOTAL + LABEL_ONLY  (error: lines missing or misread)
  no          no             LINE

Requiring every year to match keeps coincidences out. Every line after the "profit for the year"
subtotal that is not itself a subtotal belongs to other comprehensive income and gets the role OCI, so
it never reaches a PL template.
"""
from __future__ import annotations

import re
from decimal import Decimal
from typing import Optional

from fsx.engine.ledger import RunContext
from fsx.engine.models import Role, Severity, SLine

TOLERANCE = Decimal(1)

SUBTOTAL_LABEL = re.compile(
    r"\btotal\b|\bgross\s+(profit|loss|margin)\b"
    r"|\b(profit|loss|surplus|deficit)\b.*\b(before|after|for the)\b"
    r"|\bcomprehensive\s+(income|loss)\b", re.I)
PROFIT_FOR_YEAR = re.compile(r"\b(profit|loss|surplus|deficit)\b.*\b(for the (year|period)|after\b.*\btax)\b", re.I)
PROFIT_BEFORE_TAX = re.compile(r"\b(profit|loss)\b.*\bbefore\b.*\btax\b", re.I)


def is_profit_for_year(line: SLine) -> bool:
    label = line.label
    return bool(PROFIT_FOR_YEAR.search(label)) and not re.search(r"comprehensive|before", label, re.I)


def is_profit_before_tax(line: SLine) -> bool:
    return bool(PROFIT_BEFORE_TAX.search(line.label))


def _sum(lines: list[SLine], years: list[int]) -> dict[int, Decimal]:
    return {y: sum((l.values[y] for l in lines), Decimal(0)) for y in years}


def _matches(total: dict[int, Decimal], line: SLine, years: list[int], tol: Decimal) -> bool:
    return all(abs(total[y] - line.values[y]) <= tol for y in years)


def detect_subtotals(lines: list[SLine], years: list[int], ctx: RunContext,
                     tol: Decimal = TOLERANCE) -> None:
    """Sets `role` (and `subtotal_basis`) on every statement line; raises flags on the context."""
    components: list[SLine] = []
    since: list[SLine] = []
    last_sub: Optional[SLine] = None
    after_profit = False

    for ln in sorted(lines, key=lambda l: l.line_no):
        if ln.role == Role.HEADING:
            continue
        label_hit = bool(SUBTOTAL_LABEL.search(ln.label))
        layout_hit = ln.bold or ln.rule_above

        basis: Optional[str] = None
        if len(components) >= 2 and _matches(_sum(components, years), ln, years, tol):
            basis = "cumulative"
        elif last_sub is not None and _matches(
                {y: last_sub.values[y] + _sum(since, years)[y] for y in years}, ln, years, tol):
            basis = "running"
        elif len(since) >= 2 and _matches(_sum(since, years), ln, years, tol):
            basis = "block"
        elif any(_matches(_sum(since[-k:], years), ln, years, tol) for k in range(2, len(since))):
            basis = "trailing"

        if basis and (label_hit or layout_hit):
            ln.role, ln.subtotal_basis = Role.SUBTOTAL, basis
        elif basis:
            ln.role, ln.subtotal_basis = Role.SUBTOTAL, basis
            ctx.flag("ARITH_ONLY", Severity.WARNING,
                     f"'{ln.label}' adds up in every year but has no subtotal wording or layout",
                     f"statement line {ln.line_no}")
        elif label_hit:
            ln.role = Role.SUBTOTAL
            ctx.flag("LABEL_ONLY", Severity.ERROR,
                     f"'{ln.label}' looks like a subtotal but the lines above do not add up to it",
                     f"statement line {ln.line_no}")
        else:
            ln.role = Role.LINE

        if ln.role == Role.SUBTOTAL:
            last_sub, since = ln, []
            if is_profit_for_year(ln) and not after_profit:
                after_profit = True                      # everything after this is OCI
        else:
            if after_profit:
                ln.role = Role.OCI                       # never mapped to a PL template
                since.append(ln)                         # but it counts towards "total comprehensive income"
            else:
                components.append(ln)
                since.append(ln)
