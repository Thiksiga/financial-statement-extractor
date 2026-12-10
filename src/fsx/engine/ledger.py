"""D7 - ledger and buffers.

Buffers are never edited directly. Every change is a ledger entry posted with `RunContext.post()`, and
posting projects the entry onto the buffers at once:

  anchor      + value to the statement line's template
  move        + amount to the new template, - amount from the source (zero-sum in profit effect)
  confirm     no buffer change; records that a note line agrees with, or sits inside, a line
  pool_close  what is left in POOL -> PL_6
  add         + amount to a template with no source (an owner line that is not in the statement)

Each buffer holds the terms that add up to its total, and the terms ARE the calculation expression the
assignment asks for ("show the calculation, not the total"). The ledger can be replayed into fresh
buffers (check C4) and every number traces back to a source line and a reason.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Optional

from fsx.engine.models import (PL_TEMPLATES, POOL, Entry, Flag, Kind, Severity, State, display_sign)

ZERO = Decimal(0)


def fmt(value: Decimal, minus: str = "-", places: Optional[int] = None) -> str:
    """38403987 -> '38,403,987'; negatives use `minus` ('-' or the Unicode minus).

    `places` fixes the number of decimals the report prints (1 for $M with one decimal: 2290.5 -> '2,290.5',
    37 -> '37.0'); None shows integers as integers and other values as they are."""
    if places is not None:
        q = value.quantize(Decimal(1).scaleb(-places))
        text = f"{abs(q):,.{places}f}"
    else:
        q = value.quantize(Decimal(1)) if value == value.to_integral_value() else value.normalize()
        text = f"{abs(q):,}"
    return (minus + text) if value < 0 else text


def expression(terms: list[Decimal], minus: str = "-", magnitudes: bool = False,
               places: Optional[int] = None) -> str:
    """Terms joined with + and -, e.g. [-43273, 2930489, -13276] -> '-43,273 + 2,930,489 - 13,276'.

    Zero terms are left out. `magnitudes=True` shows every term as printed without its sign
    (the assignment's own presentation: '43,273 + 2,930,489 + 13,276')."""
    shown = [t for t in terms if t != 0]
    if not shown:
        return "0"
    if magnitudes:
        return " + ".join(fmt(abs(t), minus, places) for t in shown)
    out = fmt(shown[0], minus, places)
    for t in shown[1:]:
        out += f" {'-' if t < 0 else '+'} {fmt(abs(t), minus, places)}"
    return out


@dataclass
class Term:
    value: Decimal                  # in display sign (costs positive)
    seq: int                        # ledger entry that produced it
    source: str = ""


@dataclass
class Buffer:
    template: str
    year: int
    terms: list[Term] = field(default_factory=list)

    @property
    def total(self) -> Decimal:
        return sum((t.value for t in self.terms), ZERO)

    @property
    def effect(self) -> Decimal:
        """Profit effect of the buffer (income +, expense -)."""
        return self.total * display_sign(self.template)

    @property
    def state(self) -> State:
        if not self.terms:
            return State.NOT_PRESENTED
        return State.NIL if all(t.value == 0 for t in self.terms) else State.PRESENTED

    def expression(self, minus: str = "-", magnitudes: bool = False, places: Optional[int] = None) -> str:
        return expression([t.value for t in self.terms], minus, magnitudes, places)


class RunContext:
    """One filing in memory: buffers for every template x year, the ledger and the flags."""

    def __init__(self, years: list[int], templates: Optional[dict[str, str]] = None) -> None:
        self.years = list(years)
        self.templates = dict(templates or PL_TEMPLATES)
        self.ledger: list[Entry] = []
        self.flags: list[Flag] = []
        self.places: Optional[int] = None                   # decimals the report prints (set by the pipeline)
        # master step 0: the full empty output table, so "not presented" can be told from "nil"
        self.buffers: dict[tuple[str, int], Buffer] = {
            (t, y): Buffer(t, y) for t in self.templates for y in self.years}

    # -- buffers -----------------------------------------------------------------------
    def buffer(self, template: str, year: int) -> Buffer:
        key = (template, year)
        if key not in self.buffers:
            if template != POOL:
                raise KeyError(f"unknown template {template!r}")
            self.buffers[key] = Buffer(POOL, year)           # the only buffer created on first use
        return self.buffers[key]

    def has_pool(self) -> bool:
        return any(t == POOL and b.terms for (t, _), b in self.buffers.items())

    # -- flags -------------------------------------------------------------------------
    def flag(self, code: str, severity: Severity, message: str, where: str = "") -> None:
        self.flags.append(Flag(code, severity, message, where))

    # -- the only way to change a buffer -----------------------------------------------
    def post(self, kind: Kind, year: int, amount: Decimal, to: Optional[str] = None,
             frm: Optional[str] = None, source: str = "", reason: str = "") -> Entry:
        entry = Entry(len(self.ledger) + 1, kind, year, Decimal(amount), to, frm, source, reason)
        self.ledger.append(entry)
        self._project(entry)
        return entry

    def _project(self, e: Entry) -> None:
        if e.kind == Kind.CONFIRM:
            return                                           # audit trail only
        if e.to:
            self.buffer(e.to, e.year).terms.append(Term(e.amount * display_sign(e.to), e.seq, e.source))
        if e.frm:
            self.buffer(e.frm, e.year).terms.append(Term(-e.amount * display_sign(e.frm), e.seq, e.source))

    # -- replay (check C4) -------------------------------------------------------------
    def replay(self) -> "RunContext":
        """A fresh context with every ledger entry applied again; totals must equal the live buffers."""
        fresh = RunContext(self.years, self.templates)
        for e in self.ledger:
            fresh.post(e.kind, e.year, e.amount, e.to, e.frm, e.source, e.reason)
        return fresh

    def same_as(self, other: "RunContext") -> bool:
        keys = set(self.buffers) | set(other.buffers)
        for k in keys:
            a, b = self.buffers.get(k), other.buffers.get(k)
            ta = [t.value for t in a.terms] if a else []
            tb = [t.value for t in b.terms] if b else []
            if ta != tb:
                return False
        return True

    def effect_total(self, exclude: tuple[str, ...] = (), year: Optional[int] = None) -> Decimal:
        return sum((b.effect for (t, y), b in self.buffers.items()
                    if t not in exclude and (year is None or y == year)), ZERO)
