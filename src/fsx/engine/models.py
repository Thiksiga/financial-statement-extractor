"""Data models for the P&L calculation engine (solution document D0 output -> master flow -> final table).

Input  : FilingInput - statement lines and note lines exactly as printed (what D0 line building produces)
Working: SLine / NLine - mutable copies the engine annotates (role, template, link, used)
Output : RunResult   - final values with calculation expressions, ledger, checks, flags and status

Sign convention (design section 5): every amount inside the engine is a PROFIT EFFECT - income is
positive, expense is negative. Statement values are taken as printed (the statement already prints by
profit effect). Note values are printed as magnitudes, so D4 turns them into profit effects with the
orientation factor. Only when a value is shown in the output table is it multiplied by the template's
display sign, so costs appear as positive numbers.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

# --------------------------------------------------------------------------- catalogue
PL_TEMPLATES: dict[str, str] = {
    "PL_1": "Total Sales",
    "PL_2": "Cost of Sales",
    "PL_3": "Wages and Salaries",
    "PL_4": "Raw Material not in Cost of Sales",
    "PL_5": "Depreciation",
    "PL_6": "Other Expenses",
    "PL_7": "Interest on Borrowings",
    "PL_8": "Income Tax",
}
INCOME_TEMPLATES = {"PL_1"}                          # everything else is an expense (tax included)
POOL = "POOL"                                        # working bucket for by-function statements


def display_sign(template: str) -> int:
    """+1 for income, -1 for expense, so costs are shown as positive numbers."""
    return 1 if template in INCOME_TEMPLATES else -1


def kind_sign(template: str) -> int:
    """Profit-effect sign of a printed (magnitude) value in this template: income +, expense -."""
    return display_sign(template)


# --------------------------------------------------------------------------- enums
class Role(str, Enum):
    LINE = "line"
    SUBTOTAL = "subtotal"
    OCI = "oci"
    HEADING = "heading"              # a label with no numbers; never mapped
    TOTAL = "total"                  # a note total row
    RECONCILIATION = "reconciliation"


class Severity(str, Enum):
    WARNING = "warning"
    ERROR = "error"


class Kind(str, Enum):
    ANCHOR = "anchor"
    MOVE = "move"
    CONFIRM = "confirm"
    POOL_CLOSE = "pool_close"
    ADD = "add"                      # unanchored addition (owner line not in the statement), see D6


class State(str, Enum):
    PRESENTED = "presented"
    NIL = "nil"
    NOT_PRESENTED = "not_presented"


class Status(str, Enum):
    OK = "ok"
    NEEDS_REVIEW = "needs_review"
    FAILED_CHECKS = "failed_checks"


# --------------------------------------------------------------------------- input models
class StatementLineIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    line_no: Optional[int] = None
    label: str
    notes_raw: Optional[str] = None                  # as printed, e.g. "3" or "3, 4"
    values: dict[int, Optional[Decimal]]             # year -> value as printed; None = missing
    raw: dict[int, str] = Field(default_factory=dict)  # printed text, e.g. "(26,232,209)" or "-"
    bold: bool = False
    rule_above: bool = False
    reference_template: Optional[str] = None         # gold label (tests / ReferenceAssigner only)


class NoteLineIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    note_no: str
    note_title: str = ""
    section: Optional[str] = None
    label: str
    values: dict[int, Optional[Decimal]]
    raw: dict[int, str] = Field(default_factory=dict)
    bold: bool = False
    reference_template: Optional[str] = None


class FilingInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entity: str = ""
    statement_name: str = ""
    period_end: str = ""
    years: list[int]
    currency: str = "AUD"
    rounding: str = "No rounding"
    scale: int = 1                                   # 1 or 1000 ($'000); applied in master step 1
    company: str = ""
    industry: str = ""
    statement_lines: list[StatementLineIn]
    note_lines: list[NoteLineIn] = Field(default_factory=list)


# --------------------------------------------------------------------------- working objects
_REF = re.compile(r"(?:notes?\s*)?((?:[A-Za-z]{1,2}\.)?\d+)\s*(\([A-Za-z]{1,3}\))?", re.I)


def normalise_note_no(note_no: str) -> str:
    """'b.1' -> 'B.1';  ' 7 (a) ' -> '7(a)';  'Note C.2' -> 'C.2'."""
    text = re.sub(r"^\s*notes?\s+", "", note_no, flags=re.I)
    text = re.sub(r"\s+", "", text)
    m = re.fullmatch(r"([A-Za-z]{1,2})\.(\d+)(\([A-Za-z]{1,3}\))?", text)
    if m:
        return f"{m.group(1).upper()}.{m.group(2)}{m.group(3) or ''}"
    return text


def parse_note_refs(raw: Optional[str]) -> list[str]:
    """Note references as printed in the Notes column.

    '3' -> ['3'];  '3, 4' -> ['3','4'];  '3(a)' -> ['3(a)'];  '3-5' -> ['3','4','5'];
    'B.1, B.2' -> ['B.1','B.2'] (alphanumeric numbering, common in larger reports);  '-' or '' -> []."""
    if not raw:
        return []
    text = raw.strip()
    if text in ("-", "\u2013", "\u2014"):
        return []
    refs: list[str] = []
    for part in re.split(r"[,&;]|\band\b", text):
        part = part.strip()
        if not part:
            continue
        m = re.fullmatch(r"(\d+)\s*[-\u2013]\s*(\d+)", part)
        if m and int(m.group(1)) < int(m.group(2)) <= int(m.group(1)) + 20:
            refs += [str(n) for n in range(int(m.group(1)), int(m.group(2)) + 1)]
            continue
        m = _REF.fullmatch(part)
        if m:
            refs.append(normalise_note_no(m.group(1) + (m.group(2) or "")))
    return refs


@dataclass(eq=False)
class SLine:
    """A statement line being processed."""
    line_no: int
    label: str
    refs: list[str]
    printed: dict[int, Optional[Decimal]]
    values: dict[int, Decimal]                       # after step 1: scaled, missing -> 0
    raw: dict[int, str]
    bold: bool = False
    rule_above: bool = False
    reference_template: Optional[str] = None
    role: Role = Role.LINE
    template: Optional[str] = None
    assigned_template: Optional[str] = None          # the classifier's raw answer (`template` can be changed later)
    confidence: Optional[float] = None
    method: Optional[str] = None
    reason: str = ""
    needs_review: bool = False
    anchored_to: Optional[str] = None                # template or POOL the value was anchored in
    subtotal_basis: Optional[str] = None             # cumulative / running / block (D1)

    @property
    def is_nil(self) -> bool:
        return all(v == 0 for v in self.values.values())


@dataclass(eq=False)
class NLine:
    """A note line being processed."""
    uid: int
    note_no: str
    note_title: str
    section: Optional[str]
    label: str
    printed: dict[int, Optional[Decimal]]
    values: dict[int, Decimal]
    raw: dict[int, str]
    bold: bool = False
    reference_template: Optional[str] = None
    role: Role = Role.LINE
    template: Optional[str] = None                   # after the sign guard: kept in the parent's template if refused
    assigned_template: Optional[str] = None          # the classifier's raw answer, before the sign guard
    confidence: Optional[float] = None
    method: Optional[str] = None
    reason: str = ""
    needs_review: bool = False
    used: bool = False                               # taken by D5 or D6 (a line may be used only once)
    linked_to: Optional[int] = None                  # statement line_no this part was linked to (D4)
    effect: dict[int, Decimal] = field(default_factory=dict)   # profit effect after orientation
    disposition: str = ""                            # confirm / move / memo / pool / catch_all / add / ...

    @property
    def key(self) -> str:
        return f"{self.note_no}:{self.uid}"


@dataclass
class Block:
    """A group of note lines that make up one amount, with its total row if the note printed one (D2)."""
    note_no: str
    parts: list[NLine]
    total: Optional[NLine] = None

    def total_values(self, years: list[int]) -> dict[int, Decimal]:
        if self.total is not None:
            return dict(self.total.values)
        return {y: sum((p.values[y] for p in self.parts), Decimal(0)) for y in years}


@dataclass
class Link:
    """A statement line linked to the part of a note that makes it up (D4)."""
    line: SLine
    parts: list[NLine]
    how: str                                         # total_row / blocks_sum / subset_sum
    total: dict[int, Decimal]
    orientation: dict[int, int]
    note_nos: list[str]


@dataclass
class Flag:
    code: str
    severity: Severity
    message: str
    where: str = ""

    def to_dict(self) -> dict:
        return {"code": self.code, "severity": self.severity.value, "message": self.message, "where": self.where}


@dataclass
class Entry:
    """One ledger entry (D7). `amount` is a profit effect: income +, expense -."""
    seq: int
    kind: Kind
    year: int
    amount: Decimal
    to: Optional[str] = None
    frm: Optional[str] = None
    source: str = ""
    reason: str = ""

    def to_dict(self) -> dict:
        return {"seq": self.seq, "kind": self.kind.value, "year": self.year, "amount": str(self.amount),
                "to": self.to, "from": self.frm, "source": self.source, "reason": self.reason}


@dataclass
class Check:
    id: str
    name: str
    severity: Severity
    passed: bool
    applicable: bool = True
    detail: str = ""
    per_year: dict[int, bool] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "severity": self.severity.value, "passed": self.passed,
                "applicable": self.applicable, "detail": self.detail,
                "per_year": {str(y): ok for y, ok in self.per_year.items()}}


@dataclass
class FinalValue:
    template_id: str
    template_name: str
    year: int
    total: Decimal
    state: State
    terms: list[tuple[Decimal, str]]                 # (display value, source text)
    expression: str = ""

    def to_dict(self) -> dict:
        return {"template_id": self.template_id, "template_name": self.template_name, "year": self.year,
                "total": str(self.total), "state": self.state.value, "expression": self.expression,
                "terms": [{"value": str(v), "source": s} for v, s in self.terms]}


@dataclass
class RunResult:
    entity: str
    years: list[int]
    currency: str
    scale: int
    status: Status
    final_values: list[FinalValue]
    checks: list[Check]
    flags: list[Flag]
    ledger: list[Entry]
    statement_lines: list[SLine]
    note_lines: list[NLine]
    links: list[Link]
    review_count: int = 0
    places: Optional[int] = None                     # decimals the report prints
    tolerance: Decimal = Decimal(1)                  # rounding tolerance used, in the report's currency units

    def value(self, template: str, year: int) -> FinalValue:
        return next(f for f in self.final_values if f.template_id == template and f.year == year)

    def check(self, check_id: str) -> Check:
        return next(c for c in self.checks if c.id == check_id)

    def flag_codes(self) -> list[str]:
        return [f.code for f in self.flags]

    def to_dict(self) -> dict:
        return {
            "entity": self.entity, "years": self.years, "currency": self.currency, "scale": self.scale,
            "status": self.status.value, "review_count": self.review_count, "places": self.places,
            "tolerance": str(self.tolerance),
            "final_values": [f.to_dict() for f in self.final_values],
            "checks": [c.to_dict() for c in self.checks],
            "flags": [f.to_dict() for f in self.flags],
            "ledger": [e.to_dict() for e in self.ledger],
            "statement_lines": [{
                "line_no": s.line_no, "label": s.label, "refs": s.refs, "role": s.role.value,
                "template": s.template, "confidence": s.confidence, "method": s.method,
                "values": {str(y): str(v) for y, v in s.values.items()}, "raw": {str(y): t for y, t in s.raw.items()},
                "subtotal_basis": s.subtotal_basis} for s in self.statement_lines],
            "note_lines": [{
                "note_no": n.note_no, "note_title": n.note_title, "section": n.section, "label": n.label,
                "role": n.role.value, "template": n.template, "linked_to": n.linked_to,
                "disposition": n.disposition, "values": {str(y): str(v) for y, v in n.values.items()},
                "effect": {str(y): str(v) for y, v in n.effect.items()}} for n in self.note_lines],
            "links": [{"statement_line": l.line.label, "how": l.how, "notes": l.note_nos,
                       "orientation": {str(y): o for y, o in l.orientation.items()},
                       "parts": [p.label for p in l.parts]} for l in self.links],
        }
