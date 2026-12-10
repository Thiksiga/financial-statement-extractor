"""D2 - note blocks and D4 - note linking (design sections 7 and 9).

D2  A total can cover more than one sub-heading, and a note can have unrelated lines before its total.
    When D2 meets a total row it tries the trailing sections from the shortest upwards (the last
    section, then the last two, ...). The first group that adds up in EVERY year becomes the block.
    Lines left before it become blocks without a total. Reconciliation sections (the tax
    reconciliation, "prima facie") are removed first and never mapped.

D4  For each statement line with a note reference, find the part of the note that makes up the line:
      1  a block whose total equals the line in every year            (total_row; block_sum when the
         note printed no total row but the block's lines add up to the line)
      2  a combination of blocks that adds up to the line             (blocks_sum, several notes)
      3  a subset-sum search over the unused note lines, a bitmask-style search capped at 20 lines,
         preferring more lines                                          (subset_sum)
    If nothing matches the line stays anchored as printed, NOTE_LINK_FAILED is raised and the note
    lines go to D6 as leftovers.

    The orientation factor turns printed note values into profit effects:
        o[y] = sign(line[y]) x sign(total[y])      zero -> the other year's sign; all zero -> template default
    Finance costs print as -316,945 on the statement and 316,945 in the note, so o = -1, the printed
    (75,613) becomes +75,613 and 391,898 becomes -391,898.
"""
from __future__ import annotations

import re
from decimal import Decimal
from bisect import bisect_left, bisect_right
from itertools import combinations
from typing import Optional

from fsx.engine.ledger import RunContext
from fsx.engine.models import Block, Link, NLine, Role, Severity, SLine, display_sign, normalise_note_no

TOLERANCE = Decimal(1)
MAX_SUBSET = 20
TOTAL_LABEL = re.compile(r"^\s*(total|sub-?total|net)\b", re.I)
RECONCILIATION = re.compile(r"reconcil|prima facie", re.I)


def sign(x: Decimal) -> int:
    return (x > 0) - (x < 0)


def _near(a: dict[int, Decimal], b: dict[int, Decimal], years: list[int], tol: Decimal) -> bool:
    return all(abs(a[y] - b[y]) <= tol for y in years)


def _near_abs(total: dict[int, Decimal], target: dict[int, Decimal], years: list[int], tol: Decimal) -> bool:
    """Totals match in size whatever their sign: a movement schedule prints a charge as (443.4), a
    summary note prints the same charge as 443.4. The orientation factor restores the sign."""
    return all(abs(abs(total[y]) - abs(target[y])) <= tol for y in years)


# --------------------------------------------------------------------------- D2
class NoteIndex:
    """All notes of a filing; the blocks of each note are worked out once and cached (D2 runs once per note)."""

    def __init__(self, lines: list[NLine], years: list[int], ctx: RunContext, tol: Decimal = TOLERANCE) -> None:
        self.years, self.ctx, self.tol = years, ctx, tol
        self.notes: dict[str, list[NLine]] = {}
        for ln in lines:
            self.notes.setdefault(ln.note_no, []).append(ln)
        self._blocks: dict[str, list[Block]] = {}

    def find(self, ref: str) -> Optional[str]:
        """'3' -> '3';  '7(a)' -> '7(a)' if such a note exists, else '7';  'b.1' finds 'B.1'."""
        by_norm = {normalise_note_no(k): k for k in self.notes}
        ref = normalise_note_no(ref)
        if ref in by_norm:
            return by_norm[ref]
        base = re.sub(r"\(.*\)$", "", ref)
        return by_norm.get(base)

    def blocks(self, note_no: str) -> list[Block]:
        if note_no not in self._blocks:
            self._blocks[note_no] = self._build(note_no, self.notes[note_no])
        return self._blocks[note_no]

    # -- the D2 flow --------------------------------------------------------------------
    def _build(self, note_no: str, lines: list[NLine]) -> list[Block]:
        for ln in lines:                                     # drop reconciliation sections first
            if RECONCILIATION.search(ln.section or "") or RECONCILIATION.search(ln.label):
                ln.role = Role.RECONCILIATION
        pending: list[NLine] = []
        blocks: list[Block] = []

        for ln in lines:
            if ln.role == Role.RECONCILIATION:
                continue
            label_hit = bool(TOTAL_LABEL.match(ln.label)) or ln.bold
            groups = _by_section(pending)
            match: Optional[list[NLine]] = None
            for k in range(1, len(groups) + 1):              # shortest trailing group first
                group = [p for _, g in groups[-k:] for p in g]
                if (len(group) >= 2 or label_hit) and _sums_to(group, ln, self.years, self.tol):
                    match = group
                    break
            nested = None
            if match is None:
                nested = self._nested_total(blocks, pending, ln)
                if nested is None and not pending:
                    derived = self._derived_total(blocks, ln)
                    if derived:                              # e.g. Net finance costs = finance costs - finance income
                        ln.role = Role.TOTAL
                        continue
            if nested is not None:
                ln.role = Role.TOTAL
                if not label_hit:
                    self.ctx.flag("ARITH_ONLY", Severity.WARNING,
                                  f"note {note_no}: '{ln.label}' adds up but has no total wording", ln.key)
                inner, lines = nested
                blocks.append(Block(note_no, lines, ln))     # the inner blocks stay available for linking
                pending = []
            elif match is not None:
                ln.role = Role.TOTAL
                if not label_hit:
                    self.ctx.flag("ARITH_ONLY", Severity.WARNING,
                                  f"note {note_no}: '{ln.label}' adds up but has no total wording", ln.key)
                before = [p for p in pending if p not in match]
                blocks += _sections_to_blocks(note_no, before)
                blocks.append(Block(note_no, match, ln))
                pending = []
            elif label_hit and pending and TOTAL_LABEL.match(ln.label):
                ln.role = Role.TOTAL
                self.ctx.flag("NOTE_TOTAL_MISMATCH", Severity.WARNING,
                              f"note {note_no}: '{ln.label}' is labelled a total but the lines above do not add up to it",
                              ln.key)
                blocks.append(Block(note_no, list(pending), ln))
                pending = []
            else:
                ln.role = Role.LINE
                pending.append(ln)
        blocks += _sections_to_blocks(note_no, pending)      # one block per section, no total
        return blocks

    # -- extensions found on a real report (design section 7 has no rule for these) -----------------
    def _nested_total(self, blocks: list[Block], pending: list[NLine], ln: NLine):
        """A total that adds an earlier total to the lines after it: "Total revenue" = "Revenue from contracts
        with customers" (a total) + operating lease income + grants.  Returns (inner blocks, all lines) or None."""
        done = [b for b in blocks if b.total is not None][-4:]
        groups = _by_section(pending)
        for m in (1, 2):
            for used in combinations(done, m):                 # earlier totals need not be the most recent ones:
                for j in range(1, len(groups) + 1):            # "profit from operating activity" = EBITDA + D&A,
                    tail = [p for _, g in groups[len(groups) - j:] for p in g]   # skipping the EBITDAaL row
                    if all(abs(sum((b.total_values(self.years)[y] for b in used), Decimal(0))
                               + sum((p.values[y] for p in tail), Decimal(0)) - ln.values[y]) <= self.tol
                           for y in self.years):
                        return list(used), [p for b in used for p in b.parts] + tail
        return None

    def _derived_total(self, blocks: list[Block], ln: NLine) -> bool:
        """A total that is a sum or difference of earlier totals: "Net finance costs" = total finance costs
        minus total finance income. Nothing new is mapped; the row is only recognised as a total."""
        done = [b for b in blocks if b.total is not None][-4:]
        if len(done) < 2:
            return False
        from itertools import product
        for signs in product((1, -1, 0), repeat=len(done)):
            used = [(s, b) for s, b in zip(signs, done) if s]
            if len(used) < 2:
                continue
            if all(abs(sum((s * b.total_values(self.years)[y] for s, b in used), Decimal(0)) - ln.values[y]) <= self.tol
                   for y in self.years):
                return True
        return False


def _by_section(lines: list[NLine]) -> list[tuple[Optional[str], list[NLine]]]:
    groups: list[tuple[Optional[str], list[NLine]]] = []
    for ln in lines:
        if groups and groups[-1][0] == ln.section:
            groups[-1][1].append(ln)
        else:
            groups.append((ln.section, [ln]))
    return groups


def _sections_to_blocks(note_no: str, lines: list[NLine]) -> list[Block]:
    return [Block(note_no, g) for _, g in _by_section(lines)]


def _sums_to(group: list[NLine], total: NLine, years: list[int], tol: Decimal) -> bool:
    return all(abs(sum((p.values[y] for p in group), Decimal(0)) - total.values[y]) <= tol for y in years)


# --------------------------------------------------------------------------- D4
def link_notes(lines: list[SLine], index: NoteIndex, years: list[int], ctx: RunContext,
               tol: Decimal = TOLERANCE) -> list[Link]:
    links: list[Link] = []
    for ln in sorted(lines, key=lambda l: l.line_no):
        if ln.role != Role.LINE or not ln.refs:
            continue
        note_nos: list[str] = []
        for ref in ln.refs:
            found = index.find(ref)
            if found and found not in note_nos:
                note_nos.append(found)
        if not note_nos:
            ctx.flag("NOTE_NOT_FOUND", Severity.WARNING,          # EX-14 / E2E-06: the run completes as needs_review
                     f"'{ln.label}' refers to note {', '.join(ln.refs)} which was not extracted",
                     f"statement line {ln.line_no}")
            continue                                         # the line stays anchored as printed
        if ln.is_nil:
            continue                                         # nothing to link

        target = {y: abs(ln.values[y]) for y in years}
        blocks = [b for n in note_nos for b in index.blocks(n)]

        parts, how, total = _match_block(blocks, target, years, tol)
        if parts is None:
            parts, how, total = _match_block_combination(blocks, target, years, tol)
        if parts is None:
            parts, how, total = _match_subset(blocks, target, years, tol, ctx, ln)
        if parts is None:
            ctx.flag("NOTE_LINK_FAILED", Severity.WARNING,
                     f"no part of note {', '.join(note_nos)} adds up to '{ln.label}'; its note lines become leftovers",
                     f"statement line {ln.line_no}")
            continue

        for p in parts:
            p.linked_to = ln.line_no
        links.append(Link(ln, parts, how, total, orientation(ln, total, years), note_nos))
    return links


def orientation(line: SLine, total: dict[int, Decimal], years: list[int]) -> dict[int, int]:
    """o[y] = sign(line[y]) x sign(total[y]); zero -> the other year's sign; all zero -> template default."""
    o: dict[int, Optional[int]] = {}
    for y in years:
        s = sign(line.values[y]) * sign(total[y])
        o[y] = s or None
    known = [v for v in o.values() if v]
    fallback = known[0] if known else (display_sign(line.template) if line.template else -1)
    return {y: (o[y] or fallback) for y in years}


def _match_block(blocks: list[Block], target: dict[int, Decimal], years: list[int], tol: Decimal):
    """1. a block whose total equals the line in every year; prefer one that is not linked yet."""
    hits = [b for b in blocks if _near_abs(b.total_values(years), target, years, tol)]
    if not hits:
        return None, "", {}
    best = next((b for b in hits if all(p.linked_to is None for p in b.parts)), hits[0])
    return list(best.parts), ("total_row" if best.total is not None else "block_sum"), best.total_values(years)


def _match_block_combination(blocks: list[Block], target: dict[int, Decimal], years: list[int], tol: Decimal):
    """2. several blocks (for example one per referenced note) that together make up the line."""
    free = [b for b in blocks if all(p.linked_to is None for p in b.parts)][:16]
    for size in range(2, len(free) + 1):
        for combo in combinations(free, size):
            total = {y: sum((b.total_values(years)[y] for b in combo), Decimal(0)) for y in years}
            if _near_abs(total, target, years, tol):
                return [p for b in combo for p in b.parts], "blocks_sum", total
    return None, "", {}


def _match_subset(blocks: list[Block], target: dict[int, Decimal], years: list[int], tol: Decimal,
                  ctx: RunContext, line: SLine):
    """3. subset-sum over the unused note lines (n <= 20); prefers more lines.

    Meet in the middle: the lines are split in two halves, every subset sum of each half is listed (2^10 each
    at n = 20) and matched with a sorted search, instead of trying all 2^20 subsets. Same answer as the
    exhaustive search: the largest matching subset, and among equals the lexicographically first."""
    cand = [p for b in blocks for p in b.parts if p.linked_to is None]
    if len(cand) > MAX_SUBSET:
        ctx.flag("NOTE_TOO_LARGE", Severity.ERROR,
                 f"{len(cand)} unused lines in the note(s) of '{line.label}': subset-sum is capped at {MAX_SUBSET}",
                 f"statement line {line.line_no}")
        return None, "", {}
    n = len(cand)
    if n == 0:
        return None, "", {}
    y0 = years[0]
    half = n // 2

    def sums(lo: int, hi: int) -> list[tuple[Decimal, int]]:
        out = [(Decimal(0), 0)]
        for i in range(lo, hi):
            v = cand[i].values[y0]
            out += [(s + v, m | (1 << i)) for s, m in out]
        return out

    left, right = sums(0, half), sorted(sums(half, n), key=lambda t: t[0])
    rsums = [t[0] for t in right]
    best: Optional[tuple[int, tuple[int, ...], int]] = None
    for goal in {target[y0], -target[y0]}:                   # a schedule may print the charge as (443.4)
        for ls, lm in left:
            lo, hi = bisect_left(rsums, goal - ls - tol), bisect_right(rsums, goal - ls + tol)
            for rs, rm in right[lo:hi]:
                mask = lm | rm
                if mask == 0:
                    continue
                idx = tuple(i for i in range(n) if mask >> i & 1)
                total = {y: sum((cand[i].values[y] for i in idx), Decimal(0)) for y in years}
                if _near_abs(total, target, years, tol):
                    key = (len(idx), tuple(-i for i in idx))          # more lines first, then lexicographic
                    if best is None or key > (best[0], tuple(-i for i in best[1])):
                        best = (len(idx), idx, mask)
    if best is None:
        return None, "", {}
    parts = [cand[i] for i in best[1]]
    return parts, "subset_sum", {y: sum((p.values[y] for p in parts), Decimal(0)) for y in years}
