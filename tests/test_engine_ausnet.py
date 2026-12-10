"""Tests on a real report (AusNet Pty Ltd, 31 December 2024) and the edge cases it exposed.

Sections
  1. The sample database   - built by hand from the report; cross-foot checks; exact round trip to JSON
  2. The report, gold labels - the whole calculation: table, checks, flags, subtotals, links, note behaviour
  3. Rules added for this report - alphanumeric note refs, trailing subtotals, nested and derived note totals,
                              sign-agnostic matching, unit-aware tolerance, decimals, combined memo, POOL trigger
  4. Subset search         - the fast search agrees with brute force on random cases; speed
  5. Edge cases            - one year, no notes, zeros, duplicates, order, exact decimals, huge numbers,
                              failing classifier, scale, headings

Run:  python -m pytest tests/test_engine_ausnet.py -v
"""
from __future__ import annotations

import json
import random
import sqlite3
import sys
import time
from decimal import Decimal
from itertools import combinations
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "scripts", ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from build_ausnet_db import NOTES, STATEMENT, build, export_json                              # noqa: E402
from engine import EngineConfig, FilingInput, MappingAssigner, ReferenceAssigner, Status, run_filing  # noqa: E402
from engine.ledger import RunContext, expression, fmt                                          # noqa: E402
from engine.models import (Block, Kind, NLine, NoteLineIn, Role, Severity, State, StatementLineIn,   # noqa: E402
                           normalise_note_no, parse_note_refs)
from engine.notes import NoteIndex, _match_subset                                              # noqa: E402
from engine.render import cell                                                                 # noqa: E402
from test_engine import D, F, N, S, YEARS, codes, run, total                                   # noqa: E402

AUSNET = ROOT / "examples" / "ausnet.json"


@pytest.fixture(scope="module")
def filing():
    return FilingInput.model_validate_json(AUSNET.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def result(filing):
    return run_filing(filing, ReferenceAssigner(filing))


# =========================================================================== 1. the sample database
@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("ausnet")
    build(d / "ausnet.db")
    export_json(d / "ausnet.db", d / "ausnet.json")
    return d


def test_database_has_every_statement_and_note_line_with_both_years(built):
    con = sqlite3.connect(built / "ausnet.db")
    assert con.execute("SELECT count(*) FROM statement_line").fetchone()[0] == len(STATEMENT) == 22
    assert con.execute("SELECT count(*) FROM note_line").fetchone()[0] == len(NOTES) == 59
    assert con.execute("SELECT count(*) FROM statement_line_value").fetchone()[0] == 22 * 2
    assert con.execute("SELECT count(*) FROM note_line_value").fetchone()[0] == 59 * 2
    assert [r[0] for r in con.execute("SELECT year FROM statement_year ORDER BY year")] == [2023, 2024]
    assert con.execute("SELECT currency, rounding, scale FROM statement").fetchone() == ("AUD", "$M, one decimal place", 1)


def test_every_cross_foot_check_on_the_hand_extracted_figures_passes(built):
    """The statement foots, the notes foot, and the notes tie to the statement: no mistyped figure."""
    con = sqlite3.connect(built / "ausnet.db")
    rows = con.execute("SELECT name, year, expected, got, ok FROM extraction_check").fetchall()
    assert len(rows) == 34 and all(r[4] == 1 for r in rows), [r for r in rows if not r[4]]
    names = {r[0] for r in rows}
    assert "D.4: the 10 finance cost parts = Total finance costs" in names and "B.4: the 5 components = income tax (benefit)/expense" in names


def test_printed_text_is_kept_beside_each_value(built):
    con = sqlite3.connect(built / "ausnet.db")
    raw = dict(con.execute("SELECT l.label, v.raw_text FROM statement_line l JOIN statement_line_value v USING(line_id) "
                           "WHERE v.year = 2024").fetchall())
    assert raw["Revenue"] == "2,290.5" and raw["Use of system and associated charges"] == "(136.0)"
    assert raw["Total expenses excluding depreciation, amortisation, interest and tax"] == "(1,015.9)"
    nil = con.execute("SELECT raw_text, value FROM note_line_value v JOIN note_line USING(note_line_id) "
                      "WHERE label = '(Gain) / loss on hedge ineffectiveness' AND year = 2023").fetchone()
    assert nil == ("-", "0")                                                              # a printed dash is nil, not missing
    missing = con.execute("SELECT raw_text, value FROM note_line_value v JOIN note_line USING(note_line_id) "
                          "WHERE label = 'Impairment (ii)' AND year = 2024").fetchone()
    assert missing == ("", None)                                                          # absent from the 2024 table


def test_the_json_is_read_back_from_the_database(built):
    j = json.loads((built / "ausnet.json").read_text(encoding="utf-8"))
    assert j == json.loads(AUSNET.read_text(encoding="utf-8"))                            # the committed example is that export
    assert len(j["statement_lines"]) == 22 and len(j["note_lines"]) == 59 and j["years"] == [2024, 2023]


def test_every_gold_label_is_a_pl_template_or_none(filing):
    from engine.models import PL_TEMPLATES
    labels = {s.reference_template for s in filing.statement_lines} | {n.reference_template for n in filing.note_lines}
    assert labels <= set(PL_TEMPLATES) | {None}
    assert sum(1 for s in filing.statement_lines if s.reference_template) == 16           # 6 subtotals carry no label


def test_values_are_exact_decimals_with_one_decimal_place(filing):
    rev = next(s for s in filing.statement_lines if s.label == "Revenue")
    assert rev.values[2024] == Decimal("2290.5") and rev.values[2023] == Decimal("2201.1")
    assert rev.notes_raw == "B.1, B.2"


# =========================================================================== 2. the report, gold labels
def test_final_table_of_the_real_report(result):
    want = {
        "PL_1": ("2,290.5 + 37.5", "2,201.1 + 27.8"),
        "PL_2": ("not presented", "not presented"),
        "PL_3": ("141.8", "146.2"),
        "PL_4": ("8.2", "21.2"),
        "PL_5": ("516.8", "525.2"),
        "PL_6": ("136.0 + 265.3 + 204.8 + 93.8 + 52.3 + 36.2 + 11.3 - 1.8 + 68.0 + 6.1 + 1.5 + 2.8",
                 "116.6 + 242.9 + 169.4 + 75.7 + 37.0 + 8.0 + 8.5 + 14.4 + 80.9 + 6.1 + 15.1 + 1.1"),
        "PL_7": ("450.9 - 6.1 - 1.5 - 2.8", "455.2 - 6.1 - 15.1 - 1.1"),
        "PL_8": ("200.8", "-492.8"),
    }
    for t, (e24, e23) in want.items():
        assert (cell(result, t, 2024), cell(result, t, 2023)) == (e24, e23), t


def test_template_totals_of_the_real_report(result):
    assert [total(result, "PL_6", y) for y in YEARS] == [D("876.3"), D("775.7")]
    assert [total(result, "PL_7", y) for y in YEARS] == [D("440.5"), D("432.9")]
    assert [total(result, "PL_1", y) for y in YEARS] == [D("2328.0"), D("2228.9")]


def test_the_templates_add_up_to_the_reported_profit_each_year(result):
    effect = lambda y, ex=(): sum((result.value(t, y).total * (1 if t == "PL_1" else -1)
                                   for t in ("PL_1", "PL_2", "PL_3", "PL_4", "PL_5", "PL_6", "PL_7", "PL_8") if t not in ex), D(0))
    assert (effect(2024), effect(2023)) == (D("143.6"), D("820.5"))                       # Profit for the year
    assert (effect(2024, ("PL_8",)), effect(2023, ("PL_8",))) == (D("344.4"), D("327.7"))  # Profit before income tax


def test_the_arithmetic_checks_all_pass_and_the_run_needs_review(result):
    for c in ("C1", "C2", "C3", "C4", "C5", "C6"):
        assert result.check(c).passed and result.check(c).applicable, c
    assert result.status == Status.NEEDS_REVIEW
    assert not result.check("C7").passed and result.review_count == 3                     # the three lines with no template
    assert "(warning) PL_8 2023: -492.8" in result.check("C5").detail                    # a tax benefit, not an error


def test_the_flags_are_exactly_the_documents_edge_cases(result):
    from collections import Counter
    assert Counter(result.flag_codes()) == {
        "MISSING_YEAR": 1,                 # C.2 impairment has no 2024 row
        "NOTE_LINK_FAILED": 1,             # C.4 has no table that adds up to the impairment line
        "UNMAPPED_LINE": 3, "NOTE_LINE_UNMAPPED": 3,   # capital expenditure and two licence carrying values
        "SIGN_GUARD": 1,                   # defined benefit net interest income
        "NEGATIVE_PL6_PL8": 1}             # the 2023 income tax benefit
    assert codes(result, Severity.ERROR) == []


def test_tolerance_and_decimals_come_from_the_report(result):
    assert result.tolerance == D("0.1") and result.places == 1 and result.scale == 1


def test_all_six_subtotals_are_found_by_the_right_rule(result):
    got = {s.label: (s.role, s.subtotal_basis) for s in result.statement_lines if s.role == Role.SUBTOTAL}
    assert got == {
        "Total expenses excluding depreciation, amortisation, interest and tax": (Role.SUBTOTAL, "trailing"),
        "Earnings before interest, tax, depreciation and amortisation": (Role.SUBTOTAL, "cumulative"),
        "Profit from operating activities": (Role.SUBTOTAL, "cumulative"),
        "Net finance costs": (Role.SUBTOTAL, "block"),
        "Profit before income tax": (Role.SUBTOTAL, "cumulative"),
        "Profit for the year": (Role.SUBTOTAL, "cumulative")}
    assert all(e.source not in got for e in result.ledger)                                # never reach the ledger


def test_each_statement_line_with_a_note_is_linked_to_the_right_part(result):
    links = {l.line.label: l for l in result.links}
    assert set(links) == {"Revenue", "Depreciation and amortisation", "Finance income", "Finance costs",
                          "Income tax benefit (expense)"}
    assert links["Revenue"].note_nos == ["B.1", "B.2"] and len(links["Revenue"].parts) == 7
    d_and_a = links["Depreciation and amortisation"]
    assert d_and_a.how == "subset_sum" and sorted(p.label for p in d_and_a.parts) == ["Amortisation expense", "Depreciation expense"]
    assert len(links["Finance income"].parts) == 2 and len(links["Finance costs"].parts) == 10
    assert len(links["Income tax benefit (expense)"].parts) == 5
    assert links["Finance costs"].orientation == {2024: -1, 2023: -1}
    assert links["Income tax benefit (expense)"].orientation == {2024: -1, 2023: -1}     # (200.8) vs 200.8; 492.8 vs (492.8)
    assert links["Depreciation and amortisation"].orientation == {2024: 1, 2023: 1}      # the schedule prints (443.4) too


def test_the_tax_reconciliation_is_never_mapped_but_its_breakdown_is(result):
    by = {(n.note_no, n.label, n.section): n for n in result.note_lines}
    recon = [n for n in result.note_lines if n.note_no == "B.4" and "reconciliation" in (n.section or "").lower()]
    assert len(recon) == 8 and all(n.role == Role.RECONCILIATION and n.template is None for n in recon)
    breakdown = [n for n in result.note_lines if n.note_no == "B.4" and n.section == "Consists of:" and n.role == Role.LINE]
    assert [n.disposition for n in breakdown] == ["confirm"] * 5


def test_nested_and_derived_note_totals_are_recognised_as_totals(result):
    totals = {n.label for n in result.note_lines if n.role == Role.TOTAL}
    assert {"Total segment revenue", "Segment result - EBITDA", "EBITDAaL", "Profit from operating activity",
            "Revenue from contracts with customers", "Total revenue", "Total finance income", "Total finance costs",
            "Net finance costs", "Income tax (benefit) / expense"} <= totals
    assert not any(n.role == Role.LINE and n.label in totals for n in result.note_lines)


def test_finance_cost_components_that_are_not_interest_move_to_pl6_and_the_rest_stay(result):
    d = {n.label: n.disposition for n in result.note_lines if n.note_no == "D.4" and n.role == Role.LINE}
    assert d["Other finance charges - cash"] == d["Other finance charges - non-cash"] == d["Unwind of discount on provisions"] == "move"
    assert d["Interest expense"] == d["Capitalised finance charges (iii)"] == d["(Gain) / loss on hedge ineffectiveness"] == "confirm"
    assert d["Defined benefit net interest income"] == "sign_guard"                      # income inside an expense template
    moves = {(e.frm, e.to) for e in result.ledger if e.kind == Kind.MOVE}
    assert moves == {("PL_7", "PL_6")}
    assert sum(e.amount for e in result.ledger if e.kind == Kind.MOVE and e.year == 2024) == D("-10.4")


def test_aggregate_segment_rows_are_memos_inside_the_statement_lines(result):
    memo = {n.label for n in result.note_lines if n.disposition == "memo"}
    assert {"Segment network costs and taxes", "Segment operating expenses", "Segment disposal of fixed assets",
            "Lease interest income", "Depreciation and amortisation", "At a point in time", "Over time"} <= memo
    assert result.check("C3").passed                                                      # memos move nothing


def test_rows_that_are_not_pl_amounts_are_left_out_not_forced_into_a_template(result):
    left = {n.label for n in result.note_lines if n.role == Role.LINE and n.template is None}
    assert left == {"Capital expenditure", "Electricity distribution (distribution licence)",
                    "Gas distribution (distribution licence)"}
    assert all(n.disposition == "" for n in result.note_lines if n.label in left)


def test_the_missing_2024_impairment_cell_is_taken_as_zero_and_flagged(result):
    n = next(n for n in result.note_lines if n.label == "Impairment (ii)")
    assert n.values[2024] == 0 and n.printed[2024] is None and n.values[2023] == D("-12.3")
    assert "MISSING_YEAR" in codes(result, Severity.WARNING)


def test_the_unlinked_c4_note_leaves_the_statement_line_anchored_as_printed(result):
    assert "NOTE_LINK_FAILED" in codes(result) and total(result, "PL_6", 2023) == D("775.7")
    imp = next(s for s in result.statement_lines if s.label.startswith("(Impairment)"))
    assert imp.anchored_to == "PL_6" and imp.values == {2024: D("1.8"), 2023: D("-14.4")}


def test_the_ledger_replays_and_every_entry_has_a_source(result):
    assert result.check("C4").passed and all(e.source for e in result.ledger)
    assert len({e.source for e in result.ledger if e.kind == Kind.ANCHOR}) == 16


def test_the_same_report_in_printed_mode_shows_unsigned_terms(result):
    assert cell(result, "PL_6", 2024, "printed").startswith("136.0 + 265.3 + 204.8 + 93.8 + 52.3 + 36.2 + 11.3 + 1.8 + 68.0")


# =========================================================================== 3. rules added for this report
def test_alphanumeric_note_references_are_parsed():
    assert parse_note_refs("B.1, B.2") == ["B.1", "B.2"] and parse_note_refs("C.1, C.2") == ["C.1", "C.2"]
    assert parse_note_refs("D.4") == ["D.4"] and parse_note_refs("b.4") == ["B.4"] and parse_note_refs("Note C.2") == ["C.2"]
    assert parse_note_refs("3, B.1(a)") == ["3", "B.1(a)"] and parse_note_refs("junk text") == []
    assert normalise_note_no(" b.1 ") == "B.1" and normalise_note_no("7 (a)") == "7(a)"


def test_a_reference_finds_its_note_whatever_the_case(filing):
    f = F([S("Revenue", 100, notes="b.1"), S("Costs", -40, notes="B.1"), S("Profit for the year", 60)],
          [N("B.1", "Sales", 100), N("B.1", "Wages", 40)])
    r = run_filing(f, MappingAssigner({"Revenue": "PL_1", "Costs": "PL_3", "Sales": "PL_1", "Wages": "PL_3"}))
    assert {l.line.label for l in r.links} == {"Revenue", "Costs"} and "NOTE_NOT_FOUND" not in r.flag_codes()


def test_a_subtotal_over_a_trailing_run_that_excludes_the_first_line():
    """'Total expenses' adds up the expense lines but not the revenue line above them."""
    r, _ = run([S("Revenue", 1000), S("Wages", -300), S("Rent", -100), S("Total expenses", -400),
                S("Profit for the year", 600)], mapping={"Revenue": "PL_1", "Wages": "PL_3", "Rent": "PL_6"})
    sub = next(s for s in r.statement_lines if s.label == "Total expenses")
    assert sub.role == Role.SUBTOTAL and sub.subtotal_basis == "trailing" and "LABEL_ONLY" not in codes(r)


def test_a_trailing_subtotal_still_needs_every_year_to_match():
    r, _ = run([S("Revenue", 1000), S("Wages", -300), S("Rent", -100), S("Total expenses", -400, -999)],
               mapping={"Revenue": "PL_1", "Wages": "PL_3", "Rent": "PL_6"})
    assert "LABEL_ONLY" in codes(r, Severity.ERROR)                                       # one year matches, the other does not


def test_a_note_total_that_adds_an_earlier_total_to_the_lines_after_it():
    """B.2: Total revenue = Revenue from contracts (a total) + operating lease income + grants."""
    notes = [N("B.2", "At a point in time", 180, section="Timing"), N("B.2", "Over time", 100, section="Timing"),
             N("B.2", "Revenue from contracts with customers", 280, bold=True, section="Timing"),
             N("B.2", "Lease income", 4, section="Other"), N("B.2", "Grants", 6, section="Other"),
             N("B.2", "Total revenue", 290, bold=True, section="Other")]
    r, _ = run([S("Revenue", 290, notes="B.2"), S("Costs", -100), S("Profit for the year", 190)], notes=notes,
               mapping={"Revenue": "PL_1", "Costs": "PL_6", "At a point in time": "PL_1", "Over time": "PL_1",
                        "Lease income": "PL_1", "Grants": "PL_1"})
    assert {n.label for n in r.note_lines if n.role == Role.TOTAL} == {"Revenue from contracts with customers", "Total revenue"}
    (link,) = r.links
    assert link.how == "total_row" and len(link.parts) == 4 and r.check("C6").passed


def test_a_nested_total_may_skip_the_most_recent_total():
    """Profit from operating activity = EBITDA + D&A, skipping the EBITDAaL row in between."""
    notes = [N("B.1", "Revenue a", 500), N("B.1", "Revenue b", 500), N("B.1", "Total revenue", 1000, bold=True),
             N("B.1", "Costs", -400), N("B.1", "EBITDA", 600, bold=True),
             N("B.1", "Lease interest", 30), N("B.1", "EBITDAaL", 630, bold=True),
             N("B.1", "D&A", -200), N("B.1", "Operating profit", 400, bold=True)]
    ctx = RunContext(YEARS)
    lines = [NLine(i, n.note_no, n.note_title, n.section, n.label, dict(n.values), {y: v for y, v in n.values.items()}, {}, n.bold)
             for i, n in enumerate(notes)]
    idx = NoteIndex(lines, YEARS, ctx, D(1))
    idx.blocks("B.1")
    assert [l.role for l in lines if l.label in ("Total revenue", "EBITDA", "EBITDAaL", "Operating profit")] == [Role.TOTAL] * 4
    assert not any(f.code == "NOTE_TOTAL_MISMATCH" for f in ctx.flags)


def test_a_derived_note_total_is_a_difference_of_two_totals():
    """D.4: Net finance costs = total finance costs - total finance income."""
    notes = [N("D.4", "Interest income", 10, section="Income"), N("D.4", "Total finance income", 10, section="Income"),
             N("D.4", "Interest expense", 70, section="Costs"), N("D.4", "Fees", 20, section="Costs"),
             N("D.4", "Total finance costs", 90, section="Costs"), N("D.4", "Net finance costs", 80)]
    ctx = RunContext(YEARS)
    lines = [NLine(i, n.note_no, n.note_title, n.section, n.label, dict(n.values), dict(n.values), {}, False) for i, n in enumerate(notes)]
    NoteIndex(lines, YEARS, ctx, D(1)).blocks("D.4")
    assert lines[-1].role == Role.TOTAL and not ctx.flags


def test_a_derived_total_that_matches_nothing_is_not_swallowed():
    notes = [N("D.4", "A", 10, section="X"), N("D.4", "Total A", 10, section="X"),
             N("D.4", "B", 70, section="Y"), N("D.4", "Total B", 70, section="Y"), N("D.4", "Odd figure", 33)]
    ctx = RunContext(YEARS)
    lines = [NLine(i, n.note_no, n.note_title, n.section, n.label, dict(n.values), dict(n.values), {}, False) for i, n in enumerate(notes)]
    NoteIndex(lines, YEARS, ctx, D(1)).blocks("D.4")
    assert lines[-1].role == Role.LINE


def test_a_schedule_that_prints_charges_in_brackets_matches_a_line_printed_the_same_way():
    """C.1 prints depreciation as (443.4); a summary note prints 443.4. Matching ignores the sign, the
    orientation restores it."""
    for note_sign in (1, -1):
        r, _ = run([S("Depreciation", -500, notes="C.1"), S("Revenue", 2000), S("Profit for the year", 1500)],
                   notes=[N("C.1", "Dep. of buildings", 300 * note_sign), N("C.1", "Dep. of plant", 200 * note_sign)],
                   mapping={"Depreciation": "PL_5", "Revenue": "PL_1", "Dep. of buildings": "PL_5", "Dep. of plant": "PL_5"})
        (link,) = r.links
        assert len(link.parts) == 2 and total(r, "PL_5") == D(500) and r.check("C6").passed, note_sign
        assert link.orientation[2024] == -note_sign                                       # line -500, note +500 -> -1;  note (500) -> +1


def test_the_tolerance_is_one_unit_of_the_last_printed_decimal_place():
    """In $M with one decimal the unit is 0.1: 443.4 + 73.4 + 0.3 must NOT pass for 516.8."""
    filing = FilingInput(years=[2024], statement_lines=[
        StatementLineIn(label="Revenue", values={2024: Decimal("1000.0")}),
        StatementLineIn(label="Depreciation and amortisation", notes_raw="C.1, C.2", values={2024: Decimal("-516.8")})],
        note_lines=[NoteLineIn(note_no="C.1", label="Depreciation", values={2024: Decimal("-443.4")}),
                    NoteLineIn(note_no="C.2", label="Amortisation", values={2024: Decimal("-73.4")}),
                    NoteLineIn(note_no="C.1", label="Reversal of impairment", values={2024: Decimal("0.3")})])
    r = run_filing(filing, MappingAssigner({"Revenue": "PL_1", "Depreciation and amortisation": "PL_5", "Depreciation": "PL_5",
                                            "Amortisation": "PL_5", "Reversal of impairment": "PL_6"}))
    assert r.tolerance == D("0.1") and r.places == 1
    (link,) = r.links
    assert sorted(p.label for p in link.parts) == ["Amortisation", "Depreciation"]        # not the 3-line combination
    assert cell(r, "PL_5", 2024) == "516.8"


def test_with_whole_numbers_the_tolerance_is_still_one():
    assert run([S("Revenue", 1000)], mapping={"Revenue": "PL_1"})[0].tolerance == D(1)


def test_a_thousands_report_scales_the_tolerance_with_the_values():
    """$'000: one step is 1,000 dollars, so a 1 (thousand) rounding difference is within tolerance."""
    f = FilingInput(years=[2024], scale=1000, statement_lines=[
        StatementLineIn(label="Revenue", values={2024: Decimal(1000)}), StatementLineIn(label="Costs", values={2024: Decimal(-600)}),
        StatementLineIn(label="Profit for the year", values={2024: Decimal(401)})])
    r = run_filing(f, MappingAssigner({"Revenue": "PL_1", "Costs": "PL_6"}))
    assert r.tolerance == D(1000) and r.check("C1").passed                                # 400,000 vs 401,000 dollars


def test_decimals_are_printed_as_the_report_prints_them():
    assert fmt(D("37"), places=1) == "37.0" and fmt(D("-1015.9"), places=1) == "-1,015.9" and fmt(D("2290.5"), places=1) == "2,290.5"
    assert fmt(D("12"), places=2) == "12.00" and fmt(D("5")) == "5" and fmt(D("5.5")) == "5.5"
    assert expression([D("-8.2"), D("93.8"), D("0")], places=1) == "-8.2 + 93.8"
    assert expression([D("-8.2"), D("93.8")], magnitudes=True, places=1) == "8.2 + 93.8"


def test_a_leftover_may_sit_inside_the_combined_statement_lines_of_its_template():
    """B.1's 'Segment network costs and taxes' (401.3) covers two statement lines (136.0 + 265.3)."""
    r, _ = run([S("Revenue", 5000), S("Use of system", -136), S("Easement tax", -265), S("Profit", 4599)],
               notes=[N("B.1", "Segment network costs", 401, title="Segment results")],
               mapping={"Revenue": "PL_1", "Use of system": "PL_6", "Easement tax": "PL_6", "Segment network costs": "PL_6"})
    assert next(n for n in r.note_lines).disposition == "memo" and "MEMO_EXCEEDS_OWNER" not in codes(r)


def test_a_leftover_larger_than_all_the_statement_lines_together_is_still_an_error():
    r, _ = run([S("Revenue", 5000), S("Use of system", -136), S("Easement tax", -265), S("Profit", 4599)],
               notes=[N("B.1", "Capital expenditure", 1324, title="Segment results")],
               mapping={"Revenue": "PL_1", "Use of system": "PL_6", "Easement tax": "PL_6", "Capital expenditure": "PL_6"})
    assert "MEMO_EXCEEDS_OWNER" in codes(r, Severity.ERROR)


def test_administrative_expenses_is_an_ordinary_pl6_line_not_a_by_function_pool():
    r, _ = run([S("Revenue", 1000), S("Administrative expenses", -300), S("Profit for the year", 700)],
               mapping={"Revenue": "PL_1", "Administrative expenses": "PL_6"})
    assert next(e for e in r.ledger if e.source == "Administrative expenses").to == "PL_6"
    assert not any(e.kind == Kind.POOL_CLOSE for e in r.ledger)


@pytest.mark.parametrize("label", ["Expenses", "Operating expenses", "expense"])
def test_only_a_bare_expenses_line_feeds_the_pool(label):
    r, _ = run([S("Revenue", 1000), S(label, -300), S("Profit for the year", 700)], mapping={"Revenue": "PL_1", label: "PL_6"})
    assert next(e for e in r.ledger if e.source == label).to == "POOL"
    assert r.check("C1").passed and total(r, "PL_6") == D(300)                            # closed back into PL_6


# =========================================================================== 4. the subset search
def _brute(cand, target, years, tol):
    """The exhaustive search the fast one replaces: largest subset first, lexicographic order."""
    for size in range(len(cand), 0, -1):
        for combo in combinations(range(len(cand)), size):
            if all(abs(abs(sum((cand[i].values[y] for i in combo), Decimal(0))) - target[y]) <= tol for y in years):
                return list(combo)
    return None


def _nlines(values):
    return [NLine(i, "2", "n", None, f"L{i}", dict(v), dict(v), {}) for i, v in enumerate(values)]


def test_the_fast_subset_search_agrees_with_brute_force_on_random_cases():
    rnd = random.Random(2024)
    for case in range(300):
        n = rnd.randint(1, 11)
        values = [{2024: Decimal(rnd.randint(-40, 90)), 2023: Decimal(rnd.randint(-40, 90))} for _ in range(n)]
        if rnd.random() < 0.7:                                                              # a target that is reachable
            pick = [i for i in range(n) if rnd.random() < 0.5] or [0]
            target = {y: abs(sum((values[i][y] for i in pick), Decimal(0))) for y in YEARS}
        else:
            target = {y: Decimal(rnd.randint(0, 400)) for y in YEARS}
        tol = Decimal(rnd.choice([0, 1]))
        cand = _nlines(values)
        got, how, _ = _match_subset([Block("2", cand)], target, YEARS, tol, RunContext(YEARS),
                                    type("L", (), {"label": "x", "line_no": 1})())
        want = _brute(cand, target, YEARS, tol)
        assert (None if got is None else [p.uid for p in got]) == want, (case, values, target, tol)


def test_the_subset_search_is_fast_at_the_twenty_line_cap():
    cand = _nlines([{2024: Decimal(100 + 7 * i), 2023: Decimal(100 + 7 * i)} for i in range(20)])
    t = time.perf_counter()
    got, _, _ = _match_subset([Block("2", cand)], {2024: Decimal(99999), 2023: Decimal(99999)}, YEARS, Decimal(1),
                              RunContext(YEARS), type("L", (), {"label": "x", "line_no": 1})())
    assert got is None and time.perf_counter() - t < 1.0                                    # was ~5 s exhaustive


def test_more_than_twenty_unused_lines_is_refused_not_searched():
    cand = _nlines([{2024: Decimal(1), 2023: Decimal(1)} for _ in range(21)])
    ctx = RunContext(YEARS)
    got, _, _ = _match_subset([Block("2", cand)], {2024: Decimal(5), 2023: Decimal(5)}, YEARS, Decimal(0), ctx,
                              type("L", (), {"label": "x", "line_no": 1})())
    assert got is None and [f.code for f in ctx.flags] == ["NOTE_TOO_LARGE"]


# =========================================================================== 5. edge cases
def test_a_single_year_filing_works():
    f = FilingInput(years=[2024], statement_lines=[StatementLineIn(label="Revenue", values={2024: D(100)}),
                                                   StatementLineIn(label="Costs", values={2024: D(-60)}),
                                                   StatementLineIn(label="Profit for the year", values={2024: D(40)})])
    r = run_filing(f, MappingAssigner({"Revenue": "PL_1", "Costs": "PL_6"}))
    assert r.status == Status.OK and cell(r, "PL_6", 2024) == "60" and r.check("C1").passed


def test_a_filing_with_no_notes_at_all():
    r, _ = run([S("Revenue", 100), S("Costs", -60), S("Profit for the year", 40)], mapping={"Revenue": "PL_1", "Costs": "PL_6"})
    assert r.status == Status.OK and r.links == [] and not r.check("C6").applicable


def test_a_statement_of_only_zeros_is_nil_not_missing():
    r, _ = run([S("Revenue", 0), S("Costs", 0)], mapping={"Revenue": "PL_1", "Costs": "PL_6"})
    assert r.value("PL_1", 2024).state == State.NIL and r.value("PL_6", 2023).state == State.NIL


def test_two_statement_lines_with_the_same_label_are_both_counted():
    r, _ = run([S("Other expenses", -30), S("Other expenses", -20)], mapping={"Other expenses": "PL_6"})
    assert total(r, "PL_6") == D(50) and cell(r, "PL_6", 2024) == "30 + 20"


def test_lines_given_out_of_order_are_processed_in_statement_order():
    stmt = [StatementLineIn(line_no=3, label="Costs", values={2024: D(-60), 2023: D(-60)}),
            StatementLineIn(line_no=1, label="Revenue", values={2024: D(100), 2023: D(100)}),
            StatementLineIn(line_no=4, label="Profit for the year", values={2024: D(40), 2023: D(40)})]
    r = run_filing(FilingInput(years=YEARS, statement_lines=stmt), MappingAssigner({"Revenue": "PL_1", "Costs": "PL_6"}))
    assert next(s for s in r.statement_lines if s.label == "Profit for the year").role == Role.SUBTOTAL


def test_decimal_arithmetic_is_exact_no_floating_point_drift():
    r, _ = run([S("Revenue", Decimal("0.1")), S("Costs", Decimal("-0.2")), S("Other", Decimal("0.3")),
                S("Profit for the year", Decimal("0.2"))], mapping={"Revenue": "PL_1", "Costs": "PL_6", "Other": "PL_1"})
    assert total(r, "PL_1") == Decimal("0.4") and total(r, "PL_6") == Decimal("0.2")        # 0.1 + 0.3, not 0.4000000000000001
    assert r.check("C1").passed and r.tolerance == Decimal("0.1")


def test_very_large_values_stay_exact():
    big = Decimal("123456789012345678.5")
    r, _ = run([S("Revenue", big), S("Costs", -big + 1), S("Profit for the year", Decimal(1))],
               mapping={"Revenue": "PL_1", "Costs": "PL_6"})
    assert total(r, "PL_1") == big and total(r, "PL_6") == big - 1 and r.check("C1").passed


def test_negative_revenue_is_kept_and_flagged_by_c5():
    r, _ = run([S("Revenue", -50), S("Costs", -10)], mapping={"Revenue": "PL_1", "Costs": "PL_6"})
    assert total(r, "PL_1") == D(-50) and not r.check("C5").passed


def test_a_classifier_that_raises_is_flagged_and_the_run_still_completes():
    calls = []

    def flaky(ctx):
        calls.append(ctx.label)
        if ctx.label == "Costs":
            raise ConnectionError("model server went away")
        from engine.assigners import _answer
        return _answer("PL_1" if ctx.label == "Revenue" else "PL_6", "ok")
    r = run_filing(F([S("Revenue", 100), S("Costs", -60), S("Rent", -10), S("Profit for the year", 30)]), flaky)
    assert "CLASSIFIER_ERROR" in codes(r, Severity.ERROR) and r.status == Status.FAILED_CHECKS
    assert calls == ["Revenue", "Costs", "Rent"] and total(r, "PL_6") == D(10)               # the other lines were still processed


def test_an_unknown_template_id_from_the_classifier_is_rejected():
    from utilities.classifier import Assignment, Method
    r = run_filing(F([S("Revenue", 100)]), lambda c: Assignment(template_id="PL_99", confidence=1.0, method=Method.LLM))
    assert "UNMAPPED_LINE" in codes(r, Severity.ERROR)


def test_a_heading_only_filing_has_nothing_to_map():
    r = run_filing(F([S("Statement of profit or loss", None), S("Continuing operations", None)]), MappingAssigner({}))
    assert all(s.role == Role.HEADING for s in r.statement_lines) and all(f.state == State.NOT_PRESENTED for f in r.final_values)


def test_labels_with_unicode_and_odd_punctuation_are_handled():
    label = "Dépréciation & amortissement – équipement (€)"
    r, _ = run([S("Revenue", 100), S(label, -40), S("Profit for the year", 60)], mapping={"Revenue": "PL_1", label: "PL_5"})
    assert total(r, "PL_5") == D(40) and r.check("C1").passed


def test_a_note_whose_every_line_is_a_total_leaves_nothing_to_map():
    r, _ = run([S("Costs", -100, notes="2"), S("Revenue", 200)], notes=[N(2, "Total costs", 100, bold=True)],
               mapping={"Costs": "PL_6", "Revenue": "PL_1"})
    assert r.note_lines[0].role == Role.LINE or r.note_lines[0].role == Role.TOTAL        # no crash either way
    assert total(r, "PL_6") == D(100)


def test_two_statement_lines_that_each_match_a_different_block_of_the_same_note():
    notes = [N("2", "Wages", 60, section="Staff"), N("2", "Total staff", 60, section="Staff", bold=True),
             N("2", "Rent", 40, section="Premises"), N("2", "Total premises", 40, section="Premises", bold=True)]
    r, _ = run([S("Staff costs", -60, notes="2"), S("Premises costs", -40, notes="2"), S("Revenue", 500)], notes=notes,
               mapping={"Staff costs": "PL_3", "Premises costs": "PL_6", "Wages": "PL_3", "Rent": "PL_6", "Revenue": "PL_1"})
    assert {l.line.label: [p.label for p in l.parts] for l in r.links} == {"Staff costs": ["Wages"], "Premises costs": ["Rent"]}
    assert "NOTE_LINE_REUSED" not in codes(r)


def test_the_engine_gives_the_same_answer_when_run_twice():
    f = FilingInput.model_validate_json(AUSNET.read_text(encoding="utf-8"))
    a, b = run_filing(f, ReferenceAssigner(f)), run_filing(f, ReferenceAssigner(f))
    assert [e.to_dict() for e in a.ledger] == [e.to_dict() for e in b.ledger] and a.flag_codes() == b.flag_codes()
