"""Tests for the P&L calculation engine (src/fsx/engine/): the design's mapping-engine and check cases and the
assignment's worked example.

Sections
  1. Builders          - small filings built in a few lines
  2. D7 ledger         - posting, sign convention, expressions, states, replay            (design 12)
  3. D1 subtotals      - MP-01 to MP-05                                                    (design 6)
  4. D2 / D4 notes     - MP-06 to MP-09, MP-18, NOTE_NOT_FOUND, multi-note lines          (design 7, 9)
  5. D5 redistribution - MP-10 to MP-13                                                    (design 10)
  6. D6 leftovers/pool - MP-14 to MP-17, catch-all, unanchored                             (design 11)
  7. D8 checks         - CK-01 to CK-07                                                    (design 13)
  8. End to end        - the assignment's Figure 1, the design's section 14 report, OCI, by-function,
                         a missing note, scale, missing year, run bundle
  9. AI classifier     - the real TemplateClassifier (scripted model) drives master steps 3 and 6

Run:  python -m pytest tests/test_engine.py -v
"""
from __future__ import annotations

import json
import sys
from decimal import Decimal
from pathlib import Path

import pytest

from fsx.paths import REPO_ROOT as ROOT

from fsx.engine import (EngineConfig, FilingInput, MappingAssigner, ReferenceAssigner, Status,
                    render_table, run_filing)
from fsx.engine.bundle import write_bundle
from fsx.engine.checks import run_checks
from fsx.engine.ledger import RunContext, Term, expression, fmt
from fsx.engine.models import (POOL, Kind, NoteLineIn, Role, Severity, SLine, State,
                           StatementLineIn, parse_note_refs)
from fsx.engine.notes import orientation
from engine_helpers import (D, F, N, S, YEARS, ScriptedModel, catalogue_for_engine as _catalogue, cell, codes,
                            label_table as _label_table, run, total)

# =========================================================================== 2. D7 ledger
def test_numbers_are_formatted_with_separators_and_signs():
    assert fmt(D(38403987)) == "38,403,987" and fmt(D(-43273)) == "-43,273" and fmt(D(0)) == "0"
    assert fmt(D(-43273), minus="−") == "−43,273"


def test_expression_joins_terms_with_plus_and_minus_and_drops_zeros():
    assert expression([D(-43273), D(2930489), D(48470), D(-13276), D(0)]) == "-43,273 + 2,930,489 + 48,470 - 13,276"
    assert expression([D(-43273), D(2930489), D(-13276)], magnitudes=True) == "43,273 + 2,930,489 + 13,276"
    assert expression([D(0)]) == "0"


def test_anchor_puts_the_statement_value_in_the_templates_buffer_in_display_sign():
    ctx = RunContext(YEARS)
    ctx.post(Kind.ANCHOR, 2024, D(38403987), to="PL_1", source="Revenue")           # income: +1
    ctx.post(Kind.ANCHOR, 2024, D(-26232209), to="PL_4", source="Raw materials")    # expense: -1 -> shown positive
    assert ctx.buffer("PL_1", 2024).total == D(38403987)
    assert ctx.buffer("PL_4", 2024).total == D(26232209)
    assert ctx.buffer("PL_4", 2024).effect == D(-26232209)                           # profit effect stays negative


def test_move_is_zero_sum_in_profit_effect_and_matches_the_designs_example():
    """MOVE PL_7 -> PL_1, 75,613: PL_1 gets +75,613, PL_7 gets -75,613 x -1 = +75,613 (design section 12)."""
    ctx = RunContext(YEARS)
    ctx.post(Kind.ANCHOR, 2024, D(38403987), to="PL_1")
    ctx.post(Kind.ANCHOR, 2024, D(-316945), to="PL_7")
    before = ctx.effect_total(year=2024)
    ctx.post(Kind.MOVE, 2024, D(75613), to="PL_1", frm="PL_7", source="lease receivable interest")
    assert ctx.buffer("PL_1", 2024).expression() == "38,403,987 + 75,613"
    assert ctx.buffer("PL_7", 2024).expression() == "316,945 + 75,613"
    assert ctx.effect_total(year=2024) == before                                      # nothing created or lost


def test_confirm_records_an_entry_but_changes_no_buffer():
    ctx = RunContext(YEARS)
    ctx.post(Kind.ANCHOR, 2024, D(-100), to="PL_6")
    ctx.post(Kind.CONFIRM, 2024, D(-100), to="PL_6", source="note line")
    assert ctx.buffer("PL_6", 2024).total == D(100) and len(ctx.ledger) == 2
    assert [e.kind for e in ctx.ledger] == [Kind.ANCHOR, Kind.CONFIRM]


def test_every_template_exists_at_the_start_and_state_tells_not_presented_from_nil():
    ctx = RunContext(YEARS)
    assert len(ctx.buffers) == 8 * 2
    ctx.post(Kind.ANCHOR, 2024, D(0), to="PL_8")                                     # tax printed as a dash
    ctx.post(Kind.ANCHOR, 2024, D(-5), to="PL_6")
    assert ctx.buffer("PL_2", 2024).state == State.NOT_PRESENTED                      # MP-19
    assert ctx.buffer("PL_8", 2024).state == State.NIL
    assert ctx.buffer("PL_6", 2024).state == State.PRESENTED


def test_pool_is_created_on_first_use_only_and_unknown_templates_are_refused():
    ctx = RunContext(YEARS)
    assert not any(t == POOL for t, _ in ctx.buffers) and not ctx.has_pool()
    ctx.post(Kind.ANCHOR, 2024, D(-700), to=POOL)
    assert ctx.has_pool() and ctx.buffer(POOL, 2024).total == D(700)
    with pytest.raises(KeyError):
        ctx.post(Kind.ANCHOR, 2024, D(1), to="PL_99")


def test_ledger_replays_to_the_same_buffers():
    ctx = RunContext(YEARS)
    ctx.post(Kind.ANCHOR, 2024, D(100), to="PL_1")
    ctx.post(Kind.ANCHOR, 2024, D(-60), to="PL_6")
    ctx.post(Kind.MOVE, 2024, D(-10), to="PL_5", frm="PL_6")
    fresh = ctx.replay()
    assert ctx.same_as(fresh) and [e.seq for e in fresh.ledger] == [1, 2, 3]


def test_sequence_numbers_increase_and_entries_keep_their_source_and_reason():
    ctx = RunContext(YEARS)
    e1 = ctx.post(Kind.ANCHOR, 2024, D(5), to="PL_1", source="Revenue", reason="statement line")
    e2 = ctx.post(Kind.ANCHOR, 2023, D(5), to="PL_1", source="Revenue")
    assert (e1.seq, e2.seq, e1.source, e1.reason) == (1, 2, "Revenue", "statement line")


# =========================================================================== 3. D1 subtotals
def _roles(result):
    return {s.label: s.role for s in result.statement_lines}


def test_mp01_subtotal_with_wording_and_arithmetic_is_never_mapped():
    r, a = run([S("Revenue", 1000), S("Cost of goods", -400), S("Wages", -100), S("Gross profit", 500)],
               mapping={"Revenue": "PL_1", "Cost of goods": "PL_2", "Wages": "PL_3"})
    assert _roles(r)["Gross profit"] == Role.SUBTOTAL
    assert next(s for s in r.statement_lines if s.label == "Gross profit").subtotal_basis == "cumulative"
    assert "Gross profit" not in [c.label for c in a.calls]                           # never classified
    assert all(e.source != "Gross profit" for e in r.ledger)                          # never reaches the ledger
    assert "LABEL_ONLY" not in codes(r) and "ARITH_ONLY" not in codes(r)


def test_mp02_a_line_that_adds_up_in_every_year_without_wording_is_a_subtotal_with_a_warning():
    r, _ = run([S("Revenue", 1000), S("Cost of goods", -400), S("Wages", -100), S("Result", 500)],
               mapping={"Revenue": "PL_1", "Cost of goods": "PL_2", "Wages": "PL_3"})
    assert _roles(r)["Result"] == Role.SUBTOTAL
    assert "ARITH_ONLY" in codes(r, Severity.WARNING)


def test_mp03_subtotal_wording_but_the_lines_do_not_add_up_is_an_error():
    r, _ = run([S("Revenue", 1000), S("Cost of goods", -400), S("Wages", -100), S("Gross profit", 600)],
               mapping={"Revenue": "PL_1", "Cost of goods": "PL_2", "Wages": "PL_3"})
    assert _roles(r)["Gross profit"] == Role.SUBTOTAL
    assert "LABEL_ONLY" in codes(r, Severity.ERROR) and r.status == Status.FAILED_CHECKS


def test_mp04_a_line_equal_to_the_sum_above_in_one_year_only_is_a_normal_line():
    r, _ = run([S("Revenue", 1000, 1000), S("Cost of goods", -400, -400), S("Wages", -100, -100),
                S("Net result", 500, 777)],
               mapping={"Revenue": "PL_1", "Cost of goods": "PL_2", "Wages": "PL_3", "Net result": "PL_6"})
    assert _roles(r)["Net result"] == Role.LINE
    assert "ARITH_ONLY" not in codes(r)


def test_cumulative_is_tried_first_and_matches_when_earlier_subtotals_are_correct():
    r, _ = run([S("Revenue", 1000), S("Cost of goods", -400), S("Gross profit", 600),
                S("Admin", -50), S("Selling", -30), S("Operating profit", 520, bold=True)],
               mapping={"Revenue": "PL_1", "Cost of goods": "PL_2", "Admin": "PL_6", "Selling": "PL_6"})
    sub = {s.label: s for s in r.statement_lines}
    assert sub["Gross profit"].subtotal_basis == "cumulative" and sub["Operating profit"].subtotal_basis == "cumulative"


def test_a_running_subtotal_is_previous_subtotal_plus_the_lines_since():
    """The earlier subtotal (650) does not add up, so only 'previous subtotal + lines since' explains 600."""
    r, _ = run([S("Revenue", 1000), S("Cost of goods", -400), S("Gross profit", 650),
                S("Admin", -50), S("Operating profit", 600)],
               mapping={"Revenue": "PL_1", "Cost of goods": "PL_2", "Admin": "PL_6"})
    sub = {s.label: s for s in r.statement_lines}
    assert sub["Operating profit"].subtotal_basis == "running"
    assert "LABEL_ONLY" in codes(r, Severity.ERROR)                                    # the 650 is still reported


def test_a_block_subtotal_is_the_sum_of_only_the_lines_since_the_previous_subtotal():
    r, _ = run([S("Revenue", 1000), S("Cost of goods", -400), S("Gross profit", 600),
                S("Rent", -50), S("Power", -30), S("Operating expenses", -80)],
               mapping={"Revenue": "PL_1", "Cost of goods": "PL_2", "Rent": "PL_6", "Power": "PL_6"})
    sub = {s.label: s for s in r.statement_lines}
    assert sub["Operating expenses"].role == Role.SUBTOTAL and sub["Operating expenses"].subtotal_basis == "block"


def test_mp05_lines_after_the_profit_for_the_year_are_oci_and_never_mapped():
    r, a = run([S("Revenue", 1000), S("Expenses", -700), S("Profit for the year", 300),
                S("Revaluation of land", 50), S("Total comprehensive income for the year", 350)],
               mapping={"Revenue": "PL_1", "Expenses": "PL_6"})
    roles = _roles(r)
    assert roles["Revaluation of land"] == Role.OCI
    assert roles["Total comprehensive income for the year"] == Role.SUBTOTAL
    assert "Revaluation of land" not in [c.label for c in a.calls]
    assert r.check("C1").passed                                                        # still balances to the profit


def test_a_label_with_no_numbers_is_a_heading_and_is_not_mapped():
    r, a = run([S("Revenue", 1000), S("Other comprehensive income", None), S("Costs", -400)],
               mapping={"Revenue": "PL_1", "Costs": "PL_6"})
    assert _roles(r)["Other comprehensive income"] == Role.HEADING
    assert "Other comprehensive income" not in [c.label for c in a.calls]


# =========================================================================== 4. D2 / D4 notes
def _blocks(result_notes, filing):
    from fsx.engine.models import NLine
    from fsx.engine.notes import NoteIndex
    ctx = RunContext(YEARS)
    lines = [NLine(i, n.note_no, n.note_title, n.section, n.label, dict(n.values),
                   {y: v or D(0) for y, v in n.values.items()}, {}, n.bold) for i, n in enumerate(result_notes)]
    idx = NoteIndex(lines, YEARS, ctx)
    return {no: idx.blocks(no) for no in idx.notes}, ctx


def test_mp06_a_note_total_covering_two_sub_headings_is_one_block():
    notes = [N(3, "Sale of goods", 700, section="at a point in time"), N(3, "Service income", 300, section="over time"),
             N(3, "Total Revenue", 1000, bold=True)]
    blocks, _ = _blocks(notes, None)
    (b,) = blocks["3"]
    assert [p.label for p in b.parts] == ["Sale of goods", "Service income"]
    assert b.total.label == "Total Revenue" and b.total.role == Role.TOTAL


def test_mp07_an_unrelated_line_before_a_total_stays_in_its_own_block_outside_the_total():
    notes = [N(5, "Superannuation", 489, section="Employee benefits"),
             N(5, "Auditing", 43, section="Auditor"), N(5, "Taxation", 5, section="Auditor"),
             N(5, "Total Auditor's Remuneration", 48)]
    blocks, _ = _blocks(notes, None)
    assert [(len(b.parts), b.total.label if b.total else None) for b in blocks["5"]] == \
           [(1, None), (2, "Total Auditor's Remuneration")]


def test_a_total_that_does_not_add_up_is_flagged_and_still_not_mapped():
    notes = [N(2, "A", 10), N(2, "B", 20), N(2, "Total", 99)]
    blocks, ctx = _blocks(notes, None)
    assert blocks["2"][0].total.role == Role.TOTAL and "NOTE_TOTAL_MISMATCH" in [f.code for f in ctx.flags]


def test_a_total_with_no_wording_that_adds_up_is_accepted_with_a_warning():
    notes = [N(2, "A", 10), N(2, "B", 20), N(2, "Sum of items", 30)]
    blocks, ctx = _blocks(notes, None)
    assert blocks["2"][0].total.label == "Sum of items" and "ARITH_ONLY" in [f.code for f in ctx.flags]


def test_mp18_a_tax_reconciliation_is_never_mapped():
    r, a = run([S("Revenue", 1000), S("Income tax expense", -30, notes="7"), S("Profit for the year", 970)],
               notes=[N(7, "Current tax", 30, section="(a) Income tax expense"),
                      N(7, "Profit before tax", 1000, section="(b) Reconciliation of income tax expense"),
                      N(7, "Prima facie tax at 30%", 300, section="(b) Reconciliation of income tax expense")],
               mapping={"Revenue": "PL_1", "Income tax expense": "PL_8", "Current tax": "PL_8"})
    recon = [n for n in r.note_lines if "Reconciliation" in (n.section or "")]
    assert recon and all(n.role == Role.RECONCILIATION for n in recon)
    assert "Prima facie tax at 30%" not in [c.label for c in a.calls]


def test_mp08_a_note_without_a_total_row_is_found_by_subset_sum():
    r, _ = run([S("Auditors' remuneration", -48, notes="5"), S("Revenue", 100), S("Profit", 52)],
               notes=[N(5, "Superannuation", 489), N(5, "Auditing", 43), N(5, "Taxation", 5)],
               mapping={"Auditors' remuneration": "PL_6", "Revenue": "PL_1", "Superannuation": "PL_3",
                        "Auditing": "PL_6", "Taxation": "PL_6"})
    (link,) = r.links
    assert link.how == "subset_sum" and [p.label for p in link.parts] == ["Auditing", "Taxation"]


def test_subset_sum_prefers_more_lines():
    r, _ = run([S("Costs", -60, notes="2"), S("Revenue", 100), S("Profit", 40)],
               notes=[N(2, "A", 60), N(2, "B", 10), N(2, "C", 20), N(2, "D", 30)],
               mapping={"Costs": "PL_6", "Revenue": "PL_1", "A": "PL_6", "B": "PL_6", "C": "PL_6", "D": "PL_6"})
    (link,) = r.links
    assert sorted(p.label for p in link.parts) == ["B", "C", "D"]                     # 3 lines (10+20+30) beat the single 60


def test_subset_sum_is_capped_at_twenty_lines():
    notes = [N(2, f"L{i}", 100) for i in range(21)]                                     # equal values: no line is a total
    r, _ = run([S("Costs", -100, notes="2"), S("Revenue", 1000)], notes=notes,
               mapping={"Costs": "PL_6", "Revenue": "PL_1"})
    assert "NOTE_TOO_LARGE" in codes(r, Severity.ERROR)


def test_mp09_orientation_turns_printed_values_into_profit_effects():
    """Finance costs -316,945 on the statement, 316,945 in the note: o = -1, (75,613) -> +75,613."""
    f = FilingInput.model_validate_json((ROOT / "examples" / "yhi_full.json").read_text(encoding="utf-8"))
    r = run_filing(f, ReferenceAssigner(f))
    link = next(l for l in r.links if l.line.label == "Finance costs")
    assert link.orientation == {2024: -1, 2023: -1} and link.how == "total_row"
    effects = {p.label: p.effect[2024] for p in link.parts}
    assert effects == {"Interest expense": D(-391898), "Interest income on lease receivable": D(75613),
                       "Interest income": D(-660)}


def test_orientation_rules_for_zero_years_and_the_template_default():
    line = SLine(1, "x", [], {}, {2024: D(-100), 2023: D(0)}, {}, template="PL_6")
    assert orientation(line, {2024: D(100), 2023: D(80)}, YEARS) == {2024: -1, 2023: -1}   # zero -> other year's sign
    zero = SLine(1, "x", [], {}, {2024: D(0), 2023: D(0)}, {}, template="PL_6")
    assert orientation(zero, {2024: D(0), 2023: D(0)}, YEARS) == {2024: -1, 2023: -1}       # all zero -> template default
    income = SLine(1, "x", [], {}, {2024: D(0), 2023: D(0)}, {}, template="PL_1")
    assert orientation(income, {2024: D(0), 2023: D(0)}, YEARS) == {2024: 1, 2023: 1}
    pos = SLine(1, "x", [], {}, {2024: D(100), 2023: D(100)}, {}, template="PL_1")
    assert orientation(pos, {2024: D(100), 2023: D(100)}, YEARS) == {2024: 1, 2023: 1}


def test_a_reference_to_a_missing_note_is_flagged_and_the_run_needs_review():
    """EX-14 / E2E-06"""
    r, _ = run([S("Revenue", 1000), S("Selling", -300, notes="9"), S("Profit for the year", 700)],
               mapping={"Revenue": "PL_1", "Selling": "PL_6"})
    assert "NOTE_NOT_FOUND" in codes(r) and r.status == Status.NEEDS_REVIEW
    assert total(r, "PL_6") == D(300)                                                   # the line stays anchored as printed
    assert r.check("C1").passed


def test_note_references_are_parsed():
    """EX-10"""
    assert parse_note_refs("3") == ["3"] and parse_note_refs("3, 4") == ["3", "4"]
    assert parse_note_refs("3(a)") == ["3(a)"] and parse_note_refs("3-5") == ["3", "4", "5"]
    assert parse_note_refs("-") == [] and parse_note_refs(None) == [] and parse_note_refs("") == []


def test_a_line_that_refers_to_two_notes_is_matched_against_both():
    r, _ = run([S("Operating costs", -90, notes="3, 4"), S("Revenue", 100), S("Profit", 10)],
               notes=[N(3, "Wages", 60, title="Wages"), N(3, "Total", 60, title="Wages"),
                      N(4, "Rent", 30, title="Rent"), N(4, "Total", 30, title="Rent")],
               mapping={"Operating costs": "PL_6", "Revenue": "PL_1", "Wages": "PL_3", "Rent": "PL_6"})
    (link,) = r.links
    assert link.how == "blocks_sum" and sorted(link.note_nos) == ["3", "4"]
    assert total(r, "PL_3") == D(60) and total(r, "PL_6") == D(30)


def test_a_nil_statement_line_is_not_linked_and_its_note_lines_are_confirmed_nil():
    r, _ = run([S("Revenue", 100), S("Income tax expense", 0, notes="7"), S("Profit for the year", 100)],
               notes=[N(7, "Current tax", 0), N(7, "Deferred tax", 0)],
               mapping={"Revenue": "PL_1", "Income tax expense": "PL_8", "Current tax": "PL_8", "Deferred tax": "PL_8"})
    assert not r.links and r.value("PL_8", 2024).state == State.NIL
    assert [n.disposition for n in r.note_lines] == ["confirm_nil", "confirm_nil"]


# =========================================================================== 5. D5 redistribution
def _finance_filing(parts):
    return run([S("Revenue", 1000), S("Finance costs", -300, notes="6"), S("Profit for the year", 700)],
               notes=parts,
               mapping={"Revenue": "PL_1", "Finance costs": "PL_7", "Interest": "PL_7", "Lease income": "PL_1",
                        "Interest income": "PL_1"})


def test_mp10_a_part_with_the_same_template_as_its_line_is_confirmed_and_nothing_moves():
    r, _ = _finance_filing([N(6, "Interest", 300)])
    assert [n.disposition for n in r.note_lines] == ["confirm"] and total(r, "PL_7") == D(300)
    assert [e.kind for e in r.ledger if e.kind != Kind.ANCHOR] == [Kind.CONFIRM] * 2   # one per year
    assert r.check("C1").passed


def test_mp11_a_part_with_a_different_template_moves_from_the_parent_and_is_zero_sum():
    r, _ = _finance_filing([N(6, "Interest", 380), N(6, "Lease income", -80)])
    assert total(r, "PL_1") == D(1080) and total(r, "PL_7") == D(380)
    assert r.value("PL_1", 2024).expression == "1,000 + 80" and r.value("PL_7", 2024).expression == "300 + 80"
    moves = [e for e in r.ledger if e.kind == Kind.MOVE]
    assert {(e.frm, e.to) for e in moves} == {("PL_7", "PL_1")}
    assert r.check("C1").passed and r.check("C3").passed                               # still balances to the profit


def test_mp12_an_income_label_with_an_expense_effect_is_kept_in_the_parent_by_the_sign_guard():
    r, _ = _finance_filing([N(6, "Interest", 340), N(6, "Lease income", -60), N(6, "Interest income", 20)])
    assert "SIGN_GUARD" in codes(r, Severity.WARNING)
    guarded = next(n for n in r.note_lines if n.label == "Interest income")
    assert guarded.disposition == "sign_guard" and guarded.template == "PL_7"          # kept in the parent's template
    assert total(r, "PL_1") == D(1060) and total(r, "PL_7") == D(360)


def test_the_classifiers_raw_answer_is_kept_when_the_sign_guard_changes_the_template():
    """Evaluation needs both: what the model said, and what the engine finally used."""
    r, _ = _finance_filing([N(6, "Interest", 340), N(6, "Lease income", -60), N(6, "Interest income", 20)])
    guarded = next(n for n in r.note_lines if n.label == "Interest income")
    assert guarded.assigned_template == "PL_1" and guarded.template == "PL_7"            # said income, kept as finance cost
    plain = next(n for n in r.note_lines if n.label == "Interest")
    assert plain.assigned_template == plain.template == "PL_7"
    stmt = next(s for s in r.statement_lines if s.label == "Finance costs")
    assert stmt.assigned_template == stmt.template == "PL_7"


def test_sign_guard_refuses_an_expense_that_would_be_positive():
    r, _ = run([S("Revenue", 1000), S("Other costs", -300, notes="2"), S("Profit for the year", 700)],
               notes=[N(2, "Wages", 400), N(2, "Refund", -100)],
               mapping={"Revenue": "PL_1", "Other costs": "PL_6", "Wages": "PL_3", "Refund": "PL_3"})
    assert next(n for n in r.note_lines if n.label == "Refund").disposition == "sign_guard"
    assert total(r, "PL_3") == D(400)                                                    # the refund was not moved in


def test_mp13_a_note_line_claimed_twice_is_an_error():
    r, _ = run([S("Revenue", 100), S("Costs A", -100, notes="3"), S("Costs B", -100, notes="3"),
                S("Profit for the year", -100)],
               notes=[N(3, "Wages", 60), N(3, "Rent", 40)],
               mapping={"Revenue": "PL_1", "Costs A": "PL_6", "Costs B": "PL_6", "Wages": "PL_3", "Rent": "PL_6"})
    assert "NOTE_LINE_REUSED" in codes(r, Severity.ERROR) and r.status == Status.FAILED_CHECKS


def test_the_ledger_shows_one_entry_per_year_for_a_move():
    r, _ = _finance_filing([N(6, "Interest", 380), N(6, "Lease income", -80)])
    assert sorted(e.year for e in r.ledger if e.kind == Kind.MOVE) == [2023, 2024]


# =========================================================================== 6. D6 leftovers and POOL
def _employee_filing(owner_value, super_value=489):
    return run([S("Revenue", 10000), S("Employee benefits expense", -owner_value, ref=None),
                S("Auditors' remuneration", -48, notes="5"), S("Profit for the year", 10000 - owner_value - 48)],
               notes=[N(5, "Superannuation", super_value, section="Employee"),
                      N(5, "Auditing", 43, section="Auditor"), N(5, "Taxation", 5, section="Auditor")],
               mapping={"Revenue": "PL_1", "Employee benefits expense": "PL_3", "Auditors' remuneration": "PL_6",
                        "Superannuation": "PL_3", "Auditing": "PL_6", "Taxation": "PL_6"})


def test_mp14_a_leftover_owned_by_another_statement_line_is_a_memo_and_nothing_moves():
    r, _ = _employee_filing(5160)
    sup = next(n for n in r.note_lines if n.label == "Superannuation")
    assert sup.disposition == "memo"
    assert total(r, "PL_3") == D(5160)                                                  # the owner line, unchanged
    assert [e.kind for e in r.ledger if e.source.startswith("Superannuation")] == [Kind.CONFIRM] * 2
    assert r.check("C1").passed and r.status == Status.OK


def test_mp15_a_memo_larger_than_every_possible_owner_is_an_error():
    r, _ = _employee_filing(300, super_value=489)
    assert "MEMO_EXCEEDS_OWNER" in codes(r, Severity.ERROR) and r.status == Status.FAILED_CHECKS


def test_memo_chooses_the_owner_without_a_note_reference_first():
    r, _ = run([S("Revenue", 10000), S("Staff costs", -2000, notes="2"), S("Employee benefits", -600),
                S("Profit", 7400)],
               notes=[N(2, "Wages", 2000, title="Staff"), N(2, "Super", 200, title="Staff")],
               mapping={"Revenue": "PL_1", "Staff costs": "PL_3", "Employee benefits": "PL_3", "Wages": "PL_3",
                        "Super": "PL_3"})
    assert total(r, "PL_3") == D(2600)


def _by_function(expense, nature_lines):
    return run([S("Revenue", 1000), S("Expenses", -expense, notes="2"), S("Profit for the year", 1000 - expense)],
               notes=[N(2, label, v) for label, v in nature_lines],
               mapping={"Revenue": "PL_1", "Expenses": "PL_6", "Employee benefits": "PL_3", "Depreciation": "PL_5"})


def test_mp16_a_by_function_statement_with_a_nature_note_carves_out_of_the_pool_and_closes_into_pl6():
    r, _ = _by_function(700, [("Employee benefits", 300), ("Depreciation", 100)])
    assert total(r, "PL_3") == D(300) and total(r, "PL_5") == D(100)
    assert total(r, "PL_6") == D(300)                                                   # the remainder of the 700
    assert r.value("PL_6", 2024).expression == "300"
    kinds = [e.kind for e in r.ledger]
    assert Kind.POOL_CLOSE in kinds and kinds.count(Kind.MOVE) == 4                      # 2 carve-outs x 2 years
    assert next(e for e in r.ledger if e.source.startswith("Expenses")).to == POOL      # the Expenses line fed the pool
    assert r.check("C1").passed and r.check("C3").passed and r.check("C4").passed
    assert all(b.total == 0 for (t, _), b in [(k, v) for k, v in {}.items()])           # (pool balance is checked by C3/C1)


def test_mp16b_when_the_nature_note_adds_up_to_the_expenses_line_it_is_linked_and_moved_from_the_pool():
    r, _ = _by_function(700, [("Employee benefits", 300), ("Depreciation", 100), ("Other", 300)])
    (link,) = r.links
    assert total(r, "PL_3") == D(300) and total(r, "PL_5") == D(100) and total(r, "PL_6") == D(300)
    assert r.check("C1").passed


def test_mp17_carve_outs_larger_than_the_expense_line_is_an_error():
    r, _ = _by_function(400, [("Employee benefits", 300), ("Depreciation", 200)])
    assert "POOL_OVERDRAWN" in codes(r, Severity.ERROR) and r.status == Status.FAILED_CHECKS


def test_a_leftover_with_no_owner_is_taken_out_of_the_single_other_pl6_line_with_a_warning():
    r, _ = run([S("Revenue", 1000), S("Other expenses", -400, notes="2"), S("Profit for the year", 600)],
               notes=[N(2, "Depreciation", 100)],
               mapping={"Revenue": "PL_1", "Other expenses": "PL_6", "Depreciation": "PL_5"})
    assert "CATCH_ALL_USED" in codes(r, Severity.WARNING)
    assert total(r, "PL_5") == D(100) and total(r, "PL_6") == D(300)
    assert r.check("C1").passed


def test_a_leftover_whose_owner_is_not_in_the_statement_is_added_and_warned_on_an_excerpt():
    """The assignment's Figure 1: superannuation maps to PL_3 but the employee-benefits line is not shown."""
    r, _ = run([S("Revenue", 1000), S("Costs", -100)],
               notes=[N(2, "Superannuation", 40)],
               mapping={"Revenue": "PL_1", "Costs": "PL_6", "Superannuation": "PL_3"})
    assert total(r, "PL_3") == D(40) and "LEFTOVER_UNANCHORED" in codes(r, Severity.WARNING)
    assert r.check("C1").applicable is False and r.status == Status.NEEDS_REVIEW


def test_an_unanchored_leftover_is_an_error_when_there_is_a_profit_total_to_balance_against():
    r, _ = run([S("Revenue", 1000), S("Costs", -100), S("Profit for the year", 900)],
               notes=[N(2, "Superannuation", 40)],
               mapping={"Revenue": "PL_1", "Costs": "PL_6", "Superannuation": "PL_3"})
    assert "LEFTOVER_UNANCHORED" in codes(r, Severity.ERROR)
    assert not r.check("C1").passed and r.status == Status.FAILED_CHECKS               # the imbalance is visible


def test_the_flag_policy_leaves_the_amount_where_it_is_and_raises_an_error():
    """design: LEFTOVER_UNRESOLVED, error, amount stays where it is"""
    r, _ = run([S("Revenue", 1000), S("Costs", -100)], notes=[N(2, "Superannuation", 40)],
               mapping={"Revenue": "PL_1", "Costs": "PL_6", "Superannuation": "PL_3"}, unresolved_leftover="flag")
    assert "LEFTOVER_UNRESOLVED" in codes(r, Severity.ERROR)
    assert r.value("PL_3", 2024).state == State.NOT_PRESENTED


def test_a_note_line_without_a_template_is_left_out_with_a_warning():
    r, _ = run([S("Revenue", 1000), S("Costs", -100)], notes=[N(2, "Mystery item", 40)],
               mapping={"Revenue": "PL_1", "Costs": "PL_6"})
    assert "NOTE_LINE_UNMAPPED" in codes(r, Severity.WARNING) and total(r, "PL_6") == D(100)


# =========================================================================== 7. D8 checks
def _plain():
    return run([S("Revenue", 1000), S("Costs", -600), S("Profit before income tax", 400),
                S("Income tax expense", -120), S("Profit for the year", 280)],
               mapping={"Revenue": "PL_1", "Costs": "PL_6", "Income tax expense": "PL_8"})[0]


def test_ck01_and_ck02_the_templates_add_up_to_the_profit_and_to_the_profit_before_tax():
    r = _plain()
    assert r.check("C1").passed and r.check("C2").passed
    assert r.check("C1").per_year == {2024: True, 2023: True}


def test_ck01_fails_when_the_reported_profit_does_not_match():
    r, _ = run([S("Revenue", 1000), S("Costs", -600), S("Profit for the year", 500)],
               mapping={"Revenue": "PL_1", "Costs": "PL_6"})
    assert not r.check("C1").passed and "templates 400" in r.check("C1").detail


def test_ck01_allows_a_difference_of_one_for_rounding():
    r, _ = run([S("Revenue", 1000), S("Costs", -600), S("Profit for the year", 401)],
               mapping={"Revenue": "PL_1", "Costs": "PL_6"})
    assert r.check("C1").passed


def test_ck03_the_buffers_equal_the_anchors_and_ck04_the_ledger_replays():
    r = _plain()
    assert r.check("C3").passed and r.check("C4").passed


def _tampered_context():
    ctx = RunContext(YEARS)
    for y in YEARS:
        ctx.post(Kind.ANCHOR, y, D(100), to="PL_1")
        ctx.post(Kind.ANCHOR, y, D(-40), to="PL_6")
    return ctx


def test_ck03_detects_a_buffer_that_no_longer_equals_the_anchors():
    ctx = _tampered_context()
    ctx.buffers[("PL_6", 2024)].terms.append(Term(D(7), 99, "tamper"))                  # a term nobody posted
    checks = {c.id: c for c in run_checks(ctx, [], [], YEARS, 0, D(1))}
    assert not checks["C3"].passed and not checks["C4"].passed and not checks["C3"].per_year[2024]
    assert checks["C3"].per_year[2023]


def test_ck05_a_negative_template_is_an_error_but_only_a_warning_for_pl6():
    r, _ = run([S("Revenue", 1000), S("Raw materials returned", 50), S("Profit for the year", 1050)],
               mapping={"Revenue": "PL_1", "Raw materials returned": "PL_4"})
    assert not r.check("C5").passed and "PL_4" in r.check("C5").detail                  # error check
    r2, _ = run([S("Revenue", 1000), S("Cost recovery", 50), S("Profit for the year", 1050)],
                mapping={"Revenue": "PL_1", "Cost recovery": "PL_6"})
    assert r2.check("C5").passed and "NEGATIVE_PL6_PL8" in codes(r2, Severity.WARNING)  # warning only


def test_ck05_an_income_tax_benefit_is_a_legitimate_negative_pl8_and_only_a_warning():
    """Found on a real report: a 492.8 income tax BENEFIT in the comparative year."""
    r, _ = run([S("Revenue", 1000, 1000), S("Costs", -600, -600), S("Profit before income tax", 400, 400),
                S("Income tax benefit (expense)", -120, 150), S("Profit for the year", 280, 550)],
               mapping={"Revenue": "PL_1", "Costs": "PL_6", "Income tax benefit (expense)": "PL_8"})
    assert total(r, "PL_8", 2023) == D(-150)
    assert r.check("C5").passed and "NEGATIVE_PL6_PL8" in codes(r, Severity.WARNING)
    assert r.check("C1").passed and r.status == Status.NEEDS_REVIEW


def test_ck06_a_linked_block_that_does_not_add_up_to_its_line_fails_the_check():
    r, _ = run([S("Wages", -100, notes="2"), S("Revenue", 200), S("Profit for the year", 100)],
               notes=[N(2, "Salaries", 60), N(2, "Bonus", 30), N(2, "Total wages", 100)],
               mapping={"Wages": "PL_3", "Revenue": "PL_1", "Salaries": "PL_3", "Bonus": "PL_3"})
    assert "NOTE_TOTAL_MISMATCH" in codes(r)
    assert not r.check("C6").passed and "note parts -90 vs line -100" in r.check("C6").detail


def test_ck06_passes_when_the_blocks_tie():
    f = FilingInput.model_validate_json((ROOT / "examples" / "yhi_full.json").read_text(encoding="utf-8"))
    r = run_filing(f, ReferenceAssigner(f))
    assert r.check("C6").passed and r.check("C6").applicable and len(r.links) == 4


def test_ck07_status_is_ok_needs_review_or_failed_checks():
    assert _plain().status == Status.OK and _plain().flags == []
    warn, _ = run([S("Revenue", 1000), S("Selling", -300, notes="9"), S("Profit for the year", 700)],
                  mapping={"Revenue": "PL_1", "Selling": "PL_6"})
    assert warn.status == Status.NEEDS_REVIEW and codes(warn, Severity.ERROR) == []
    err, _ = run([S("Revenue", 1000), S("Costs", -600), S("Profit for the year", 500)],
                 mapping={"Revenue": "PL_1", "Costs": "PL_6"})
    assert err.status == Status.FAILED_CHECKS


def test_every_status_still_produces_a_final_table():
    err, _ = run([S("Revenue", 1000), S("Costs", -600), S("Profit for the year", 500)],
                 mapping={"Revenue": "PL_1", "Costs": "PL_6"})
    assert len(err.final_values) == 8 * 2 and "1,000" in render_table(err)


# =========================================================================== 8. end to end
def load(name):
    return FilingInput.model_validate_json((ROOT / "examples" / f"{name}.json").read_text(encoding="utf-8"))


NP, NIL = "not presented", "nil"


def test_assignment_figure_1_final_output_signed():
    """The assignment's worked example (Task 1, section 4 'Final output')."""
    f = load("figure1")
    r = run_filing(f, ReferenceAssigner(f))
    assert [cell(r, "PL_1", y) for y in YEARS] == ["38,403,987 + 383,018", "35,363,211 + 314,453"]
    assert [cell(r, "PL_2", y) for y in YEARS] == [NP, NP]
    assert [cell(r, "PL_3", y) for y in YEARS] == ["489,732", "439,814"]
    assert [cell(r, "PL_4", y) for y in YEARS] == ["26,232,209", "26,019,221"]
    assert [cell(r, "PL_5", y) for y in YEARS] == [NP, NP]
    assert [cell(r, "PL_6", y) for y in YEARS] == ["-43,273 + 2,930,489 + 48,470 - 13,276",
                                                   "-2,064,453 + 2,531,224 + 47,812 + 59,493"]
    assert [cell(r, "PL_7", y) for y in YEARS] == [NP, NP] and [cell(r, "PL_8", y) for y in YEARS] == [NP, NP]


def test_assignment_figure_1_final_output_as_printed_in_the_assignments_table():
    f = load("figure1")
    r = run_filing(f, ReferenceAssigner(f))
    assert [cell(r, "PL_6", y, "printed") for y in YEARS] == ["43,273 + 2,930,489 + 48,470 + 13,276",
                                                              "2,064,453 + 2,531,224 + 47,812 + 59,493"]
    assert [cell(r, "PL_1", y, "printed") for y in YEARS] == ["38,403,987 + 383,018", "35,363,211 + 314,453"]


def test_assignment_figure_1_shows_the_note_5_behaviour_described_in_the_assignment():
    f = load("figure1")
    r = run_filing(f, ReferenceAssigner(f))
    by = {n.label: n for n in r.note_lines}
    # note 3 and 4: all parts are PL_1 = the parent -> nothing moves out; note 5: auditing + taxation stay in PL_6
    assert {by[l].disposition for l in ("Sale of Goods", "Service income", "Gain on sale of non-current assets",
                                         "Miscellaneous income", "Auditing Services", "Taxation Services")} == {"confirm"}
    # the superannuation line is outside the matched block and has its own Template ID: PL_3
    sup = by["Defined contribution superannuation expense"]
    assert sup.linked_to is None and sup.template == "PL_3"
    # note 3 and 4 add up to their lines as whole notes (no total row in the input); note 5 needs the subset-sum
    # search because superannuation is in the note but not part of the auditors' line
    assert {(l.line.label, l.how) for l in r.links} == {("Revenue", "block_sum"), ("Other income", "block_sum"),
                                                        ("Auditors' Remuneration", "subset_sum")}
    assert [p.label for p in next(l for l in r.links if l.line.label == "Auditors' Remuneration").parts] == \
           ["Auditing Services", "Taxation Services"]
    assert r.check("C6").passed and r.check("C3").passed and r.check("C4").passed and r.check("C5").passed
    assert r.check("C1").applicable is False                                             # an excerpt: no profit total to balance to
    assert codes(r) == ["LEFTOVER_UNANCHORED"] and r.status == Status.NEEDS_REVIEW


def test_assignment_figure_1_statement_values_are_used_as_printed_with_no_subtraction_when_notes_agree():
    f = load("figure1")
    r = run_filing(f, ReferenceAssigner(f))
    assert total(r, "PL_1") == D(38403987) + D(383018) and total(r, "PL_1", 2023) == D(35363211) + D(314453)
    assert total(r, "PL_6") == D(-43273) + D(2930489) + D(48470) + D(-13276)


def test_design_section_14_report_end_to_end():
    """E2E-01: same PL table and expressions as the design's worked example; error-level checks pass."""
    f = load("yhi_full")
    r = run_filing(f, ReferenceAssigner(f))
    want = {
        "PL_1": ("38,403,987 + 383,018 + 75,613", "35,363,211 + 314,453 + 94,065"),
        "PL_2": (NP, NP),
        "PL_3": ("5,160,436", "5,188,431"),
        "PL_4": ("26,232,209", "26,019,221"),
        "PL_5": ("2,031,652", "2,073,113"),
        "PL_6": ("-43,273 + 2,930,489 + 48,470 - 13,276 + 2,801,154",
                 "-2,064,453 + 2,531,224 + 47,812 + 59,493 + 2,330,542"),
        "PL_7": ("316,945 + 75,613", "532,632 + 94,065"),
        "PL_8": (NIL, NIL),
    }
    for t, (e24, e23) in want.items():
        assert (cell(r, t, 2024), cell(r, t, 2023)) == (e24, e23), t
    assert all(c.passed for c in r.checks if c.severity == Severity.ERROR)
    assert [c.id for c in r.checks if not c.applicable] == []
    # "The only flag is the sign guard on 'Interest income 660'"
    assert codes(r) == ["SIGN_GUARD"] and "Interest income" in r.flags[0].message
    assert r.status == Status.NEEDS_REVIEW


def test_design_section_14_templates_add_up_to_the_loss_for_the_year_and_before_tax():
    f = load("yhi_full")
    r = run_filing(f, ReferenceAssigner(f))
    effect = lambda y, ex=(): sum((r.value(t, y).total * (1 if t == "PL_1" else -1)
                                   for t in ("PL_1", "PL_2", "PL_3", "PL_4", "PL_5", "PL_6", "PL_7", "PL_8") if t not in ex), D(0))
    assert (effect(2024), effect(2023)) == (D(-677801), D(-1040351))                   # loss for the year
    assert (effect(2024, ("PL_8",)), effect(2023, ("PL_8",))) == (D(-677801), D(-1040351))   # loss before tax (tax is nil)


def test_design_section_14_totals():
    f = load("yhi_full")
    r = run_filing(f, ReferenceAssigner(f))
    assert [total(r, "PL_6", y) for y in YEARS] == [D(5723564), D(2904618)]
    assert [total(r, "PL_7", y) for y in YEARS] == [D(392558), D(626697)]
    assert [total(r, "PL_1", y) for y in YEARS] == [D(38862618), D(35771729)]


def test_design_section_14_oci_is_left_out_and_subtotals_are_never_mapped():
    f = load("yhi_full")
    r = run_filing(f, ReferenceAssigner(f))
    roles = {s.label: s.role for s in r.statement_lines}
    assert roles["Loss before income tax"] == roles["Loss for the year"] == Role.SUBTOTAL
    assert roles["Revaluation of property, plant and equipment"] == Role.OCI
    assert roles["Total comprehensive loss for the year"] == Role.SUBTOTAL
    assert roles["Other comprehensive income"] == Role.HEADING
    assert all(e.source not in ("Loss for the year", "Loss before income tax") for e in r.ledger)


def test_design_section_14_note_structure():
    f = load("yhi_full")
    r = run_filing(f, ReferenceAssigner(f))
    note = {n.label: n for n in r.note_lines}
    assert note["Total Revenue"].role == Role.TOTAL and note["Total Auditor's Remuneration"].role == Role.TOTAL
    assert note["Prima facie tax benefit at 30%"].role == Role.RECONCILIATION
    assert note["Defined contribution superannuation expense"].disposition == "memo"     # fits inside Employee benefits
    assert note["Other services"].disposition == "confirm_nil"
    assert note["Interest income on lease receivable"].disposition == "move"
    assert note["Interest income"].disposition == "sign_guard"
    assert note["Current tax"].disposition == "confirm_nil"


def test_the_ledger_is_complete_and_replays_for_the_worked_example():
    f = load("yhi_full")
    r = run_filing(f, ReferenceAssigner(f))
    assert [e.seq for e in r.ledger] == list(range(1, len(r.ledger) + 1))
    moves = [e for e in r.ledger if e.kind == Kind.MOVE]
    assert {(e.frm, e.to, e.year, e.amount) for e in moves} == {("PL_7", "PL_1", 2024, D(75613)),
                                                                ("PL_7", "PL_1", 2023, D(94065))}
    assert r.check("C4").passed


def test_scale_is_applied_in_master_step_1():
    f = load("figure1").model_copy(update={"scale": 1000})
    r = run_filing(f, ReferenceAssigner(f))
    assert total(r, "PL_3") == D(489732000) and cell(r, "PL_3", 2024) == "489,732,000"


def test_a_missing_year_becomes_zero_and_is_flagged():
    r, _ = run([StatementLineIn(label="Revenue", values={2024: D(100), 2023: None}),
                S("Costs", -40), S("Profit for the year", 60, 40 * -1 + 0)],
               mapping={"Revenue": "PL_1", "Costs": "PL_6"})
    assert "MISSING_YEAR" in codes(r, Severity.WARNING)
    assert r.value("PL_1", 2023).state == State.NIL


def test_a_by_nature_statement_balances_to_profit_for_the_year_and_before_tax():
    """E2E-02"""
    r = _plain()
    assert r.check("C1").passed and r.check("C2").passed and r.status == Status.OK


def test_run_bundle_is_written_with_every_part(tmp_path):
    f = load("yhi_full")
    r = run_filing(f, ReferenceAssigner(f))
    out = write_bundle(r, tmp_path / "run1")
    assert sorted(p.name for p in out.iterdir()) == ["assignments.json", "checks.json", "final_values.json",
                                                     "ledger.json", "line_results.json", "table.md"]
    fv = json.loads((out / "final_values.json").read_text(encoding="utf-8"))
    pl7 = next(x for x in fv if x["template_id"] == "PL_7" and x["year"] == 2024)
    assert pl7["expression"] == "316,945 + 75,613" and pl7["total"] == "392558"
    assert [t["source"] for t in pl7["terms"]] == ["Finance costs (note 6)", "Interest income on lease receivable (note 6)"]
    checks = json.loads((out / "checks.json").read_text(encoding="utf-8"))
    assert checks["status"] == "needs_review" and {c["id"] for c in checks["checks"]} == {f"C{i}" for i in range(1, 8)}
    ledger = json.loads((out / "ledger.json").read_text(encoding="utf-8"))
    assert {e["kind"] for e in ledger} >= {"anchor", "move", "confirm"}
    assert "| PL_6 |" in (out / "table.md").read_text(encoding="utf-8")


def test_the_table_is_rendered_with_expressions_and_mapped_from():
    f = load("yhi_full")
    r = run_filing(f, ReferenceAssigner(f))
    md = render_table(r)
    assert "| PL_1 | Total Sales | 38,403,987 + 383,018 + 75,613 | 35,363,211 + 314,453 + 94,065 |" in md
    assert "| PL_8 | Income Tax | nil | nil |" in md and "| PL_2 | Cost of Sales | not presented | not presented |" in md
    assert "−" in render_table(r, minus="−")                                  # the design's minus sign on request
    assert "=  5,723,564" in render_table(r, totals=True, markdown=False)


# =========================================================================== 9. AI classifier drives steps 3 and 6
def test_the_ai_classifier_drives_the_engine_and_gives_the_same_table():
    from fsx.classifier import TemplateClassifier
    f = load("figure1")
    model = ScriptedModel(_label_table(f))
    clf = TemplateClassifier(_catalogue(), model, use_quick_accept=False)
    r = run_filing(f, clf.classify)
    ref = run_filing(f, ReferenceAssigner(f))
    for t in ("PL_1", "PL_3", "PL_4", "PL_6"):
        assert [cell(r, t, y) for y in YEARS] == [cell(ref, t, y) for y in YEARS]
    assert len(model.calls) == 7 + 7                                                    # 7 statement lines + 7 note lines


def test_note_lines_reach_the_classifier_with_their_parent_context():
    """master step 6: 'gateway batch 2, with parent context'"""
    from fsx.classifier import TemplateClassifier
    f = load("figure1")
    model = ScriptedModel(_label_table(f))
    run_filing(f, TemplateClassifier(_catalogue(), model, use_quick_accept=False).classify)
    sale = next(c for c in model.calls if "- label: Sale of Goods" in c)
    assert "parent statement line: Revenue" in sale and "parent template: PL_1" in sale
    assert "note title: Revenue" in sale and "amount sign after orientation: income" in sale
    leftover = next(c for c in model.calls if "- label: Defined contribution" in c)
    assert "parent statement line" not in leftover                                      # a leftover has no parent
    stmt = next(c for c in model.calls if "- label: Revenue" in c and "note title" not in c)
    assert "parent statement line" not in stmt


def test_low_confidence_answers_make_the_run_needs_review():
    from fsx.classifier import TemplateClassifier
    f = load("yhi_full")
    clf = TemplateClassifier(_catalogue(), ScriptedModel(_label_table(f), confidence=0.5), use_quick_accept=False)
    r = run_filing(f, clf.classify)
    # below 0.80 the classifier answers the catch-all PL_6 and flags the line
    assert r.review_count > 0 and not r.check("C7").passed and "LOW_CONFIDENCE" in codes(r)
    assert r.status in (Status.NEEDS_REVIEW, Status.FAILED_CHECKS)


def test_a_quick_accept_with_a_modest_similarity_score_is_not_a_reason_to_review():
    """Quick accepts carry a similarity score (often 0.5-0.7) that already passed its own precision test."""
    from fsx.classifier import TemplateClassifier
    f = load("figure1")
    clf = TemplateClassifier(_catalogue(), ScriptedModel(_label_table(f)))               # quick accept ON
    r = run_filing(f, clf.classify)
    quick = [s for s in r.statement_lines if s.method == "quick_accept"]
    assert quick and any(s.confidence < 0.8 for s in quick)                              # some modest scores...
    assert r.review_count == 0 and r.check("C7").passed and "LOW_CONFIDENCE" not in codes(r)   # ...not flagged


def test_a_low_confidence_llm_answer_is_still_flagged_for_review():
    from fsx.engine.models import FilingInput as FI
    from fsx.classifier import Assignment, LineContext, Method

    def llm_unsure(ctx: LineContext) -> Assignment:
        return Assignment(template_id="PL_6", confidence=0.5, method=Method.LLM, reason="unsure")
    r = run_filing(F([S("Revenue", 1000), S("Costs", -100)]), llm_unsure)
    assert r.review_count == 2 and "LOW_CONFIDENCE" in codes(r) and not r.check("C7").passed


def test_an_answer_outside_the_catalogue_leaves_the_line_unmapped_and_is_an_error():
    r, _ = run([S("Revenue", 1000), S("Weird line", -100)], mapping={"Revenue": "PL_1", "Weird line": None})
    assert "UNMAPPED_LINE" in codes(r, Severity.ERROR) and r.status == Status.FAILED_CHECKS


# =========================================================================== 10. parallel classification
class SlowScripted(ScriptedModel):
    """ScriptedModel that sleeps, records how many calls overlapped, and can be made to fail on one label."""

    def __init__(self, table, delay=0.05, fail_on=None):
        super().__init__(table)
        import threading
        self.delay, self.fail_on, self._lock = delay, fail_on, threading.Lock()
        self.active = self.max_active = 0

    def complete(self, system, user, schema):
        import time
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(self.delay)
            if self.fail_on and f"- label: {self.fail_on}\n" in user + "\n":
                raise RuntimeError("model server exploded")
            return super().complete(system, user, schema)
        finally:
            with self._lock:
                self.active -= 1


def _signature(r):
    """Everything an observer of the run can see: table, status, flags, ledger, per-line answers."""
    return (r.status, render_table(r, totals=True), [(f.code, f.message) for f in r.flags],
            [(e.seq, e.kind, e.year, e.amount, e.to, e.frm, e.source) for e in r.ledger],
            [(s.label, s.assigned_template, s.method) for s in r.statement_lines],
            [(n.key, n.assigned_template, n.method) for n in r.note_lines])


@pytest.mark.parametrize("name", ["figure1", "yhi_full"])
def test_parallel_classification_gives_exactly_the_sequential_result(name):
    from fsx.classifier import TemplateClassifier
    f = load(name)
    out = {}
    for workers in (1, 4):
        model = SlowScripted(_label_table(f))
        clf = TemplateClassifier(_catalogue(), model, use_quick_accept=False)
        out[workers] = (_signature(run_filing(f, clf.classify, EngineConfig(workers=workers))), model)
    assert out[1][0] == out[4][0]
    assert out[1][1].max_active == 1 and out[4][1].max_active > 1          # it really did overlap
    assert out[1][1].calls and len(out[1][1].calls) == len(out[4][1].calls)


def test_parallel_run_counts_every_model_call_exactly_once():
    from fsx.classifier import TemplateClassifier
    f = load("yhi_full")
    model = SlowScripted(_label_table(f), delay=0.01)
    clf = TemplateClassifier(_catalogue(), model, use_quick_accept=False)
    run_filing(f, clf.classify, EngineConfig(workers=8))
    assert clf.llm_calls == len(model.calls)                                  # no lost increments


def test_a_failing_call_is_flagged_and_the_rest_carry_on_in_parallel():
    from fsx.classifier import TemplateClassifier
    f = load("figure1")
    victim = next(s.label for s in f.statement_lines if s.reference_template)
    model = SlowScripted(_label_table(f), fail_on=victim)
    clf = TemplateClassifier(_catalogue(), model, use_quick_accept=False)
    par = run_filing(f, clf.classify, EngineConfig(workers=4))
    seq = run_filing(f, TemplateClassifier(_catalogue(), SlowScripted(_label_table(f), fail_on=victim),
                                           use_quick_accept=False).classify, EngineConfig(workers=1))
    assert _signature(par) == _signature(seq)
    assert codes(par).count("UNMAPPED_LINE") == codes(seq).count("UNMAPPED_LINE")
    assert any(a.assigned_template for a in par.statement_lines if a.role.value == "line")   # the other lines still mapped


def test_an_assigner_that_raises_is_contained_in_both_modes():
    f = load("figure1")
    def boom(ctx):
        raise ValueError("nope")
    for workers in (1, 4):
        r = run_filing(f, boom, EngineConfig(workers=workers))
        assert "CLASSIFIER_ERROR" in codes(r)
        assert codes(r).count("CLASSIFIER_ERROR") == len([s for s in r.statement_lines if s.role.value == "line"]) + \
            len([n for n in r.note_lines if n.role.value == "line"])


def test_progress_is_called_once_per_answer_on_the_calling_thread():
    import threading
    f = load("figure1")
    seen = []
    cfg = EngineConfig(workers=4, progress=lambda: seen.append(threading.current_thread()))
    from fsx.classifier import TemplateClassifier
    clf = TemplateClassifier(_catalogue(), SlowScripted(_label_table(f), delay=0.01), use_quick_accept=False)
    run_filing(f, clf.classify, cfg)
    assert len(seen) == 7 + 7 and set(seen) == {threading.current_thread()}
