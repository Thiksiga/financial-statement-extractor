"""Tests for the web app (src/fsx/app/) and the modules behind it (src/fsx/engine/db.py, src/fsx/engine/evaluation.py).

Sections
  1. Database loader     - the engine reads the sample database directly
  2. Scoring             - AI vs gold, raw and after the sign guard
  3. Views and replay    - database views, the ledger replay, flows, waterfall, figures
  4. Runner              - the AI pass reports every line as it is classified
  5. The page            - headless clicks through the real Streamlit interface (streamlit.testing)

Run:  python -m pytest tests/test_app.py -v
"""
from __future__ import annotations

import json
import sys
from decimal import Decimal
from pathlib import Path

import pytest

from fsx.paths import REPO_ROOT as ROOT

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from fsx.app import viz
from fsx.engine import EngineConfig, FilingInput, ReferenceAssigner, run_filing
from fsx.engine.db import has_filing_schema, load_filing, table_names
from fsx.engine.evaluation import score_lines, summarise_scores, table_diffs
from fsx.engine.models import Kind
from engine_helpers import ScriptedModel, catalogue_for_engine as _catalogue, label_table as _label_table

DB = ROOT / "db" / "ausnet.db"
JSON_PATH = ROOT / "examples" / "ausnet.json"
pytestmark = pytest.mark.skipif(not DB.exists(), reason="db/ausnet.db not built (python scripts/build_ausnet_db.py)")


@pytest.fixture(scope="module")
def filing():
    return load_filing(DB)


@pytest.fixture(scope="module")
def gold(filing):
    return run_filing(filing, ReferenceAssigner(filing))


# =========================================================================== 1. database loader
def test_the_engine_reads_the_database_and_gets_the_same_filing_as_the_json():
    from_db = load_filing(DB)
    from_json = FilingInput.model_validate_json(JSON_PATH.read_text(encoding="utf-8"))
    assert from_db.model_dump() == from_json.model_dump()


def test_the_loaded_filing_has_exact_decimals_and_the_printed_text(filing):
    rev = next(s for s in filing.statement_lines if s.label == "Revenue")
    assert rev.values == {2024: Decimal("2290.5"), 2023: Decimal("2201.1")} and rev.raw[2024] == "2,290.5"
    miss = next(n for n in filing.note_lines if n.label == "Impairment (ii)")
    assert miss.values[2024] is None and 2024 not in miss.raw                           # absent from the 2024 table


def test_schema_detection_and_table_names():
    assert has_filing_schema(DB)
    assert {"statement_line", "note_line", "extraction_check", "extraction_log"} <= set(table_names(DB))
    templates = ROOT / "db" / "templates.db"
    if templates.exists():
        assert not has_filing_schema(templates)                                          # a catalogue, not a filing


def test_a_second_statement_id_that_does_not_exist_fails_loudly():
    with pytest.raises(TypeError):
        load_filing(DB, statement_id=99)


# =========================================================================== 2. scoring
def _ai_run(filing, answers: dict[str, str] | None = None, quick=False):
    from fsx.classifier import TemplateClassifier
    table = {**_label_table(filing), **(answers or {})}
    return run_filing(filing, TemplateClassifier(_catalogue(), ScriptedModel(table), use_quick_accept=quick).classify)


def test_a_perfect_model_scores_every_line_and_gives_the_same_table(filing, gold):
    ai = _ai_run(filing)
    rows = score_lines(gold, ai)
    s = summarise_scores(rows)["lines_with_a_gold_template"]
    assert s["correct"] == s["n"] == 54                                                  # every raw answer equals its label
    # ...but the sign guard overrides one correct answer: "Defined benefit net interest income" is labelled PL_6 (an
    # expense) yet is income inside the finance-costs note, so the engine keeps it in PL_7. The guard is applied to the
    # gold run as well, so the two tables agree.
    assert s["correct_after_sign_guard"] == 53
    assert [r["label"] for r in rows if r["gold"] is not None and not r["correct_after_guard"]] == ["Defined benefit net interest income"]
    assert table_diffs(gold, ai) == []


def test_scoring_compares_with_the_label_not_with_what_the_gold_run_finally_used(filing, gold):
    row = next(r for r in score_lines(gold, _ai_run(filing)) if r["label"] == "Defined benefit net interest income")
    assert row["gold"] == "PL_6" and gold.note_lines[next(i for i, n in enumerate(gold.note_lines) if n.label == row["label"])].template == "PL_7"


def test_a_wrong_answer_is_counted_raw_and_shows_in_the_table(filing, gold):
    ai = _ai_run(filing, {"Employee benefits expenses": "PL_6"})
    rows = score_lines(gold, ai)
    bad = [r for r in rows if r["gold"] is not None and not r["correct"]]
    assert [(r["label"], r["gold"], r["ai"]) for r in bad] == [("Employee benefits expenses", "PL_3", "PL_6")]
    s = summarise_scores(rows)
    assert s["lines_with_a_gold_template"]["correct"] == 53 and s["confusion"] == [{"gold": "PL_3", "ai": "PL_6", "n": 1}]
    cells = {(d["template"], d["year"]) for d in table_diffs(gold, ai)}
    assert ("PL_3", 2024) in cells and ("PL_6", 2023) in cells


def test_the_sign_guard_can_correct_a_raw_wrong_answer(filing, gold):
    ai = _ai_run(filing, {"Other revenue": "PL_6"})                                      # a revenue line called an expense
    row = next(r for r in score_lines(gold, ai) if r["label"] == "Other revenue")
    assert row["ai"] == "PL_6" and not row["correct"]                                    # the model was wrong...
    assert row["after_guard"] == "PL_1" and row["correct_after_guard"]                   # ...and the engine kept it in PL_1
    assert summarise_scores(score_lines(gold, ai))["lines_with_a_gold_template"]["correct_after_sign_guard"] == 53   # (see above)


def test_lines_with_no_gold_template_are_reported_apart(filing, gold):
    s = summarise_scores(score_lines(gold, _ai_run(filing)))
    assert {r["label"] for r in s["lines_without_a_gold_template"]} == {
        "Capital expenditure", "Electricity distribution (distribution licence)", "Gas distribution (distribution licence)"}
    assert s["all_lines"]["n"] == 57 and s["lines_with_a_gold_template"]["n"] == 54


def test_by_method_counts_add_up(filing, gold):
    s = summarise_scores(score_lines(gold, _ai_run(filing)))
    assert sum(v["n"] for v in s["by_method"].values()) == 54 and set(s["by_method"]) == {"llm"}


# =========================================================================== 3. views and replay
def test_database_views_keep_every_row_including_those_with_empty_cells():
    sv, nv = viz.statement_view(DB), viz.notes_view(DB)
    assert len(sv) == 22 and len(nv) == 59                                               # no dropped or multiplied rows
    assert list(sv.columns)[:5] == ["line_no", "label", "notes", "2024", "2023"]
    assert sv.loc[sv["label"] == "Employee benefits expenses", "notes"].isna().all()    # kept although it has no note
    assert nv.loc[nv["label"] == "Impairment (ii)", "2024"].iloc[0] == ""               # the missing cell is empty text
    assert nv.loc[nv["label"] == "Regulated revenue", "2023"].iloc[0] == "1,817.6"


def test_read_table_returns_any_table():
    assert len(viz.read_table(DB, "extraction_check")) == 34 and viz.read_table(DB, "extraction_check")["ok"].all()


def test_replay_applies_the_ledger_entry_by_entry(gold):
    states = viz.replay(gold, 2024)
    entries = [e for e in gold.ledger if e.year == 2024]
    assert len(states) == len(entries) + 1 and states[0]["entry"] is None
    assert all(v == 0 for v in states[0]["totals"].values())                             # starts empty
    assert [s["entry"]["seq"] for s in states[1:]] == [e.seq for e in entries]
    final = states[-1]["totals"]
    assert all(final[t] == gold.value(t, 2024).total for t in ("PL_1", "PL_3", "PL_6", "PL_7", "PL_8"))


def test_replay_shows_a_move_leaving_one_template_and_joining_another(gold):
    states = viz.replay(gold, 2024)
    i = next(i for i, s in enumerate(states) if s["entry"] and s["entry"]["kind"] == "move")
    before, after = states[i - 1]["totals"], states[i]["totals"]
    e = states[i]["entry"]
    assert e["from"] == "PL_7" and e["to"] == "PL_6"
    assert after["PL_7"] - before["PL_7"] == Decimal("-6.1") and after["PL_6"] - before["PL_6"] == Decimal("6.1")   # zero-sum
    assert states[i]["expressions"]["PL_7"].endswith("- 6.1")


def test_a_confirm_step_changes_no_balance(gold):
    states = viz.replay(gold, 2024)
    i = next(i for i, s in enumerate(states) if s["entry"] and s["entry"]["kind"] == "confirm")
    assert states[i]["totals"] == states[i - 1]["totals"]


def test_the_replay_of_each_year_is_independent(gold):
    s24, s23 = viz.replay(gold, 2024), viz.replay(gold, 2023)
    assert s24[-1]["totals"]["PL_8"] == Decimal("200.8") and s23[-1]["totals"]["PL_8"] == Decimal("-492.8")


def test_entry_captions_describe_each_kind():
    cap = viz.entry_caption
    assert cap(None) == "Start: every template is empty."
    assert "ANCHOR" in cap({"kind": "anchor", "amount": Decimal("5"), "to": "PL_1", "from": None, "source": "Revenue", "reason": ""})
    assert "from **PL_7** → **PL_6**" in cap({"kind": "move", "amount": Decimal("-6.1"), "to": "PL_6", "from": "PL_7", "source": "x", "reason": ""}, 1)
    assert "no value moves" in cap({"kind": "confirm", "amount": Decimal(1), "to": "PL_5", "from": None, "source": "x", "reason": ""})
    assert "POOL CLOSE" in cap({"kind": "pool_close", "amount": Decimal(1), "to": "PL_6", "from": "POOL", "source": "x", "reason": ""})
    assert "ADD" in cap({"kind": "add", "amount": Decimal(1), "to": "PL_3", "from": None, "source": "x", "reason": ""})


def test_balances_figure_colours_the_templates_the_step_touched(gold):
    states = viz.replay(gold, 2024)
    i = next(i for i, s in enumerate(states) if s["entry"] and s["entry"]["kind"] == "move")
    fig = viz.balances_fig(states, i, 1)
    colours = dict(zip([y.split()[0] for y in fig.data[0].y], fig.data[0].marker.color))
    assert colours["PL_6"] == "#2ca02c" and colours["PL_7"] == "#d62728"                 # grew / shrank
    assert colours["PL_3"] != "#2ca02c"
    texts = dict(zip([y.split()[0] for y in fig.data[0].y], fig.data[0].text))
    assert texts["PL_2"] == "not presented" and texts["PL_6"].endswith("1") is False


def test_the_start_step_is_all_empty_and_plain(gold):
    fig = viz.balances_fig(viz.replay(gold, 2024), 0, 1)
    assert set(fig.data[0].text) == {"not presented"} and not any(c in ("#2ca02c", "#d62728") for c in fig.data[0].marker.color)


def test_flow_table_shows_the_moved_amount_and_what_stays(gold):
    df = viz.flow_table(gold, 2024)
    moved = df[df["from"] != df["to"]]
    assert list(zip(moved["from"], moved["to"], moved["amount"].round(1))) == [("PL_7", "PL_6", 10.4)]
    stays = df.set_index("from")["amount"]
    assert round(float(df[(df["from"] == "PL_7") & (df["to"] == "PL_7")]["amount"].iloc[0]), 1) == 440.5   # 450.9 - 10.4
    assert round(float(stays["PL_3"]), 1) == 141.8


def test_flow_figure_and_missing_flows(gold):
    assert viz.flows_fig(gold, 2024) is not None
    empty = run_filing(FilingInput(years=[2024], statement_lines=[]), ReferenceAssigner(FilingInput(years=[2024], statement_lines=[])))
    assert viz.flows_fig(empty, 2024) is None and viz.flow_table(empty, 2024).empty


def test_waterfall_has_one_bar_per_term_and_a_total(gold):
    fig = viz.waterfall_fig(gold, "PL_7", 2024)
    assert list(fig.data[0].text) == ["450.9", "-6.1", "-1.5", "-2.8", "440.5"]
    assert fig.data[0].measure[-1] == "total"
    assert viz.waterfall_fig(gold, "PL_2", 2024) is None                                 # not presented: nothing to show


def test_confusion_figure_counts_the_mistakes():
    fig = viz.confusion_fig([{"gold": "PL_7", "ai": "PL_1", "n": 3}, {"gold": "PL_6", "ai": "PL_5", "n": 2}])
    z = fig.data[0].z
    ids = list(viz.PL_TEMPLATES)
    assert z[ids.index("PL_7")][ids.index("PL_1")] == 3 and z[ids.index("PL_6")][ids.index("PL_5")] == 2
    assert viz.confusion_fig([]) is None


def test_result_tables_have_the_expected_shape(gold):
    assert len(viz.line_results_df(gold)) == 22 and len(viz.note_results_df(gold)) == 59
    assert len(viz.links_df(gold)) == 5 and len(viz.ledger_df(gold)) == len(gold.ledger)
    ft = viz.final_table_df(gold)
    assert list(ft["ID"]) == list(viz.PL_TEMPLATES) and ft.loc[ft["ID"] == "PL_8", "2023"].iloc[0] == "-492.8  =  -492.8"
    assert viz.final_table_df(gold, "printed", False).loc[5, "2024"].startswith("136.0 + 265.3")
    assert set(viz.checks_df(gold)["result"]) == {"pass", "FAIL"} and len(viz.flags_df(gold)) == 10


def test_line_results_show_the_raw_model_answer_beside_the_template_used(filing):
    ai = _ai_run(filing, {"Other revenue": "PL_6"})
    nr = viz.note_results_df(ai)
    row = nr[nr["label"] == "Other revenue"].iloc[0]
    assert row["model answer"] == "PL_6" and row["template used"] == "PL_1" and row["what happened"] == "sign_guard"


# =========================================================================== 4. runner
def test_the_ai_pass_reports_every_classification_as_it_happens(filing):
    from fsx.app.runner import run_ai
    from fsx.classifier import TemplateClassifier
    seen = []
    clf = TemplateClassifier(_catalogue(), ScriptedModel(_label_table(filing)), use_quick_accept=False)
    result, rows = run_ai(filing, clf, EngineConfig(), on_line=seen.append)
    assert len(seen) == len(rows) == 57 and [r["#"] for r in rows] == list(range(1, 58))
    assert rows[0]["line"] == "Revenue" and rows[0]["where"] == "income statement" and rows[0]["template"] == "PL_1"
    linked = next(r for r in rows if r["line"] == "Regulated revenue")                  # part of the block that makes up Revenue
    assert linked["parent"] == "Revenue" and linked["where"] == "Segment results"
    leftover = next(r for r in rows if r["line"] == "At a point in time")               # a B.2 row outside that block
    assert leftover["parent"] == "" and leftover["where"] == "Revenue from contracts with customers"
    # even a perfect model must answer PL_6 for "Capital expenditure" (no template fits), which cannot sit inside any
    # PL_6 line: the engine reports it
    assert result.status.value == "failed_checks" and [f.code for f in result.flags if f.severity.value == "error"] == ["MEMO_EXCEEDS_OWNER"]


def test_the_gold_pass_matches_a_direct_engine_run(filing, gold):
    from fsx.app.runner import run_gold
    again = run_gold(filing)
    assert [e.to_dict() for e in again.ledger] == [e.to_dict() for e in gold.ledger]


# =========================================================================== 5. the page
@pytest.fixture()
def app():
    at = AppTest.from_file(str(ROOT / "src" / "fsx" / "app" / "streamlit_app.py"), default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _button(at, text):
    return next(b for b in at.button if text in b.label)


def test_the_page_opens_on_the_sample_database_with_the_reference_run(app):
    assert len(app.tabs) == 6
    m = {x.label: x.value for x in app.metric}
    assert m["Cross-foot checks"] == "34 / 34" and m["Statement lines"] == "22" and m["Note lines"] == "59"
    assert m["Status"] == "needs_review" and m["Checks passed"] == "6 / 7" and m["Flags"] == "10"


def test_the_final_table_is_shown_with_the_expressions(app):
    tables = [d.value for d in app.dataframe]
    final = next(t for t in tables if "Mapped from" in t.columns and "ID" in t.columns)
    assert final.loc[final["ID"] == "PL_7", "2024"].iloc[0] == "450.9 - 6.1 - 1.5 - 2.8  =  440.5"


def test_the_replay_slider_starts_at_the_end_and_the_step_buttons_move_it(app):
    last = app.slider[0].max
    assert app.slider[0].value == last == 54
    _button(app, "Start").click().run()
    assert app.slider[0].value == 0
    _button(app, "Next ▶").click().run()
    assert app.slider[0].value == 1
    _button(app, "Prev").click().run()
    assert app.slider[0].value == 0
    _button(app, "End").click().run()
    assert app.slider[0].value == last


def test_next_move_jumps_to_the_first_move_and_the_caption_says_so(app):
    _button(app, "Start").click().run()
    _button(app, "Next MOVE").click().run()
    states = viz.replay(run_filing(load_filing(DB), ReferenceAssigner(load_filing(DB))), 2024)
    first = next(i for i, s in enumerate(states) if s["entry"] and s["entry"]["kind"] == "move")
    assert app.slider[0].value == first
    assert any("MOVE" in m.value and "PL_7" in m.value for m in app.markdown)


def test_switching_the_year_replays_that_years_ledger(app):
    year = next(s for s in app.selectbox if s.label == "Year")
    year.set_value(2023).run()
    assert not app.exception
    n23 = len([e for e in run_filing(load_filing(DB), ReferenceAssigner(load_filing(DB))).ledger if e.year == 2023])
    assert app.slider[0].max == n23


def test_printed_mode_shows_unsigned_terms(app):
    next(r for r in app.sidebar.radio if r.label == "Expressions").set_value("printed").run()
    final = next(d.value for d in app.dataframe if "Mapped from" in d.value.columns and "ID" in d.value.columns)
    assert " + 1.8 + " in final.loc[final["ID"] == "PL_6", "2024"].iloc[0]


def test_the_database_tab_filters_notes(app):
    pick = next(s for s in app.selectbox if s.label == "Table")
    pick.set_value("Notes (as printed)").run()
    note_box = next(m for m in app.multiselect if m.label == "Note")
    note_box.set_value(["B.4"]).run()
    shown = [d.value for d in app.dataframe if "note_no" in d.value.columns][-1]
    assert len(shown) == 14 and set(shown["note_no"]) == {"B.4"}


def _use_stub_classifier(monkeypatch, healthy=True, answers=None):
    from fsx.app import runner
    from fsx.classifier import TemplateClassifier
    filing = load_filing(DB)

    def make(url, model, quick_accept=True, **kw):
        return TemplateClassifier(_catalogue(), ScriptedModel({**_label_table(filing), **(answers or {})}), use_quick_accept=False)
    monkeypatch.setattr(runner, "make_classifier", make)
    monkeypatch.setattr(runner, "server_healthy", lambda url: healthy)


def test_the_ai_run_shows_a_live_feed_and_the_comparison(monkeypatch):
    _use_stub_classifier(monkeypatch, answers={"Employee benefits expenses": "PL_6"})
    at = AppTest.from_file(str(ROOT / "src" / "fsx" / "app" / "streamlit_app.py"), default_timeout=120)
    at.run()
    next(r for r in at.sidebar.radio if r.label.startswith("Who decides")).set_value("AI classifier (live)").run()
    next(b for b in at.sidebar.button if b.label == "Run").click().run()
    assert not at.exception, [e.value for e in at.exception]
    feed = next(d.value for d in at.dataframe if {"#", "line", "template", "method"} <= set(d.value.columns))
    assert len(feed) == 57 and feed.iloc[0]["line"] == "Revenue"
    ai_cmp = {m.label: m.value for m in at.metric if m.label in ("Raw model answers correct", "After the sign guard")}
    assert ai_cmp["Raw model answers correct"] == "53 / 54"
    final = next(d.value for d in at.dataframe if "Mapped from" in d.value.columns and "ID" in d.value.columns)
    assert final.loc[final["ID"] == "PL_3", "2024"].iloc[0] == "not presented"          # the wrong answer shows in the table


def test_the_ai_run_refuses_politely_when_the_model_server_is_down(monkeypatch):
    _use_stub_classifier(monkeypatch, healthy=False)
    at = AppTest.from_file(str(ROOT / "src" / "fsx" / "app" / "streamlit_app.py"), default_timeout=120)
    at.run()
    next(r for r in at.sidebar.radio if r.label.startswith("Who decides")).set_value("AI classifier (live)").run()
    next(b for b in at.sidebar.button if b.label == "Run").click().run()
    assert not at.exception and any("not reachable" in e.value for e in at.error)


def test_the_saved_evaluation_is_shown_when_no_ai_run_was_made(app):
    saved = json.loads((ROOT / "results" / "ausnet_eval.json").read_text(encoding="utf-8"))
    m = {x.label: x.value for x in app.metric}
    s = saved["classification"]["lines_with_a_gold_template"]
    assert m["Raw model answers correct"] == f"{s['correct']} / {s['n']}" == "37 / 54"
    assert m["After the sign guard"] == "43 / 54"


# =========================================================================== legacy sample schema
def test_the_original_sample_schema_loads_with_defaults(tmp_path):
    """samples.db (no bold / scale / industry / gold_template columns) loads through the same loader."""
    import sqlite3
    db = tmp_path / "samples.db"
    con = sqlite3.connect(db)
    con.executescript("""
    CREATE TABLE statement (statement_id INTEGER PRIMARY KEY, source_file TEXT, entity TEXT, statement_name TEXT,
                            period_end TEXT, currency TEXT, rounding TEXT);
    CREATE TABLE statement_year (statement_id INTEGER, year INTEGER);
    CREATE TABLE statement_line (line_id INTEGER PRIMARY KEY, statement_id INTEGER, line_no INTEGER, label TEXT,
                                 notes_raw TEXT, template_id TEXT);
    CREATE TABLE statement_line_value (line_id INTEGER, year INTEGER, raw_text TEXT, value INTEGER);
    CREATE TABLE note_line (note_line_id INTEGER PRIMARY KEY, statement_id INTEGER, note_no TEXT, note_title TEXT,
                            label TEXT, template_id TEXT);
    CREATE TABLE note_line_value (note_line_id INTEGER, year INTEGER, raw_text TEXT, value INTEGER);
    INSERT INTO statement VALUES (1, 'f.pdf', 'Acme', 'P&L', '31 December 2024', 'AUD', 'No rounding');
    INSERT INTO statement_year VALUES (1, 2024), (1, 2023);
    INSERT INTO statement_line VALUES (1, 1, 1, 'Revenue', '3', 'PL_1');
    INSERT INTO statement_line_value VALUES (1, 2024, '100', 100), (1, 2023, '90', 90);
    INSERT INTO note_line VALUES (1, 1, '3', 'Revenue', 'Sale of goods', 'PL_1');
    INSERT INTO note_line_value VALUES (1, 2024, '100', 100), (1, 2023, '90', 90);
    """)
    con.commit(); con.close()
    assert has_filing_schema(db)
    f = load_filing(db)
    assert f.entity == "Acme" and f.years == [2024, 2023]
    assert f.statement_lines[0].reference_template == "PL_1" and f.statement_lines[0].bold is False
    assert f.note_lines[0].reference_template == "PL_1" and f.note_lines[0].section is None
    r = run_filing(f, ReferenceAssigner(f))
    assert r.value("PL_1", 2024).total == 100
