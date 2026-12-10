"""Web app: browse the sample database, run a filing, and watch the template movements.

    fsx-app

Tabs
  1 Database            the tables as stored (statement, notes, gold labels, extraction log and checks)
  2 Run                 run with the reference labels, or with the live AI classifier and watch each line arrive
  3 Final table         every template and year with the calculation behind it, checks, flags, status
  4 Template movements  the ledger replayed step by step: balances, where amounts moved, the terms of a template
  5 Lines and notes     what the engine decided for each statement line and note line
  6 AI vs gold          how the AI's answers and the resulting table compare with the reference labels
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from fsx.app import viz
from fsx.paths import DB_DIR, EXAMPLES_DIR, RESULTS_DIR
from fsx.engine import EngineConfig, FilingInput                                
from fsx.engine.db import has_filing_schema, load_filing, table_names           
from fsx.engine.evaluation import score_lines, summarise_scores, table_diffs    
from fsx.app.runner import (make_classifier, run_ai, run_gold, server_healthy, start_llama_server, 
                    stop_process, LLAMA_EXE, LLAMA_MODEL)

st.set_page_config(page_title="PL template calculation", page_icon=":material/account_balance:", layout="wide")

ROLE_COLOURS = {"subtotal": "#e8eef7", "total": "#e8eef7", "reconciliation": "#f3e5f5", "heading": "#f5f5f5", "oci": "#f5f5f5"}
ACTION_COLOURS = {"move": "#ffe0b2", "memo": "#e3f2fd", "sign_guard": "#e1bee7", "add": "#ffcdd2", "catch_all": "#fff9c4",
                  "memo_exceeds": "#ffcdd2", "unresolved": "#ffcdd2", "pool": "#ffe0b2", "confirm_nil": "#f1f8e9", "confirm": "#f1f8e9"}


# =========================================================================== state
def _discover() -> dict[str, Path]:
    found: dict[str, Path] = {}
    for db in sorted(DB_DIR.glob("*.db")) if DB_DIR.is_dir() else []:
        if has_filing_schema(db):
            found[f"Database: {db.name}"] = db
    for js in sorted(EXAMPLES_DIR.glob("*.json")) if EXAMPLES_DIR.is_dir() else []:
        if not js.stem.endswith("_eval"):
            found[f"Example: {js.name}"] = js
    return found


def _load(source: Path, uploaded) -> tuple[FilingInput, str]:
    if uploaded is not None:
        return FilingInput.model_validate_json(uploaded.getvalue().decode("utf-8")), f"uploaded {uploaded.name}"
    if source.suffix == ".db":
        return load_filing(source), source.name
    return FilingInput.model_validate_json(source.read_text(encoding="utf-8")), source.name


def _config() -> EngineConfig:
    return EngineConfig(unresolved_leftover=st.session_state.get("unresolved", "add"),
                        workers=int(st.session_state.get("workers", 1)))


ss = st.session_state
ss.setdefault("gold", None); ss.setdefault("ai", None); ss.setdefault("filing", None); ss.setdefault("label", "")
ss.setdefault("feed", []); ss.setdefault("server", None); ss.setdefault("ai_seconds", None); ss.setdefault("step", 0)

# =========================================================================== sidebar
sources = _discover()
with st.sidebar:
    st.title("PL template calculation")
    st.caption("Statement and note lines in, a balanced PL template table with its calculation out.")
    st.subheader("1 · Filing")
    choice = st.selectbox("Source", list(sources) + ["Upload a filing JSON"], index=0)
    uploaded = st.file_uploader("Filing JSON", type="json") if choice == "Upload a filing JSON" else None
    source_path = sources.get(choice)

    st.subheader("2 · Template assignment")
    assigner = st.radio("Who decides the template of each line?", ["Reference labels (gold)", "AI classifier (live)"],
                        help="Gold labels test the arithmetic on its own. The AI classifier is the real model.")
    if assigner.startswith("AI"):
        url = st.text_input("Model server URL", "http://127.0.0.1:8080/v1")
        model = st.text_input("Model name", "qwen-bf16")
        quick = st.checkbox("Quick accept (shortlist before the model)", True)
        up = server_healthy(url)
        st.write(":green[● model server ready]" if up else ":red[● model server not reachable]")
        if not up:
            can = LLAMA_EXE.exists() and LLAMA_MODEL.exists()
            if st.button("Start the local model server", disabled=not can, help=None if can else f"needs {LLAMA_EXE}"):
                ss["server"] = start_llama_server()
                st.info("Starting… give it a few seconds, then reload this panel.")
        elif ss["server"] is not None and st.button("Stop the model server I started"):
            stop_process(ss["server"]); ss["server"] = None
    st.subheader("3 · Options")
    mode = st.radio("Expressions", ["signed", "printed"], horizontal=True,
                    help="signed: every term keeps its sign (design). printed: as the assignment's table shows them.")
    ss["unresolved"] = st.radio("Leftover whose owner line is not in the statement", ["add", "flag"], horizontal=True,
                                help="add: put it in its own template with a warning (assignment's Figure 1). flag: leave it and raise an error.")
    ss["workers"] = st.number_input("Parallel model requests", min_value=1, max_value=32, value=1, step=1,
                                    help="How many lines are sent to the model server at the same time. Use at most "
                                         "the server's slots (the launcher script starts 8). The result is the same "
                                         "as with 1; only the waiting time changes.")
    run_clicked = st.button("Run", type="primary", width="stretch")


# =========================================================================== run
def _do_run() -> None:
    filing, label = _load(source_path, uploaded)
    ss["filing"], ss["label"], ss["feed"], ss["ai"], ss["ai_seconds"], ss["step"] = filing, label, [], None, None, 0
    ss["gold"] = run_gold(filing, _config())
    ss["active"] = "gold"
    if assigner.startswith("AI"):
        feed_box = st.session_state.get("_feed_box")
        clf = make_classifier(url, model, quick)
        t0 = time.perf_counter()

        def on_line(row: dict) -> None:
            ss["feed"].append(row)
            if feed_box is not None:
                feed_box.dataframe(pd.DataFrame(ss["feed"]), width="stretch", hide_index=True)
        ss["ai"], _ = run_ai(filing, clf, _config(), on_line)
        ss["ai_seconds"] = time.perf_counter() - t0
        ss["active"] = "ai"


if ss["gold"] is None and sources:                      # first visit: show the default filing straight away
    source_path = next(iter(sources.values()))
    try:
        _do_run()
    except Exception as exc:                            # noqa: BLE001
        st.error(f"Could not load {source_path}: {exc}")

tab_db, tab_run, tab_final, tab_moves, tab_lines, tab_ai = st.tabs(
    ["1 · Database", "2 · Run", "3 · Final table", "4 · Template movements", "5 · Lines and notes", "6 · AI vs gold"])

# =========================================================================== 1 database
with tab_db:
    st.subheader("The sample database")
    dbs = [p for p in sources.values() if p.suffix == ".db"]
    all_dbs = sorted(DB_DIR.glob("*.db")) if DB_DIR.is_dir() else []
    if not all_dbs:
        st.warning("No database found in db/. Build one with `python scripts/build_ausnet_db.py`.")
    else:
        db = st.selectbox("Database file", all_dbs, format_func=lambda p: p.name)
        names = table_names(db)
        views = ["Income statement (as printed)", "Notes (as printed)"] if has_filing_schema(db) else []
        pick = st.selectbox("Table", views + names)
        if pick == "Income statement (as printed)":
            df = viz.statement_view(db)
            st.caption("One row per line with the printed text of both years; bold marks the lines the report prints in bold.")
        elif pick == "Notes (as printed)":
            df = viz.notes_view(db)
            c1, c2 = st.columns(2)
            nos = c1.multiselect("Note", sorted(df["note_no"].unique()))
            text = c2.text_input("Search label or section")
            if nos:
                df = df[df["note_no"].isin(nos)]
            if text:
                m = df["label"].str.contains(text, case=False, na=False) | df["section"].fillna("").str.contains(text, case=False)
                df = df[m]
        else:
            df = viz.read_table(db, pick)
        st.dataframe(df, width="stretch", hide_index=True, height=480)
        st.caption(f"{len(df)} rows · {db.name} · {len(names)} tables: {', '.join(names)}")
        if "extraction_check" in names:
            chk = viz.read_table(db, "extraction_check")
            m1, m2, m3 = st.columns(3)
            m1.metric("Cross-foot checks", f"{int(chk['ok'].sum())} / {len(chk)}")
            m2.metric("Statement lines", len(viz.read_table(db, "statement_line")))
            m3.metric("Note lines", len(viz.read_table(db, "note_line")))

# =========================================================================== 2 run
with tab_run:
    st.subheader("Run")
    st.write(f"**Filing:** {ss['label'] or '—'}  ·  **Assignment:** {assigner}")
    feed_box = st.empty()
    ss["_feed_box"] = feed_box
    if run_clicked:
        if assigner.startswith("AI") and not server_healthy(url):
            st.error("The model server is not reachable. Start it (sidebar) or use the reference labels.")
        else:
            with st.status("Running…", expanded=True) as status:
                try:
                    _do_run()
                    status.update(label="Done", state="complete")
                except Exception as exc:                # noqa: BLE001
                    status.update(label=f"Failed: {exc}", state="error")
    if ss["feed"]:
        feed_box.dataframe(pd.DataFrame(ss["feed"]), width="stretch", hide_index=True)
    res = ss[ss.get("active", "gold")] if ss.get("gold") else None
    if res is not None:
        a, b, c, d = st.columns(4)
        a.metric("Status", res.status.value)
        b.metric("Checks passed", f"{sum(1 for k in res.checks if k.applicable and k.passed)} / {sum(1 for k in res.checks if k.applicable)}")
        c.metric("Flags", len(res.flags))
        d.metric("Ledger entries", len(res.ledger))
        if ss.get("ai_seconds"):
            st.caption(f"AI classification took {ss['ai_seconds']:.0f}s for {len(ss['feed'])} lines "
                       f"({sum(1 for r in ss['feed'] if r['method'] == 'llm')} model calls).")
        st.caption(f"Tolerance {res.tolerance} · {res.places if res.places is not None else 0} decimal place(s) · "
                   f"scale ×{res.scale} · years {', '.join(map(str, res.years))}")
    st.info("Pick **Reference labels** to test the arithmetic alone, or **AI classifier** to watch the model assign "
            "each line live (the first statement lines, then the note lines with their parent line as context).")

result = ss[ss.get("active", "gold")] if ss.get("gold") else None

# =========================================================================== 3 final table
with tab_final:
    if result is None:
        st.info("Run a filing first.")
    else:
        st.subheader("Final PL table" + ("  ·  AI-driven" if ss.get("active") == "ai" else "  ·  reference labels"))
        colour = {"ok": "green", "needs_review": "orange", "failed_checks": "red"}[result.status.value]
        st.markdown(f"Status: :{colour}[**{result.status.value}**]  ·  values in {result.currency}"
                    f"{'' if result.scale == 1 else f' ×{result.scale}'}")
        totals = st.toggle("Show the total beside each expression", True)
        st.dataframe(viz.final_table_df(result, mode, totals), width="stretch", hide_index=True)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Checks**")
            cd = viz.checks_df(result)
            st.dataframe(cd.style.map(lambda v: "background-color:#ffcdd2" if v == "FAIL" else "background-color:#c8e6c9" if v == "pass" else "",
                                      subset=["result"]), width="stretch", hide_index=True)
        with c2:
            st.markdown("**Flags**")
            fd = viz.flags_df(result)
            st.dataframe(fd.style.map(lambda v: "background-color:#ffcdd2" if v == "error" else "background-color:#fff9c4" if v == "warning" else "",
                                      subset=["severity"]), width="stretch", hide_index=True)
        st.download_button("Download this run (JSON)", json.dumps(result.to_dict(), indent=1), "run.json", "application/json")

# =========================================================================== 4 movements
with tab_moves:
    if result is None:
        st.info("Run a filing first.")
    else:
        st.subheader("Template movements")
        st.caption("The ledger of one year, applied entry by entry. **Anchor**: a statement line puts its value in its template. "
                   "**Confirm**: a note line agrees (nothing moves). **Move**: a note line belongs to a different template, so "
                   "its amount leaves the statement line's template and joins its own (zero-sum).")
        year = st.selectbox("Year", result.years, key="year")
        states = viz.replay(result, year)
        last = len(states) - 1
        if "step_slider" not in ss or ss["step_slider"] > last:      # before the slider exists: allowed
            ss["step_slider"] = last
        kinds = st.multiselect("Show only these kinds of step", ["anchor", "move", "confirm", "pool_close", "add"],
                               ["anchor", "move", "confirm", "pool_close", "add"], key="kinds")
        visible = [i for i, s in enumerate(states) if i == 0 or s["entry"]["kind"] in kinds]

        def _set(i: int) -> None:
            ss["step_slider"] = i
        b1, b2, b3, b4, b5, b6 = st.columns([1, 1, 1, 1, 1.4, 1.6])
        b1.button("⏮ Start", on_click=_set, args=(0,), width="stretch")
        b2.button("◀ Prev", on_click=lambda: _set(max(0, ss.get("step_slider", 0) - 1)), width="stretch")
        b3.button("Next ▶", on_click=lambda: _set(min(last, ss.get("step_slider", 0) + 1)), width="stretch")
        b4.button("⏭ End", on_click=_set, args=(last,), width="stretch")
        nxt_move = b5.button("Next MOVE", help="Jump to the next step that moved an amount between templates",
                             on_click=lambda: _set(next((i for i in range(ss.get("step_slider", 0) + 1, last + 1)
                                                         if states[i]["entry"]["kind"] == "move"), last)),
                             width="stretch")
        speed = b6.select_slider("Play speed", ["slow", "normal", "fast"], "normal", label_visibility="collapsed")
        step = st.slider("Step", 0, last, key="step_slider", help="Drag, or press Play to watch the table fill in.")
        left, right = st.columns([3, 2])
        chart_ph, caption_ph, table_ph = left.empty(), right.empty(), right.empty()

        def _render(i: int) -> None:
            s = states[i]
            chart_ph.plotly_chart(viz.balances_fig(states, i, result.places), width="stretch", key=f"bal{i}{time.time()}")
            caption_ph.markdown(f"**Step {i} of {last}**\n\n{viz.entry_caption(s['entry'], result.places)}"
                                + (f"\n\n_{s['entry']['reason']}_" if s["entry"] and s["entry"]["reason"] else ""))
            ex = pd.DataFrame([{"template": t, "calculation so far": s["expressions"][t] or "—",
                                "balance": float(s["totals"][t])} for t in s["totals"] if t != "POOL" or s["terms"][t]])
            table_ph.dataframe(ex, width="stretch", hide_index=True, height=330)

        if st.button("▶ Play from this step", type="primary"):
            delay = {"slow": 1.2, "normal": 0.5, "fast": 0.12}[speed]
            for i in [v for v in visible if v >= step] or [last]:
                _render(i)
                time.sleep(delay)
        else:
            _render(step)

        st.markdown("**Ledger up to this step**")
        ld = viz.ledger_df(result)
        ld = ld[(ld["year"] == year)].reset_index(drop=True)
        ld = ld.iloc[:step] if step else ld.iloc[:0]
        st.dataframe(ld.style.map(lambda v: f"background-color:{ {'move': '#ffe0b2', 'anchor': '#bbdefb', 'confirm': '#eeeeee', 'add': '#ffcdd2', 'pool_close': '#e1bee7'}.get(v, '') }",
                                  subset=["kind"]), width="stretch", hide_index=True, height=260)
        g1, g2 = st.columns(2)
        with g1:
            st.markdown("**Where each template's amount ended up**")
            ff = viz.flows_fig(result, year)
            if ff is None:
                st.write("Nothing anchored.")
            else:
                st.plotly_chart(ff, width="stretch")
                st.caption("Left: the template a statement line put the amount in. Right: where it finally sits. "
                           "Orange bands moved. Band widths use gross amounts (a recovery counts as its size).")
        with g2:
            st.markdown("**The terms behind one template**")
            tpl = st.selectbox("Template", [t for t in viz.PL_TEMPLATES], index=5, format_func=lambda t: f"{t}  {viz.PL_TEMPLATES[t]}")
            wf = viz.waterfall_fig(result, tpl, year)
            st.plotly_chart(wf, width="stretch") if wf is not None else st.write("This template has no terms.")

# =========================================================================== 5 lines and notes
with tab_lines:
    if result is None:
        st.info("Run a filing first.")
    else:
        st.subheader("What the engine decided")
        st.markdown("**Statement lines**  ·  *role*: line, subtotal (never mapped), heading, oci;  *rule*: which arithmetic found a subtotal")
        ldf = viz.line_results_df(result)
        st.dataframe(ldf.style.apply(lambda r: [f"background-color:{ROLE_COLOURS.get(r['role'], '')}"] * len(r), axis=1),
                     width="stretch", hide_index=True, height=420)
        st.markdown("**Links**  ·  which part of which note makes up each statement line, and the orientation sign applied to the note values")
        st.dataframe(viz.links_df(result), width="stretch", hide_index=True)
        st.markdown("**Note lines**")
        ndf = viz.note_results_df(result)
        f1, f2, f3 = st.columns(3)
        roles = f1.multiselect("Role", sorted(ndf["role"].unique()))
        acts = f2.multiselect("What happened", sorted(a for a in ndf["what happened"].unique() if a))
        notes_ = f3.multiselect("Note", sorted(ndf["note"].unique()))
        if roles: ndf = ndf[ndf["role"].isin(roles)]
        if acts: ndf = ndf[ndf["what happened"].isin(acts)]
        if notes_: ndf = ndf[ndf["note"].isin(notes_)]
        st.dataframe(ndf.style.apply(lambda r: [f"background-color:{ACTION_COLOURS.get(r['what happened'], ROLE_COLOURS.get(r['role'], ''))}"] * len(r), axis=1),
                     width="stretch", hide_index=True, height=480)
        st.caption("move = joined a different template · memo = inside a statement line, nothing moves · sign_guard = kept where it was "
                   "because the answer contradicted its sign · confirm = agrees with its statement line.")

# =========================================================================== 6 AI vs gold
with tab_ai:
    st.subheader("AI classifier against the reference labels")
    summary = diffs = None
    if ss.get("gold") is not None and ss.get("ai") is not None:
        rows = score_lines(ss["gold"], ss["ai"])
        summary, diffs = summarise_scores(rows), table_diffs(ss["gold"], ss["ai"])
        st.caption("From the run you just made.")
        gold_tbl, ai_tbl = ss["gold"], ss["ai"]
    else:
        saved = RESULTS_DIR / "ausnet_eval.json"
        if saved.exists():
            ev = json.loads(saved.read_text(encoding="utf-8"))
            c = ev["classification"]
            summary = {k: c[k] for k in ("lines_with_a_gold_template", "statement_lines", "note_lines", "by_method", "confusion",
                                         "wrong", "lines_without_a_gold_template")}
            diffs = ev["table_cells_that_differ"]
            st.caption("Saved result of the AusNet evaluation (Qwen2.5-1.5B on llama.cpp). Run the AI classifier from the sidebar "
                       "to produce a fresh one.")
        gold_tbl = ai_tbl = None
    if summary is None:
        st.info("No evaluation available. Run with the AI classifier, or build one with scripts/evaluate_filing.py.")
    else:
        s = summary["lines_with_a_gold_template"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Raw model answers correct", f"{s['correct']} / {s['n']}", f"{s['accuracy']:.0%}")
        m2.metric("After the sign guard", f"{s['correct_after_sign_guard']} / {s['n']}", f"{s['correct_after_sign_guard'] / s['n']:.0%}")
        m3.metric("Statement lines correct", f"{summary['statement_lines']['correct']} / {summary['statement_lines']['n']}")
        m4.metric("Note lines correct", f"{summary['note_lines']['correct']} / {summary['note_lines']['n']}")
        st.caption("Raw = what the model said. After the sign guard = what the engine finally used: the guard keeps a note line in its "
                   "statement line's template when the answer contradicts the line's sign, which corrects some wrong answers.")
        l, r_ = st.columns([2, 3])
        with l:
            st.markdown("**By method**")
            st.dataframe(pd.DataFrame([{"method": k, "correct": v["correct"], "of": v["n"], "share": f"{v['accuracy']:.0%}"}
                                       for k, v in summary["by_method"].items()]), hide_index=True, width="stretch")
            cf = viz.confusion_fig(summary["confusion"])
            if cf is not None:
                st.markdown("**Mistakes: gold label → model answer**")
                st.plotly_chart(cf, width="stretch")
        with r_:
            st.markdown("**Wrong answers**")
            wr = pd.DataFrame(summary["wrong"])
            if not wr.empty:
                keep = [c for c in ("where", "label", "gold", "ai", "after_guard", "method", "confidence") if c in wr.columns]
                st.dataframe(wr[keep].rename(columns={"ai": "model", "after_guard": "used after guard"}), hide_index=True,
                             width="stretch", height=380)
            if summary["lines_without_a_gold_template"]:
                st.caption("Lines with no gold template (not P&L amounts) cannot be answered correctly by a classifier that must pick "
                           "one of eight templates: " + ", ".join(x["label"] for x in summary["lines_without_a_gold_template"]))
        st.markdown(f"**Table cells that differ from the gold table: {len(diffs)}**")
        if diffs:
            dd = pd.DataFrame(diffs)
            dd["gold_total"] = dd["gold_total"].astype(float); dd["ai_total"] = dd["ai_total"].astype(float)
            st.dataframe(dd, hide_index=True, width="stretch")
        if gold_tbl is not None:
            a1, a2 = st.columns(2)
            a1.markdown("**Gold table**"); a1.dataframe(viz.final_table_df(gold_tbl, mode, False).drop(columns=["Mapped from"]), hide_index=True)
            a2.markdown("**AI-driven table**"); a2.dataframe(viz.final_table_df(ai_tbl, mode, False).drop(columns=["Mapped from"]), hide_index=True)
