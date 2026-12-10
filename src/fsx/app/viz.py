"""Data and figures for the web app. No Streamlit in here, so it can be tested on its own.

Tables  : database views, line results, note results, links, ledger, final table, checks, flags
Replay  : the ledger applied entry by entry, with the template balances after each entry
Figures : balances (bar chart per step), flows (where each template's anchored amount ended up),
          waterfall (the terms behind one template's value), confusion matrix (AI vs gold)
"""
from __future__ import annotations

import sqlite3
from decimal import Decimal
from pathlib import Path
from typing import Optional

import pandas as pd
import plotly.graph_objects as go

from fsx.engine.ledger import RunContext, expression, fmt
from fsx.engine.models import PL_TEMPLATES, POOL, Kind, Role, RunResult, State, display_sign
from fsx.engine.render import cell, mapped_from, total_cell

KIND_COLOURS = {"anchor": "#4c78a8", "move": "#f58518", "confirm": "#9aa0a6", "pool_close": "#b279a2", "add": "#e45756"}
TEMPLATE_COLOURS = {"PL_1": "#54a24b", "PL_2": "#4c78a8", "PL_3": "#72b7b2", "PL_4": "#9d755d", "PL_5": "#b279a2",
                    "PL_6": "#eeca3b", "PL_7": "#e45756", "PL_8": "#7f7f7f", POOL: "#bab0ac"}
NAMES = {**PL_TEMPLATES, POOL: "Pool (by-function expenses)"}


# =========================================================================== database views
def read_table(db_path: str | Path, name: str) -> pd.DataFrame:
    con = sqlite3.connect(str(db_path))
    try:
        return pd.read_sql_query(f'SELECT * FROM "{name}"', con)
    finally:
        con.close()


def _side_by_side(con: sqlite3.Connection, base_sql: str, value_sql: str, key: str) -> pd.DataFrame:
    """Base rows with one printed-text column per year. Done in plain Python (not a pivot) so rows with empty
    cells (no note reference, no section) are never dropped or multiplied."""
    base = pd.read_sql_query(base_sql, con)
    printed: dict[tuple, str] = {}
    years: set[int] = set()
    for row_id, year, text in con.execute(value_sql):
        printed[(row_id, year)] = text
        years.add(year)
    for y in sorted(years, reverse=True):
        base[str(y)] = [printed.get((i, y), "") for i in base[key]]
    return base


def statement_view(db_path: str | Path) -> pd.DataFrame:
    """The income statement as printed: one row per line with both years side by side."""
    con = sqlite3.connect(str(db_path))
    try:
        df = _side_by_side(
            con, "SELECT line_id, line_no, label, notes_raw AS notes, bold, gold_template, source_pdf_page AS pdf_page "
                 "FROM statement_line ORDER BY line_no",
            "SELECT line_id, year, raw_text FROM statement_line_value", "line_id")
    finally:
        con.close()
    df["bold"] = df["bold"].astype(bool)
    years = sorted([c for c in df.columns if c.isdigit()], reverse=True)
    return df[["line_no", "label", "notes"] + years + ["gold_template", "bold", "pdf_page"]]


def notes_view(db_path: str | Path) -> pd.DataFrame:
    con = sqlite3.connect(str(db_path))
    try:
        df = _side_by_side(
            con, "SELECT note_line_id AS id, note_no, note_title, section, label, bold, gold_template, "
                 "source_pdf_page AS pdf_page FROM note_line ORDER BY note_line_id",
            "SELECT note_line_id, year, raw_text FROM note_line_value", "id")
    finally:
        con.close()
    df["bold"] = df["bold"].astype(bool)
    years = sorted([c for c in df.columns if c.isdigit()], reverse=True)
    return df[["id", "note_no", "section", "label"] + years + ["gold_template", "bold", "pdf_page"]]


# =========================================================================== run results as tables
def _eff(d: dict) -> str:
    return " / ".join(fmt(v) if v is not None else "" for v in d.values()) if d else ""


def line_results_df(result: RunResult) -> pd.DataFrame:
    rows = []
    for s in result.statement_lines:
        rows.append({"line": s.line_no, "label": s.label, "notes": ", ".join(s.refs), "role": s.role.value,
                     "rule": s.subtotal_basis or "", "model answer": s.assigned_template or "",
                     "template used": s.template or "", "anchored in": s.anchored_to or "",
                     "method": s.method or "", "confidence": s.confidence,
                     **{str(y): s.raw.get(y) or fmt(v, "-", result.places) for y, v in s.values.items()}})
    return pd.DataFrame(rows)


def note_results_df(result: RunResult) -> pd.DataFrame:
    rows = []
    for n in result.note_lines:
        rows.append({"note": n.note_no, "section": n.section or "", "label": n.label, "role": n.role.value,
                     "model answer": n.assigned_template or "", "template used": n.template or "",
                     "what happened": n.disposition, "linked to line": str(n.linked_to) if n.linked_to else "",
                     "method": n.method or "", "confidence": n.confidence,
                     "effect": _eff({y: v for y, v in n.effect.items()}),
                     **{str(y): n.raw.get(y) or fmt(v, "-", result.places) for y, v in n.values.items()}})
    return pd.DataFrame(rows)


def links_df(result: RunResult) -> pd.DataFrame:
    return pd.DataFrame([{"statement line": l.line.label, "notes": ", ".join(l.note_nos), "found by": l.how,
                          "note lines used": len(l.parts), "orientation": " / ".join(f"{o:+d}" for o in l.orientation.values()),
                          "parts": "; ".join(p.label for p in l.parts)} for l in result.links])


def ledger_df(result: RunResult) -> pd.DataFrame:
    return pd.DataFrame([{"seq": e.seq, "kind": e.kind.value, "year": e.year, "amount": float(e.amount), "to": e.to or "",
                          "from": e.frm or "", "source": e.source, "reason": e.reason} for e in result.ledger])


def final_table_df(result: RunResult, mode: str = "signed", totals: bool = True) -> pd.DataFrame:
    rows = []
    for t, name in PL_TEMPLATES.items():
        row = {"ID": t, "Template": name}
        for y in result.years:
            c = cell(result, t, y, mode)
            row[str(y)] = f"{c}  =  {total_cell(result, t, y)}" if totals and c not in ("not presented", "nil") else c
        row["Mapped from"] = mapped_from(result, t)
        rows.append(row)
    return pd.DataFrame(rows)


def checks_df(result: RunResult) -> pd.DataFrame:
    return pd.DataFrame([{"check": c.id, "what": c.name, "result": "n/a" if not c.applicable else "pass" if c.passed else "FAIL",
                          "severity": c.severity.value, "detail": c.detail} for c in result.checks])


def flags_df(result: RunResult) -> pd.DataFrame:
    return pd.DataFrame([{"severity": f.severity.value, "code": f.code, "message": f.message, "where": f.where}
                         for f in result.flags], columns=["severity", "code", "message", "where"])


# =========================================================================== replay
def replay(result: RunResult, year: int) -> list[dict]:
    """The ledger of one year applied entry by entry. states[0] is the empty table; states[i] the table after the
    i-th entry of that year, with the entry itself, each template's balance and its expression so far."""
    ctx = RunContext(result.years)
    entries = [e for e in result.ledger if e.year == year]

    def snapshot(entry: Optional[dict]) -> dict:
        totals, exprs, terms = {}, {}, {}
        for (t, y), b in ctx.buffers.items():
            if y != year:
                continue
            totals[t] = b.total
            exprs[t] = b.expression(places=result.places) if b.terms else ""
            terms[t] = [(x.value, x.source) for x in b.terms]
        return {"entry": entry, "totals": totals, "expressions": exprs, "terms": terms}

    states = [snapshot(None)]
    for e in entries:
        ctx.post(e.kind, e.year, e.amount, e.to, e.frm, e.source, e.reason)
        states.append(snapshot({"seq": e.seq, "kind": e.kind.value, "amount": e.amount, "to": e.to, "from": e.frm,
                                "source": e.source, "reason": e.reason}))
    return states


def balances_fig(states: list[dict], step: int, places: Optional[int] = None) -> go.Figure:
    """Horizontal bars of every template's balance after `step` entries; the templates this entry touched are
    coloured by what happened to them (grew / shrank), the rest are grey."""
    cur, prev = states[step], states[max(step - 1, 0)]
    names = [t for t in list(PL_TEMPLATES) + ([POOL] if POOL in cur["totals"] and (cur["terms"][POOL]) else [])]
    values, colours, labels = [], [], []
    for t in names:
        v = float(cur["totals"][t])
        d = cur["totals"][t] - prev["totals"][t]
        values.append(v)
        colours.append("#2ca02c" if d > 0 and step else "#d62728" if d < 0 and step else TEMPLATE_COLOURS.get(t, "#999"))
        state = State.NOT_PRESENTED if not cur["terms"][t] else State.NIL if all(x == 0 for x, _ in cur["terms"][t]) else State.PRESENTED
        labels.append("not presented" if state == State.NOT_PRESENTED else "nil" if state == State.NIL
                      else f"{fmt(cur['totals'][t], '-', places)}")
    fig = go.Figure(go.Bar(y=[f"{t}  {NAMES[t]}" for t in names], x=values, orientation="h", marker_color=colours,
                           text=labels, textposition="outside", cliponaxis=False,
                           customdata=[cur["expressions"][t] for t in names],
                           hovertemplate="%{y}<br>%{customdata}<extra></extra>"))
    fig.update_layout(height=430, margin=dict(l=10, r=40, t=10, b=10), yaxis=dict(autorange="reversed"),
                      xaxis=dict(title="balance (costs shown positive)", zeroline=True), showlegend=False)
    return fig


def entry_caption(entry: Optional[dict], places: Optional[int] = None) -> str:
    if entry is None:
        return "Start: every template is empty."
    amt = fmt(entry["amount"], "-", places)
    if entry["kind"] == "anchor":
        return f"**ANCHOR** {amt} → **{entry['to']}**  ·  {entry['source']}"
    if entry["kind"] == "move":
        return f"**MOVE** {amt} from **{entry['from']}** → **{entry['to']}**  ·  {entry['source']}"
    if entry["kind"] == "confirm":
        return f"**CONFIRM** in {entry['to']}  ·  {entry['source']}  _(no value moves)_"
    if entry["kind"] == "pool_close":
        return f"**POOL CLOSE** {amt} from the pool → **{entry['to']}**"
    return f"**ADD** {amt} → **{entry['to']}**  ·  {entry['source']}  _(owner line not in the statement)_"


# =========================================================================== flows
def flow_table(result: RunResult, year: int) -> pd.DataFrame:
    """Where each template's anchored amount ended up: rows are (from anchored template, to final template)."""
    anchored: dict[str, Decimal] = {}
    moved: dict[tuple[str, str], Decimal] = {}
    for e in result.ledger:
        if e.year != year:
            continue
        if e.kind in (Kind.ANCHOR, Kind.ADD) and e.to:
            anchored[e.to] = anchored.get(e.to, Decimal(0)) + abs(e.amount)
        elif e.kind in (Kind.MOVE, Kind.POOL_CLOSE) and e.frm and e.to:
            moved[(e.frm, e.to)] = moved.get((e.frm, e.to), Decimal(0)) + abs(e.amount)
    rows = []
    for (a, b), v in moved.items():
        rows.append({"from": a, "to": b, "amount": float(v)})
    for t, v in anchored.items():
        stays = v - sum((m for (a, _), m in moved.items() if a == t), Decimal(0))
        if stays > 0:
            rows.append({"from": t, "to": t, "amount": float(stays)})
    return pd.DataFrame(rows, columns=["from", "to", "amount"])


def flows_fig(result: RunResult, year: int) -> Optional[go.Figure]:
    df = flow_table(result, year)
    if df.empty:
        return None
    left = sorted(set(df["from"]), key=lambda t: (t == POOL, t))
    right = sorted(set(df["to"]), key=lambda t: (t == POOL, t))
    nodes = [f"{t} (as anchored)" for t in left] + [f"{t} (final)" for t in right]
    idx_l = {t: i for i, t in enumerate(left)}
    idx_r = {t: len(left) + i for i, t in enumerate(right)}
    colours = [TEMPLATE_COLOURS.get(t, "#999") for t in left] + [TEMPLATE_COLOURS.get(t, "#999") for t in right]
    moved = df["from"] != df["to"]
    fig = go.Figure(go.Sankey(
        node=dict(label=nodes, color=colours, pad=18, thickness=16),
        link=dict(source=[idx_l[a] for a in df["from"]], target=[idx_r[b] for b in df["to"]], value=df["amount"],
                  color=["rgba(245,133,24,0.55)" if m else "rgba(150,150,150,0.30)" for m in moved],
                  customdata=[("MOVED" if m else "stays") for m in moved],
                  hovertemplate="%{source.label} → %{target.label}<br>%{value:,.1f} (%{customdata})<extra></extra>")))
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10))
    return fig


def waterfall_fig(result: RunResult, template: str, year: int) -> Optional[go.Figure]:
    terms = result.value(template, year).terms
    terms = [(v, s) for v, s in terms if v != 0]
    if not terms:
        return None
    total = sum((v for v, _ in terms), Decimal(0))
    fig = go.Figure(go.Waterfall(
        x=[s[:34] + ("…" if len(s) > 34 else "") for _, s in terms] + ["= value"],
        y=[float(v) for v, _ in terms] + [0], measure=["relative"] * len(terms) + ["total"],
        text=[fmt(v, "-", result.places) for v, _ in terms] + [fmt(total, "-", result.places)], textposition="outside",
        increasing=dict(marker=dict(color="#4c78a8")), decreasing=dict(marker=dict(color="#e45756")),
        totals=dict(marker=dict(color=TEMPLATE_COLOURS.get(template, "#999")))))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
    return fig


def confusion_fig(confusion: list[dict]) -> Optional[go.Figure]:
    if not confusion:
        return None
    ids = list(PL_TEMPLATES)
    z = [[0] * len(ids) for _ in ids]
    for c in confusion:
        if c["gold"] in ids and c["ai"] in ids:
            z[ids.index(c["gold"])][ids.index(c["ai"])] += c["n"]
    fig = go.Figure(go.Heatmap(z=z, x=ids, y=ids, colorscale="Reds", showscale=False, text=z, texttemplate="%{text}",
                               hovertemplate="gold %{y} → model %{x}: %{z}<extra></extra>"))
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="model answer",
                      yaxis_title="gold label", yaxis=dict(autorange="reversed"))
    return fig
