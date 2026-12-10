"""Read a prepared filing straight from a SQLite database.

Two schemas are understood: the full one written by scripts/build_ausnet_db.py, and the original sample schema
written by scripts/build_sample_db.py (no bold / scale / industry columns; the reference label column is
`template_id` instead of `gold_template`). Missing optional columns fall back to the engine's defaults.

    statement(1) ── statement_line ── statement_line_value (raw_text, value per year)
                 └─ note_line      ── note_line_value
    plus gold_template columns, source pages, extraction_log and extraction_check.

`load_filing(db)` returns the engine's FilingInput, so the database is what the calculation runs on.
"""
from __future__ import annotations

import sqlite3
from decimal import Decimal
from pathlib import Path

from fsx.engine.models import FilingInput, NoteLineIn, StatementLineIn


def table_names(db_path: str | Path) -> list[str]:
    con = sqlite3.connect(str(db_path))
    try:
        return [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    finally:
        con.close()


def has_filing_schema(db_path: str | Path) -> bool:
    return {"statement", "statement_line", "statement_line_value", "note_line", "note_line_value"} <= set(table_names(db_path))


def _columns(con: sqlite3.Connection, table: str) -> set[str]:
    return {r[1] for r in con.execute(f"PRAGMA table_info({table})")}


def _pick(cols: set[str], *names: str) -> str:
    """The first of `names` the table has, as a SQL expression; NULL when none exists."""
    return next((n for n in names if n in cols), "NULL")


def _values(con: sqlite3.Connection, table: str, key: str, row_id: int) -> tuple[dict[int, Decimal | None], dict[int, str]]:
    values: dict[int, Decimal | None] = {}
    raw: dict[int, str] = {}
    for year, text, value in con.execute(f"SELECT year, raw_text, value FROM {table} WHERE {key} = ?", (row_id,)):
        values[year] = None if value is None else Decimal(value)
        if text:
            raw[year] = text
    return values, raw


def load_filing(db_path: str | Path, statement_id: int = 1) -> FilingInput:
    con = sqlite3.connect(str(db_path))
    try:
        sc = _columns(con, "statement")
        row = con.execute(
            f"SELECT entity, statement_name, period_end, currency, rounding, {_pick(sc, 'scale')}, "
            f"{_pick(sc, 'industry')} FROM statement WHERE statement_id = ?", (statement_id,)).fetchone()
        entity, name, period, currency, rounding, scale, industry = row
        years = [r[0] for r in con.execute(
            "SELECT year FROM statement_year WHERE statement_id = ? ORDER BY year DESC", (statement_id,))]
        lc, nc = _columns(con, "statement_line"), _columns(con, "note_line")
        statement = []
        for lid, no, label, notes, bold, gold in con.execute(
                f"SELECT line_id, line_no, label, notes_raw, {_pick(lc, 'bold')}, {_pick(lc, 'gold_template', 'template_id')} "
                "FROM statement_line WHERE statement_id = ? ORDER BY line_no", (statement_id,)):
            v, r = _values(con, "statement_line_value", "line_id", lid)
            statement.append(StatementLineIn(line_no=no, label=label, notes_raw=notes, values=v, raw=r,
                                             bold=bool(bold), reference_template=gold))
        notes_out = []
        for nid, no, title, section, label, bold, gold in con.execute(
                f"SELECT note_line_id, note_no, note_title, {_pick(nc, 'section')}, label, {_pick(nc, 'bold')}, "
                f"{_pick(nc, 'gold_template', 'template_id')} FROM note_line "
                "WHERE statement_id = ? ORDER BY note_line_id", (statement_id,)):
            v, r = _values(con, "note_line_value", "note_line_id", nid)
            notes_out.append(NoteLineIn(note_no=no, note_title=title, section=section, label=label, values=v, raw=r,
                                        bold=bool(bold), reference_template=gold))
        return FilingInput(entity=entity, statement_name=name, period_end=period, years=years, currency=currency,
                           rounding=rounding, **({"scale": scale} if scale is not None else {}), company=entity,
                           industry=industry or "",
                           statement_lines=statement, note_lines=notes_out)
    finally:
        con.close()
