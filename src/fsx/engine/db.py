"""Read a prepared filing straight from a SQLite database (the schema written by scripts/build_ausnet_db.py).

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
        entity, name, period, currency, rounding, scale, industry = con.execute(
            "SELECT entity, statement_name, period_end, currency, rounding, scale, industry FROM statement "
            "WHERE statement_id = ?", (statement_id,)).fetchone()
        years = [r[0] for r in con.execute(
            "SELECT year FROM statement_year WHERE statement_id = ? ORDER BY year DESC", (statement_id,))]
        statement = []
        for lid, no, label, notes, bold, gold in con.execute(
                "SELECT line_id, line_no, label, notes_raw, bold, gold_template FROM statement_line "
                "WHERE statement_id = ? ORDER BY line_no", (statement_id,)):
            v, r = _values(con, "statement_line_value", "line_id", lid)
            statement.append(StatementLineIn(line_no=no, label=label, notes_raw=notes, values=v, raw=r,
                                             bold=bool(bold), reference_template=gold))
        notes_out = []
        for nid, no, title, section, label, bold, gold in con.execute(
                "SELECT note_line_id, note_no, note_title, section, label, bold, gold_template FROM note_line "
                "WHERE statement_id = ? ORDER BY note_line_id", (statement_id,)):
            v, r = _values(con, "note_line_value", "note_line_id", nid)
            notes_out.append(NoteLineIn(note_no=no, note_title=title, section=section, label=label, values=v, raw=r,
                                        bold=bool(bold), reference_template=gold))
        return FilingInput(entity=entity, statement_name=name, period_end=period, years=years, currency=currency,
                           rounding=rounding, scale=scale, company=entity, industry=industry or "",
                           statement_lines=statement, note_lines=notes_out)
    finally:
        con.close()
