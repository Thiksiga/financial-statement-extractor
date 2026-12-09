"""Build local SQLite databases from the case-study PDF's stage-2 JSON.

  db/templates.db - the PL_* / BS_* Template ID reference tables
  db/samples.db   - the worked example (Figure 1): statement, lines, note lines, final output

Reads out/<name>.stage2.json (produced by scripts/convert.py); tables are located by
their header row, not by position, so re-running convert.py does not break this.

Usage: python scripts/build_sample_db.py [stage2.json] [-o db/]
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
from pathlib import Path

DEFAULT_JSON = Path("out/AI Engineer _ Case Study.stage2.json")
SOURCE_FILE = "AI Engineer _ Case Study.pdf"

TEMPLATES_DDL = """
CREATE TABLE template (
    template_id    TEXT PRIMARY KEY,                       -- e.g. PL_1
    statement_type TEXT NOT NULL CHECK (statement_type IN ('PL','BS')),
    name           TEXT NOT NULL,
    description    TEXT NOT NULL
);
"""

SAMPLES_DDL = """
CREATE TABLE statement (
    statement_id   INTEGER PRIMARY KEY,
    source_file    TEXT NOT NULL,
    entity         TEXT NOT NULL,
    statement_name TEXT NOT NULL,
    period_end     TEXT NOT NULL,          -- as printed
    currency       TEXT NOT NULL,
    rounding       TEXT NOT NULL
);
CREATE TABLE statement_year (
    statement_id INTEGER NOT NULL REFERENCES statement,
    year         INTEGER NOT NULL,
    PRIMARY KEY (statement_id, year)
);
CREATE TABLE statement_line (
    line_id      INTEGER PRIMARY KEY,
    statement_id INTEGER NOT NULL REFERENCES statement,
    line_no      INTEGER NOT NULL,         -- order on the statement
    label        TEXT NOT NULL,
    notes_raw    TEXT,                     -- as printed, e.g. '3' or '3, 4'; NULL if none
    template_id  TEXT                      -- NULL = unmapped; refers to templates.db
);
CREATE TABLE statement_line_note (         -- one row per note a line links to
    line_id INTEGER NOT NULL REFERENCES statement_line,
    note_no TEXT NOT NULL,
    PRIMARY KEY (line_id, note_no)
);
CREATE TABLE statement_line_value (
    line_id  INTEGER NOT NULL REFERENCES statement_line,
    year     INTEGER NOT NULL,
    raw_text TEXT NOT NULL,                -- exactly as printed, e.g. '(26,232,209)'
    value    INTEGER,                      -- parsed; brackets = negative
    PRIMARY KEY (line_id, year)
);
CREATE TABLE note_line (
    note_line_id INTEGER PRIMARY KEY,
    statement_id INTEGER NOT NULL REFERENCES statement,
    note_no      TEXT NOT NULL,
    note_title   TEXT NOT NULL,
    label        TEXT NOT NULL,
    template_id  TEXT
);
CREATE TABLE note_line_value (
    note_line_id INTEGER NOT NULL REFERENCES note_line,
    year         INTEGER NOT NULL,
    raw_text     TEXT NOT NULL,
    value        INTEGER,
    PRIMARY KEY (note_line_id, year)
);
CREATE TABLE final_output (                -- expected result of the mapping
    statement_id  INTEGER NOT NULL REFERENCES statement,
    template_id   TEXT NOT NULL,
    template_name TEXT NOT NULL,
    year          INTEGER NOT NULL,
    calculation   TEXT,                    -- e.g. '38,403,987 + 383,018'; NULL if '-'
    value         INTEGER,                 -- evaluated calculation; NULL if '-'
    mapped_from   TEXT NOT NULL,
    PRIMARY KEY (statement_id, template_id, year)
);
"""


def parse_amount(raw: str) -> int | None:
    s = raw.strip()
    if s in ("", "-"):
        return None
    neg = s.startswith("(") and s.endswith(")")
    n = int(re.sub(r"[^\d]", "", s))
    return -n if neg else n


def eval_sum(expr: str) -> int | None:
    if expr.strip() in ("", "-"):
        return None
    return sum(int(p.replace(",", "")) for p in expr.split("+"))


def find_tables(doc: dict) -> list[list[list[str]]]:
    return [e["table"]["grid"] for p in doc["pages"] for e in p["elements"] if e["type"] == "table"]


def table_by_header(tables, header: list[str]):
    for g in tables:
        if g and g[0] == header:
            return g[1:]
    raise SystemExit(f"table with header {header} not found in stage-2 JSON")


def build(json_path: Path, out_dir: Path) -> None:
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    tables = find_tables(doc)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- templates.db
    tpl_hdr = ["Template ID", "Name", "What it means"]
    path = out_dir / "templates.db"
    path.unlink(missing_ok=True)
    con = sqlite3.connect(path)
    con.executescript(TEMPLATES_DDL)
    for g in tables:
        if g and g[0] == tpl_hdr:
            for tid, name, desc in g[1:]:
                con.execute("INSERT INTO template VALUES (?,?,?,?)", (tid, tid.split("_")[0], name, desc))
    con.commit()
    con.close()

    # ---- samples.db
    details = dict(table_by_header(tables, ["Field", "Value"]))
    lines = table_by_header(tables, ["Line on the statement", "Notes", "2024", "2023", "Template ID"])
    notes = table_by_header(tables, ["Note", "Line in the note", "2024", "2023", "Template ID"])
    final = table_by_header(tables, ["Template ID", "Template name", "2024", "2023", "Mapped from"])
    years = [int(y) for y in details["Financial years"].split(",")]   # [2024, 2023]

    path = out_dir / "samples.db"
    path.unlink(missing_ok=True)
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SAMPLES_DDL)
    sid = con.execute("INSERT INTO statement VALUES (NULL,?,?,?,?,?,?)", (
        SOURCE_FILE, details["Entity"], details["Statement"], details["Period end"],
        details["Currency"], details["Rounding"])).lastrowid
    con.executemany("INSERT INTO statement_year VALUES (?,?)", [(sid, y) for y in years])

    for n, (label, nref, v24, v23, tid) in enumerate(lines, start=1):
        nref = None if nref.strip() in ("", "-") else nref.strip()
        lid = con.execute("INSERT INTO statement_line VALUES (NULL,?,?,?,?,?)",
                          (sid, n, label, nref, tid or None)).lastrowid
        for note_no in (re.split(r"\s*,\s*", nref) if nref else []):
            con.execute("INSERT INTO statement_line_note VALUES (?,?)", (lid, note_no))
        for y, raw in zip(years, (v24, v23)):
            con.execute("INSERT INTO statement_line_value VALUES (?,?,?,?)", (lid, y, raw, parse_amount(raw)))

    for note, label, v24, v23, tid in notes:
        note_no, _, title = note.partition(" ")
        nid = con.execute("INSERT INTO note_line VALUES (NULL,?,?,?,?,?)",
                          (sid, note_no, title, label, tid or None)).lastrowid
        for y, raw in zip(years, (v24, v23)):
            con.execute("INSERT INTO note_line_value VALUES (?,?,?,?)", (nid, y, raw, parse_amount(raw)))

    for tid, name, c24, c23, src in final:
        for y, calc in zip(years, (c24, c23)):
            empty = calc.strip() in ("", "-")
            con.execute("INSERT INTO final_output VALUES (?,?,?,?,?,?,?)",
                        (sid, tid, name, y, None if empty else calc, eval_sum(calc), src))
    con.commit()
    con.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("json", nargs="?", type=Path, default=DEFAULT_JSON)
    ap.add_argument("-o", "--out", type=Path, default=Path("db"))
    a = ap.parse_args()
    build(a.json, a.out)


if __name__ == "__main__":
    main()
