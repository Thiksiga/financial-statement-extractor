"""Build the AusNet sample database from tables read by hand out of "AUSNET PTY LTD.pdf".

Why by hand: the PDF's text layer is unusable (the fonts carry no character map, so every extractor returns
glyph codes), so the pages were rendered to images and read directly, with no OCR or table-extraction tool.
Every number below was typed from the rendered page; the cross-foot checks at the bottom re-add them, which
is how a mistyped figure would show up. PDF page = report page + 4.

Writes
  db/ausnet.db           statement + lines + note lines + gold labels + provenance + extraction log
  examples/ausnet.json   the same filing as an engine FilingInput (read back FROM the database)

Gold labels (`gold_template`) are my own reading of the PL template descriptions and have not been reviewed by
anyone else. NULL means "does not fit any PL template" (a subtotal, a reconciliation row, a balance-sheet
figure). They exist to score the AI classifier and to run the calculation with a known-good assignment.

Usage: python scripts/build_ausnet_db.py [--db db/ausnet.db] [--json examples/ausnet.json]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from decimal import Decimal as D
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
YEARS = (2024, 2023)

ENTITY = {
    "source_file": "AUSNET PTY LTD.pdf", "entity": "AusNet Pty Ltd", "acn": "603 317 559",
    "statement_name": "Consolidated income statement", "period_end": "31 December 2024",
    "currency": "AUD", "rounding": "$M, one decimal place", "scale": 1,
    "industry": "Electricity, gas, water and waste services",
}

# (label, notes_raw, 2024, 2023, bold, gold_template)            PDF page 18 (report page 14)
STATEMENT = [
    ("Revenue", "B.1, B.2", "2290.5", "2201.1", True, "PL_1"),
    ("Use of system and associated charges", None, "-136.0", "-116.6", False, "PL_6"),
    ("Easement and land tax", None, "-265.3", "-242.9", False, "PL_6"),
    ("Employee benefits expenses", None, "-141.8", "-146.2", False, "PL_3"),
    ("External maintenance and contractors' services", None, "-204.8", "-169.4", False, "PL_6"),
    ("Materials", None, "-8.2", "-21.2", False, "PL_4"),
    ("Information technology and communication costs", None, "-93.8", "-75.7", False, "PL_6"),
    ("Administrative expenses", None, "-52.3", "-37.0", False, "PL_6"),
    ("Service level payments", None, "-36.2", "-8.0", False, "PL_6"),
    ("Disposal of property, plant and equipment", None, "-11.3", "-8.5", False, "PL_6"),
    ("(Impairment) / reversal of impairment of non-financial assets", "C.4", "1.8", "-14.4", False, "PL_6"),
    ("Other expenses", None, "-68.0", "-80.9", False, "PL_6"),
    ("Total expenses excluding depreciation, amortisation, interest and tax", None, "-1015.9", "-920.8", True, None),
    ("Earnings before interest, tax, depreciation and amortisation", None, "1274.6", "1280.3", True, None),
    ("Depreciation and amortisation", "C.1, C.2", "-516.8", "-525.2", False, "PL_5"),
    ("Profit from operating activities", None, "757.8", "755.1", True, None),
    ("Finance income", "D.4", "37.5", "27.8", False, "PL_1"),
    ("Finance costs", "D.4", "-450.9", "-455.2", False, "PL_7"),
    ("Net finance costs", None, "-413.4", "-427.4", True, None),
    ("Profit before income tax", None, "344.4", "327.7", True, None),
    ("Income tax benefit (expense)", "B.4", "-200.8", "492.8", False, "PL_8"),
    ("Profit for the year", None, "143.6", "820.5", True, None),
]

# (note_no, note_title, section, label, 2024, 2023, bold, gold_template, pdf_page)
def N(no, title, section, label, v24, v23, bold=False, gold=None, page=0):
    return (no, title, section, label, v24, v23, bold, gold, page)


B1 = "Segment results"
B1S = "(b) Reportable segment financial information (Consolidated column)"
B2 = "Revenue from contracts with customers"
B4 = "Taxation"
RECON = "(a) Effective tax rate reconciliation"
TAXFX = RECON + " > Tax effect of amounts which are not (taxable)/deductible in calculating taxable income"
C1 = "Property, plant and equipment"
C2 = "Intangible assets"
C4 = "Impairment of non-current assets"
D4 = "Net finance costs"

NOTES = [
    # ---- B.1 segment results, Consolidated column (PDF 29). Two tables (2024, 2023) merged by row label.
    N("B.1", B1, B1S, "Regulated revenue", "1949.3", "1817.6", gold="PL_1", page=29),
    N("B.1", B1, B1S, "Excluded prescribed transmission revenue", "36.5", "36.0", gold="PL_1", page=29),
    N("B.1", B1, B1S, "Excluded negotiated transmission revenue", "28.1", "24.4", gold="PL_1", page=29),
    N("B.1", B1, B1S, "Unregulated infrastructure revenue", "94.6", "78.5", gold="PL_1", page=29),
    N("B.1", B1, B1S, "Customer contributions", "109.9", "115.3", gold="PL_1", page=29),
    N("B.1", B1, B1S, "Service revenue", "44.2", "62.4", gold="PL_1", page=29),
    N("B.1", B1, B1S, "Other revenue", "27.9", "66.9", gold="PL_1", page=29),
    N("B.1", B1, B1S, "Total segment revenue", "2290.5", "2201.1", bold=True, page=29),
    N("B.1", B1, B1S, "Segment network costs and taxes", "-401.3", "-359.5", gold="PL_6", page=29),
    N("B.1", B1, B1S, "Segment operating expenses", "-605.1", "-538.4", gold="PL_6", page=29),
    N("B.1", B1, B1S, "Segment disposal of fixed assets", "-11.3", "-8.5", gold="PL_6", page=29),
    N("B.1", B1, B1S, "Reversal of impairment of non-financial assets", "1.8", "-14.4", gold="PL_6", page=29),
    N("B.1", B1, B1S, "Segment result - EBITDA", "1274.6", "1280.3", bold=True, page=29),
    N("B.1", B1, B1S, "Lease interest income", "35.7", "25.6", gold="PL_1", page=29),
    N("B.1", B1, B1S, "EBITDAaL", "1310.3", "1305.9", bold=True, page=29),
    N("B.1", B1, B1S, "Depreciation and amortisation", "-516.8", "-525.2", gold="PL_5", page=29),
    N("B.1", B1, B1S, "Profit from operating activity", "757.8", "755.1", bold=True, page=29),
    N("B.1", B1, B1S, "Capital expenditure", "1323.7", "1086.9", gold=None, page=29),
    # ---- B.2 revenue from contracts with customers, Total column (PDF 30)
    N("B.2", B2, "Timing of recognition", "At a point in time", "182.9", "241.6", gold="PL_1", page=30),
    N("B.2", B2, "Timing of recognition", "Over time", "2103.6", "1955.5", gold="PL_1", page=30),
    N("B.2", B2, "Timing of recognition", "Revenue from contracts with customers", "2286.5", "2197.1", bold=True, page=30),
    N("B.2", B2, "Other income not in scope of AASB 15", "Operating lease income", "1.1", "0.8", gold="PL_1", page=30),
    N("B.2", B2, "Other income not in scope of AASB 15", "Income from government grants (v)", "2.9", "3.2", gold="PL_1", page=30),
    N("B.2", B2, "Other income not in scope of AASB 15", "Total revenue", "2290.5", "2201.1", bold=True, page=30),
    # ---- B.4 taxation (PDF 37)
    N("B.4", B4, RECON, "Profit before income tax", "344.4", "327.7", page=37),
    N("B.4", B4, RECON, "Tax at the Australian tax rate of 30.0% (2023: 30.0%)", "103.3", "98.3", page=37),
    N("B.4", B4, TAXFX, "Non-deductible impairment (Note C.1, C.2)", "-0.5", "4.3", page=37),
    N("B.4", B4, TAXFX, "Other non-deductible expenses", "2.9", "0.2", page=37),
    N("B.4", B4, TAXFX, "Prior year under / over", "90.1", "0.6", page=37),
    N("B.4", B4, TAXFX, "Settlement of ATO Matters (ii)", "5.0", "0", page=37),
    N("B.4", B4, TAXFX, "Re-measurement of DTA (i)", "0", "-596.2", page=37),
    N("B.4", B4, RECON, "Income tax (benefit) / expense", "200.8", "-492.8", bold=True, page=37),
    N("B.4", B4, "Consists of:", "Current tax", "-26.0", "1.0", gold="PL_8", page=37),
    N("B.4", B4, "Consists of:", "Prior year under/(over) provision - current tax", "-14.2", "0.6", gold="PL_8", page=37),
    N("B.4", B4, "Consists of:", "Deferred tax", "131.7", "-512.3", gold="PL_8", page=37),
    N("B.4", B4, "Consists of:", "Prior year (over)/under provision - deferred tax", "104.3", "17.9", gold="PL_8", page=37),
    N("B.4", B4, "Consists of:", "Settlement of ATO Matters (ii)", "5.0", "0", gold="PL_8", page=37),
    N("B.4", B4, "Consists of:", "Income tax (benefit) / expense", "200.8", "-492.8", bold=True, page=37),
    # ---- C.1 / C.2: only the rows that are P&L items of the movement schedules (Total column). The carrying
    # amounts, additions, transfers and disposals are balance-sheet movements and are left out (see extraction log).
    N("C.1", C1, "Movement in carrying amount (P&L rows)", "Depreciation expense", "-443.4", "-440.2", gold="PL_5", page=42),
    N("C.1", C1, "Movement in carrying amount (P&L rows)", "Reversal of impairment (i)", "0.3", "-0.3", gold="PL_6", page=42),
    N("C.2", C2, "Movement in carrying amount (P&L rows)", "Amortisation expense", "-73.4", "-85.0", gold="PL_5", page=44),
    N("C.2", C2, "Movement in carrying amount (P&L rows)", "Impairment (ii)", None, "-12.3", gold="PL_6", page=44),
    # ---- C.4: the only table in the note is a carrying-value table for indefinite-life licences, not P&L amounts
    N("C.4", C4, "Intangible assets with an indefinite life: carrying value", "Electricity distribution (distribution licence)", "117.2", "117.2", page=48),
    N("C.4", C4, "Intangible assets with an indefinite life: carrying value", "Gas distribution (distribution licence)", "237.3", "237.3", page=48),
    # ---- D.4 net finance costs (PDF 63)
    N("D.4", D4, "Finance income", "Interest income", "1.8", "2.2", gold="PL_1", page=63),
    N("D.4", D4, "Finance income", "Lease interest income (i)", "35.7", "25.6", gold="PL_1", page=63),
    N("D.4", D4, "Finance income", "Total finance income", "37.5", "27.8", bold=True, page=63),
    N("D.4", D4, "Finance costs (ii)", "Interest expense", "484.9", "455.2", gold="PL_7", page=63),
    N("D.4", D4, "Finance costs (ii)", "Interest expense - leases", "2.0", "2.0", gold="PL_7", page=63),
    N("D.4", D4, "Finance costs (ii)", "Other finance charges - cash", "6.1", "6.1", gold="PL_6", page=63),
    N("D.4", D4, "Finance costs (ii)", "Other finance charges - non-cash", "1.5", "15.1", gold="PL_6", page=63),
    N("D.4", D4, "Finance costs (ii)", "(Gain) / loss on fair value hedges", "4.2", "7.0", gold="PL_7", page=63),
    N("D.4", D4, "Finance costs (ii)", "(Gain) / loss on transactions not in a hedge relationship", "0.2", "1.0", gold="PL_7", page=63),
    N("D.4", D4, "Finance costs (ii)", "(Gain) / loss on hedge ineffectiveness", "-8.0", "0", gold="PL_7", page=63),
    N("D.4", D4, "Finance costs (ii)", "Unwind of discount on provisions", "2.8", "1.1", gold="PL_6", page=63),
    N("D.4", D4, "Finance costs (ii)", "Defined benefit net interest income", "-3.2", "-3.4", gold="PL_6", page=63),
    N("D.4", D4, "Finance costs (ii)", "Capitalised finance charges (iii)", "-39.6", "-28.9", gold="PL_7", page=63),
    N("D.4", D4, "Finance costs (ii)", "Total finance costs", "450.9", "455.2", bold=True, page=63),
    N("D.4", D4, "Finance costs (ii)", "Net finance costs", "413.4", "427.4", bold=True, page=63),
]

EXTRACTION_LOG = [
    ("method", "Tables were read by hand from page images (PDF text layer is glyph codes). No OCR, no convert.py, no Docling."),
    ("pages", "Income statement PDF p18; B.1 p29; B.2 p30; B.4 p37; C.1 p42-43 (landscape, rotated to read); C.2 p44; C.4 p48; D.4 p63."),
    ("units", "All values are $M printed to one decimal place; the report prints two year columns (31 December 2024, 31 December 2023)."),
    ("B.1", "Only the Consolidated column is kept of the six-column segment table (consolidated over segments, design assumption 4). The 2024 and 2023 tables are printed separately and merged by row label; the impairment row is labelled 'Reversal of impairment' in 2024 and 'Impairment' in 2023."),
    ("B.4", "The effective-tax-rate table and the 'Consists of:' breakdown share one heading. The five rows under 'Tax effect of amounts...' carry the section path '(a) Effective tax rate reconciliation > Tax effect...' so the reconciliation rule still applies (a heading row would otherwise replace the section and the rows would escape it). 'Consists of:' is treated as its own table, because it is the real breakdown of the statement line."),
    ("C.1/C.2", "Movement schedules: only the P&L rows of the Total column are kept (depreciation, amortisation, impairment). Carrying amounts, additions, transfers and disposals are balance-sheet movements. The 2024 C.2 table has no impairment row, so that cell is missing (NULL), not zero."),
    ("C.4", "The note has text and one table of carrying values (117.2, 237.3) for indefinite-life licences. There is no table that adds up to the statement line (1.8 / -14.4); the two rows are kept because they are the note's only numbers."),
    ("D.4", "Both finance-income and finance-cost sections and the closing 'Net finance costs' row are kept as printed. '-' printed means nil (stored as 0)."),
    ("not extracted", "Notes B.3, C.3, C.5, C.6, D.1-D.3, D.5-D.7, E, F: not referenced by the income statement. Employee benefits and the other expense lines carry no note reference. The separate statement of comprehensive income (p19) is not part of this table."),
    ("gold labels", "gold_template is my own judgement against the PL template descriptions; unreviewed. NULL = no PL template applies. Finance-cost parts that are not interest on borrowings (other finance charges, unwind of discount, defined benefit interest) are labelled PL_6; interest, leases interest, hedge items and capitalised interest PL_7."),
]


def raw_text(v: str | None) -> str:
    if v is None:
        return ""
    d = D(v)
    if d == 0:
        return "-"
    t = f"{abs(d):,.1f}"
    return f"({t})" if d < 0 else t


DDL = """
CREATE TABLE statement (
    statement_id INTEGER PRIMARY KEY, source_file TEXT NOT NULL, entity TEXT NOT NULL, acn TEXT,
    statement_name TEXT NOT NULL, period_end TEXT NOT NULL, currency TEXT NOT NULL, rounding TEXT NOT NULL,
    scale INTEGER NOT NULL, industry TEXT);
CREATE TABLE statement_year (statement_id INTEGER NOT NULL REFERENCES statement, year INTEGER NOT NULL,
    PRIMARY KEY (statement_id, year));
CREATE TABLE statement_line (
    line_id INTEGER PRIMARY KEY, statement_id INTEGER NOT NULL REFERENCES statement, line_no INTEGER NOT NULL,
    label TEXT NOT NULL, notes_raw TEXT, bold INTEGER NOT NULL, gold_template TEXT, source_pdf_page INTEGER NOT NULL);
CREATE TABLE statement_line_value (line_id INTEGER NOT NULL REFERENCES statement_line, year INTEGER NOT NULL,
    raw_text TEXT NOT NULL, value TEXT, PRIMARY KEY (line_id, year));
CREATE TABLE note_line (
    note_line_id INTEGER PRIMARY KEY, statement_id INTEGER NOT NULL REFERENCES statement, note_no TEXT NOT NULL,
    note_title TEXT NOT NULL, section TEXT, label TEXT NOT NULL, bold INTEGER NOT NULL, gold_template TEXT,
    source_pdf_page INTEGER NOT NULL);
CREATE TABLE note_line_value (note_line_id INTEGER NOT NULL REFERENCES note_line, year INTEGER NOT NULL,
    raw_text TEXT NOT NULL, value TEXT, PRIMARY KEY (note_line_id, year));
CREATE TABLE extraction_log (topic TEXT NOT NULL, note TEXT NOT NULL);
CREATE TABLE extraction_check (name TEXT NOT NULL, year INTEGER NOT NULL, expected TEXT NOT NULL, got TEXT NOT NULL,
    ok INTEGER NOT NULL);
"""


def build(db_path: Path) -> None:
    if db_path.exists():
        db_path.unlink()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    con.executescript(DDL)
    e = ENTITY
    con.execute("INSERT INTO statement VALUES (1,?,?,?,?,?,?,?,?,?)",
                (e["source_file"], e["entity"], e["acn"], e["statement_name"], e["period_end"], e["currency"],
                 e["rounding"], e["scale"], e["industry"]))
    con.executemany("INSERT INTO statement_year VALUES (1,?)", [(y,) for y in YEARS])
    for i, (label, notes, v24, v23, bold, gold) in enumerate(STATEMENT, 1):
        con.execute("INSERT INTO statement_line VALUES (?,1,?,?,?,?,?,18)", (i, i, label, notes, int(bold), gold))
        for y, v in zip(YEARS, (v24, v23)):
            con.execute("INSERT INTO statement_line_value VALUES (?,?,?,?)", (i, y, raw_text(v), v))
    for i, (no, title, section, label, v24, v23, bold, gold, page) in enumerate(NOTES, 1):
        con.execute("INSERT INTO note_line VALUES (?,1,?,?,?,?,?,?,?)", (i, no, title, section, label, int(bold), gold, page))
        for y, v in zip(YEARS, (v24, v23)):
            con.execute("INSERT INTO note_line_value VALUES (?,?,?,?)", (i, y, raw_text(v), v))
    con.executemany("INSERT INTO extraction_log VALUES (?,?)", EXTRACTION_LOG)

    # cross-foot: re-add what was typed; a mistyped figure shows up here
    def stm(label, y):
        return D(next(v for l, _, a, b, _, _ in STATEMENT if l == label for v in [(a, b)[YEARS.index(y)]]))

    def note(no, label, y):
        return D(next((a, b)[YEARS.index(y)] for n, _, _, l, a, b, _, _, _ in NOTES if n == no and l == label))

    checks = []
    for y in YEARS:
        lines = [l for l, *_ in STATEMENT]
        exp_lines = lines[1:12]                                    # the eleven expense lines under revenue
        checks += [
            ("statement: sum of the 11 expense lines = Total expenses", y, stm(lines[12], y), sum(stm(l, y) for l in exp_lines)),
            ("statement: revenue + total expenses = EBITDA", y, stm(lines[13], y), stm("Revenue", y) + stm(lines[12], y)),
            ("statement: EBITDA + D&A = profit from operating activities", y, stm(lines[15], y), stm(lines[13], y) + stm("Depreciation and amortisation", y)),
            ("statement: finance income + finance costs = net finance costs", y, stm("Net finance costs", y), stm("Finance income", y) + stm("Finance costs", y)),
            ("statement: operating profit + net finance = profit before tax", y, stm("Profit before income tax", y), stm("Profit from operating activities", y) + stm("Net finance costs", y)),
            ("statement: profit before tax + tax = profit for the year", y, stm("Profit for the year", y), stm("Profit before income tax", y) + stm("Income tax benefit (expense)", y)),
            ("B.1: the 7 revenue rows = Total segment revenue", y, note("B.1", "Total segment revenue", y), sum(note("B.1", l, y) for l in ["Regulated revenue", "Excluded prescribed transmission revenue", "Excluded negotiated transmission revenue", "Unregulated infrastructure revenue", "Customer contributions", "Service revenue", "Other revenue"])),
            ("B.1: revenue + 4 cost rows = EBITDA", y, note("B.1", "Segment result - EBITDA", y), note("B.1", "Total segment revenue", y) + sum(note("B.1", l, y) for l in ["Segment network costs and taxes", "Segment operating expenses", "Segment disposal of fixed assets", "Reversal of impairment of non-financial assets"])),
            ("B.1: EBITDA = statement EBITDA", y, stm(lines[13], y), note("B.1", "Segment result - EBITDA", y)),
            ("B.2: at a point + over time = revenue from contracts", y, note("B.2", "Revenue from contracts with customers", y), note("B.2", "At a point in time", y) + note("B.2", "Over time", y)),
            ("B.2: contracts + lease income + grants = Total revenue", y, note("B.2", "Total revenue", y), note("B.2", "Revenue from contracts with customers", y) + note("B.2", "Operating lease income", y) + note("B.2", "Income from government grants (v)", y)),
            ("B.2: Total revenue = statement Revenue", y, stm("Revenue", y), note("B.2", "Total revenue", y)),
            ("B.4: the 5 components = income tax (benefit)/expense", y, note("B.4", "Income tax (benefit) / expense", y), sum(note("B.4", l, y) for l in ["Current tax", "Prior year under/(over) provision - current tax", "Deferred tax", "Prior year (over)/under provision - deferred tax", "Settlement of ATO Matters (ii)"])),
            ("D.4: finance income parts = Total finance income", y, note("D.4", "Total finance income", y), note("D.4", "Interest income", y) + note("D.4", "Lease interest income (i)", y)),
            ("D.4: the 10 finance cost parts = Total finance costs", y, note("D.4", "Total finance costs", y), sum(note("D.4", l, y) for l in ["Interest expense", "Interest expense - leases", "Other finance charges - cash", "Other finance charges - non-cash", "(Gain) / loss on fair value hedges", "(Gain) / loss on transactions not in a hedge relationship", "(Gain) / loss on hedge ineffectiveness", "Unwind of discount on provisions", "Defined benefit net interest income", "Capitalised finance charges (iii)"])),
            ("D.4: costs - income = Net finance costs", y, note("D.4", "Net finance costs", y), note("D.4", "Total finance costs", y) - note("D.4", "Total finance income", y)),
            ("C.1 + C.2: depreciation + amortisation = statement D&A (sign aside)", y, -stm("Depreciation and amortisation", y), -(note("C.1", "Depreciation expense", y) + note("C.2", "Amortisation expense", y))),
        ]
    ok_all = True
    for name, y, expected, got in checks:
        ok = abs(expected - got) <= D("0.05")
        ok_all &= ok
        con.execute("INSERT INTO extraction_check VALUES (?,?,?,?,?)", (name, y, str(expected), str(got), int(ok)))
    con.commit()
    con.close()
    print(f"wrote {db_path}: {len(STATEMENT)} statement lines, {len(NOTES)} note lines, "
          f"{len(checks)} cross-foot checks, {'ALL PASS' if ok_all else 'SOME FAIL'}")
    if not ok_all:
        con = sqlite3.connect(db_path)
        for r in con.execute("SELECT name, year, expected, got FROM extraction_check WHERE ok = 0"):
            print("  MISMATCH:", r)
        raise SystemExit(1)


def export_json(db_path: Path, json_path: Path) -> None:
    """FilingInput JSON, read back from the database so the database is the single source."""
    con = sqlite3.connect(db_path)
    st = con.execute("SELECT entity, statement_name, period_end, currency, rounding, scale, industry FROM statement").fetchone()
    years = [r[0] for r in con.execute("SELECT year FROM statement_year ORDER BY year DESC")]

    def vals(table, key, row_id):
        out, raw = {}, {}
        for y, r, v in con.execute(f"SELECT year, raw_text, value FROM {table} WHERE {key} = ?", (row_id,)):
            out[str(y)] = None if v is None else float(D(v)) if D(v) != D(v).to_integral_value() else int(D(v))
            raw[str(y)] = r
        return out, raw

    def exact(v):                                    # keep one-decimal values exact in JSON text
        return v

    stmt = []
    for lid, no, label, notes, bold, gold in con.execute(
            "SELECT line_id, line_no, label, notes_raw, bold, gold_template FROM statement_line ORDER BY line_no"):
        v, r = vals("statement_line_value", "line_id", lid)
        stmt.append({"line_no": no, "label": label, "notes_raw": notes, "values": v, "raw": {k: t for k, t in r.items() if t},
                     "bold": bool(bold), "reference_template": gold})
    notes_out = []
    for nid, no, title, section, label, bold, gold in con.execute(
            "SELECT note_line_id, note_no, note_title, section, label, bold, gold_template FROM note_line ORDER BY note_line_id"):
        v, r = vals("note_line_value", "note_line_id", nid)
        notes_out.append({"note_no": no, "note_title": title, "section": section, "label": label, "values": v,
                          "raw": {k: t for k, t in r.items() if t}, "bold": bool(bold), "reference_template": gold})
    doc = {"entity": st[0], "statement_name": st[1], "period_end": st[2], "years": years, "currency": st[3],
           "rounding": st[4], "scale": st[5], "company": st[0], "industry": st[6],
           "statement_lines": stmt, "note_lines": notes_out}
    json_path.parent.mkdir(parents=True, exist_ok=True)
    # one decimal is exact in JSON; the engine parses numbers as Decimal
    json_path.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {json_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--db", type=Path, default=ROOT / "db" / "ausnet.db")
    ap.add_argument("--json", type=Path, default=ROOT / "examples" / "ausnet.json")
    a = ap.parse_args()
    build(a.db)
    export_json(a.db, a.json)
