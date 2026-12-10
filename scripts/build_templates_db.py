"""Create db/templates.db: the PL_1..PL_8 and BS_1..BS_8 Template ID catalogue from the case study.

The classifier (utilities/classifier.py), the web app and the evaluation read the catalogue from this file.
`scripts/build_sample_db.py` also writes it, but only by reading the case-study PDF through Docling; this script
needs nothing but the standard library, so a fresh checkout can be set up in one second.

Usage: python scripts/build_templates_db.py [-o db/templates.db]
"""
from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TEMPLATES = [
    ("PL_1", "Total Sales", "All income of the company: revenue from sales plus any other income"),
    ("PL_2", "Cost of Sales", "Direct cost of the goods or services sold, when shown as one combined line"),
    ("PL_3", "Wages and Salaries", "Cost of employees: wages, salaries, superannuation and other staff benefits"),
    ("PL_4", "Raw Material not in Cost of Sales", "Raw materials and consumables used, when shown as a separate line"),
    ("PL_5", "Depreciation", "Wear and tear charged on physical assets such as plant and equipment"),
    ("PL_6", "Other Expenses", "Operating expenses that do not fit any other ID, such as selling, admin and audit costs"),
    ("PL_7", "Interest on Borrowings", "Interest paid on loans and other borrowings"),
    ("PL_8", "Income Tax", "Tax charged on the company's profit for the year"),
    ("BS_1", "Cash and Cash Equivalents", "Cash in hand and at bank, plus deposits that can be turned into cash quickly"),
    ("BS_2", "Trade Receivables", "Money owed to the company by customers for goods or services sold"),
    ("BS_3", "Plant and Machinery", "Machinery and equipment the company owns and uses to run the business"),
    ("BS_4", "Goodwill", "Extra amount paid when buying another business, above the value of its net assets"),
    ("BS_5", "Trade Payables", "Money the company owes to its suppliers"),
    ("BS_6", "Bank Liabilities (Current)", "Bank overdrafts and bank loans due within the next 12 months"),
    ("BS_7", "Share Capital", "Money shareholders have put into the company in exchange for shares"),
    ("BS_8", "Retained Earnings", "Profits kept in the company over the years (or losses built up)"),
]

DDL = """
CREATE TABLE template (
    template_id    TEXT PRIMARY KEY,                       -- e.g. PL_1
    statement_type TEXT NOT NULL CHECK (statement_type IN ('PL','BS')),
    name           TEXT NOT NULL,
    description    TEXT NOT NULL
);
"""


def build(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    con = sqlite3.connect(path)
    con.executescript(DDL)
    con.executemany("INSERT INTO template VALUES (?,?,?,?)", [(i, i.split("_")[0], n, d) for i, n, d in TEMPLATES])
    con.commit()
    con.close()
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--out", type=Path, default=ROOT / "db" / "templates.db")
    p = build(ap.parse_args().out)
    print(f"wrote {p}: {len(TEMPLATES)} templates (8 PL, 8 BS)")
