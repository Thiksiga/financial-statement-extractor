"""The template catalogue script must produce exactly what the classifier loads."""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from build_templates_db import TEMPLATES, build          # noqa: E402
from utilities.classifier import load_templates          # noqa: E402


def test_the_catalogue_script_writes_sixteen_templates_the_classifier_can_load(tmp_path):
    db = build(tmp_path / "templates.db")
    pl, bs = load_templates("PL", db), load_templates("BS", db)
    assert [t.template_id for t in pl] == [f"PL_{i}" for i in range(1, 9)]
    assert [t.template_id for t in bs] == [f"BS_{i}" for i in range(1, 9)]
    assert pl[0].name == "Total Sales" and "revenue from sales" in pl[0].description
    assert pl[5].name == "Other Expenses" and bs[3].name == "Goodwill"


def test_rebuilding_replaces_the_file_instead_of_duplicating_rows(tmp_path):
    build(tmp_path / "t.db")
    build(tmp_path / "t.db")
    assert sqlite3.connect(tmp_path / "t.db").execute("SELECT count(*) FROM template").fetchone()[0] == 16


def test_it_matches_the_catalogue_already_in_the_repository_database():
    existing = ROOT / "db" / "templates.db"
    if not existing.exists():
        return
    rows = sqlite3.connect(existing).execute("SELECT template_id, name, description FROM template ORDER BY template_id").fetchall()
    assert rows == sorted(TEMPLATES)                                                    # same ids, names and descriptions
