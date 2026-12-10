"""Shared fixtures. The tests directory is on sys.path, so the helper modules import by plain name."""
from __future__ import annotations

import sqlite3

import pytest

from classifier_helpers import catalogue


@pytest.fixture(scope="module")
def templates_db(tmp_path_factory):
    db = tmp_path_factory.mktemp("db") / "templates.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE template (template_id TEXT PRIMARY KEY, statement_type TEXT, "
                "name TEXT, description TEXT)")
    for t in ("PL", "BS"):
        con.executemany("INSERT INTO template VALUES (?,?,?,?)",
                        [(x.template_id, x.statement_type, x.name, x.description) for x in catalogue(t)])
    con.commit(); con.close()
    return db
