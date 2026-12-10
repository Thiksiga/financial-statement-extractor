"""The template catalogue: loading it from templates.db and the answer schema built from it.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from fsx.core.types import Template
from pathlib import Path
from pydantic import BaseModel, ConfigDict, Field, create_model
from typing import Literal


DEFAULT_TEMPLATES_DB = Path("db/templates.db")


def build_answer_model(allowed_ids: list[str]) -> type[BaseModel]:
    """The answer schema: template ID is an enum of the allowed IDs; nothing else is accepted.

    The same JSON schema is sent to the server for guided decoding, and the reply is
    validated against it again before it is used (CL-01, CL-08).
    """
    id_type = Literal[tuple(allowed_ids)]  # type: ignore[valid-type]
    return create_model(
        "TemplateAnswer",
        __config__=ConfigDict(extra="forbid"),
        template_id=(id_type, ...),
        confidence=(float, Field(ge=0, le=1)),
        reason=(str, Field(max_length=300)),
    )


# --------------------------------------------------------------------------- catalogue
def load_templates(table: str, db_path: Path | str = DEFAULT_TEMPLATES_DB) -> list[Template]:
    """Read one table's catalogue (PL_* or BS_*) from templates.db - the 'table code' switch."""
    con = sqlite3.connect(str(db_path))
    try:
        rows = con.execute(
            "SELECT template_id, statement_type, name, description FROM template "
            "WHERE statement_type = ? ORDER BY template_id", (table,)).fetchall()
    finally:
        con.close()
    if not rows:
        raise ValueError(f"no templates for table {table!r} in {db_path}")
    return [Template(template_id=r[0], statement_type=r[1], name=r[2], description=r[3])
            for r in rows]


def catalogue_version(templates: list[Template]) -> str:
    blob = json.dumps([t.model_dump() for t in templates], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]
