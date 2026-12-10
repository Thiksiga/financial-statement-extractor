"""Builders and doubles shared by the engine tests."""
from __future__ import annotations

import json
from decimal import Decimal

from fsx.engine import EngineConfig, FilingInput, MappingAssigner, run_filing
from fsx.engine.models import NoteLineIn, StatementLineIn

D = Decimal
YEARS = [2024, 2023]


# =========================================================================== 1. builders
def S(label, v24, v23=None, notes=None, ref=None, bold=False, rule=False):
    v23 = v24 if v23 is None and v24 is not None else v23
    return StatementLineIn(label=label, notes_raw=notes, values={2024: v24, 2023: v23}, bold=bold,
                           rule_above=rule, reference_template=ref,
                           raw={2024: "" if v24 is None else str(v24), 2023: "" if v23 is None else str(v23)})


def N(no, label, v24, v23=None, section=None, title=None, bold=False):
    v23 = v24 if v23 is None else v23
    return NoteLineIn(note_no=str(no), note_title=title or f"Note {no}", section=section, label=label,
                      values={2024: v24, 2023: v23}, bold=bold)


def F(stmt, notes=(), **kw):
    return FilingInput(entity="Test Pty Ltd", years=YEARS, statement_lines=list(stmt), note_lines=list(notes), **kw)


def run(stmt, notes=(), mapping=None, **cfg):
    """Run a small filing; `mapping` is label -> template for the classifier."""
    filing = F(stmt, notes)
    assigner = MappingAssigner(mapping or {})
    return run_filing(filing, assigner, EngineConfig(**cfg)), assigner


def codes(result, severity=None):
    return [f.code for f in result.flags if severity is None or f.severity == severity]


def cell(result, template, year, mode="signed"):
    from fsx.engine.render import cell as _cell
    return _cell(result, template, year, mode)


def total(result, template, year=2024):
    return result.value(template, year).total


class ScriptedModel:
    """Stands in for Qwen: answers by the label found in the prompt."""
    model, adapter = "scripted", "none"

    def __init__(self, table, confidence=0.95):
        self.table, self.confidence, self.calls = table, confidence, []

    def complete(self, system, user, schema):
        label = next(l[len("- label: "):] for l in user.splitlines() if l.startswith("- label: "))
        self.calls.append(user)
        return json.dumps({"template_id": self.table[label], "confidence": self.confidence, "reason": "scripted"})


def catalogue_for_engine():
    from fsx.classifier import Template
    from fsx.engine.models import PL_TEMPLATES
    return [Template(template_id=k, statement_type="PL", name=v, description=v) for k, v in PL_TEMPLATES.items()]


def label_table(f):
    t = {s.label: s.reference_template for s in f.statement_lines if s.reference_template}
    t.update({n.label: n.reference_template for n in f.note_lines if n.reference_template})
    return t
