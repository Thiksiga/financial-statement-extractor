"""Assigners: what the engine calls at master steps 3 and 6 to learn a line's Template ID.

The engine accepts any callable `LineContext -> Assignment`. Three are provided:

  TemplateClassifier(...).classify   the real AI node (utilities/classifier.py): embedding shortlist + Qwen
  ReferenceAssigner(filing)          the labelled templates written in the input (the assignment's worked
                                     example); makes the arithmetic reproducible without any model
  MappingAssigner({...})             a plain label -> template dictionary, for tests
"""
from __future__ import annotations

from typing import Optional

from engine.models import FilingInput
from utilities.classifier import Assignment, LineContext, Method


def _answer(template: Optional[str], reason: str) -> Assignment:
    return Assignment(template_id=template, confidence=1.0 if template else 0.0, method=Method.APPROVED,
                      reason=reason, needs_review=template is None)


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


class ReferenceAssigner:
    """Answers from the `reference_template` fields of the filing (statement lines by label, note lines by
    note title + label)."""

    def __init__(self, filing: FilingInput) -> None:
        self.statement = {_norm(s.label): s.reference_template for s in filing.statement_lines}
        self.notes = {(_norm(n.note_title), _norm(n.label)): n.reference_template for n in filing.note_lines}
        self.notes_by_label = {_norm(n.label): n.reference_template for n in filing.note_lines}

    def __call__(self, ctx: LineContext) -> Assignment:
        label = _norm(ctx.label)
        if ctx.note_title or ctx.parent_label:
            t = self.notes.get((_norm(ctx.note_title or ""), label), self.notes_by_label.get(label))
        else:
            t = self.statement.get(label)
        return _answer(t, "reference label")


class MappingAssigner:
    """label -> template; unknown labels get no template."""

    def __init__(self, mapping: dict[str, Optional[str]]) -> None:
        self.mapping = {_norm(k): v for k, v in mapping.items()}
        self.calls: list[LineContext] = []

    def __call__(self, ctx: LineContext) -> Assignment:
        self.calls.append(ctx)
        return _answer(self.mapping.get(_norm(ctx.label)), "mapping")
