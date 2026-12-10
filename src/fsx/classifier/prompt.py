"""The prompt sent to the model (step 5).
"""
from __future__ import annotations

from fsx.core.types import LineContext, Template


SYSTEM_PROMPT = """You assign one line of an Australian annual report to exactly one template.
Choose the single best template for what the line IS, reading it in its context: the note it
sits in, the statement line it belongs to, and whether the amount adds to or reduces profit.
The same words can belong to different templates in different places.
Use only the template IDs listed. Reply with JSON only: template_id, confidence (0 to 1,
how sure you are), reason (one short sentence). No other text."""


def build_user_prompt(ctx: LineContext, templates: list[Template]) -> str:
    cat = "\n".join(f"- {t.template_id} | {t.name}: {t.description}" for t in templates)
    lines = [f"Statement type: {ctx.table}", "Templates:", cat, "", "Line to classify:",
             f"- label: {ctx.label}"]
    for key, val in (("note title", ctx.note_title), ("section", ctx.section),
                     ("parent statement line", ctx.parent_label),
                     ("parent template", ctx.parent_template_id),
                     ("amount sign after orientation", ctx.sign),
                     ("company", ctx.company), ("industry", ctx.industry)):
        if val:
            lines.append(f"- {key}: {val}")
    return "\n".join(lines)
