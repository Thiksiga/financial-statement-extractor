"""Shared data types: the line a classifier is asked about, and the answer it gives.

Kept apart from the classifier so the calculation engine can depend on these
without importing any model code.
"""
from __future__ import annotations

from enum import Enum
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal, Optional


class Method(str, Enum):
    APPROVED = "approved"       # label already confirmed for this company
    CACHE = "cache"
    SHARED = "shared_in_flight" # identical line already being classified; reused its answer
    QUICK = "quick_accept"      # embedding shortlist, no LLM call
    LLM = "llm"
    CATCH_ALL = "catch_all"     # low confidence / unusable answer


class RunStatus(str, Enum):
    OK = "ok"
    NEEDS_REVIEW = "needs_review"


# --------------------------------------------------------------------------- models
class Template(BaseModel):
    template_id: str
    statement_type: Literal["PL", "BS"]
    name: str
    description: str


class LineContext(BaseModel):
    """Step 1 - everything D3 knows about a line. A label alone is not enough."""
    model_config = ConfigDict(frozen=True)

    table: Literal["PL", "BS"] = "PL"
    label: str
    note_title: Optional[str] = None
    section: Optional[str] = None
    parent_label: Optional[str] = None          # the statement line a note line belongs to
    parent_template_id: Optional[str] = None
    sign: Optional[Literal["income", "expense", "asset", "liability", "equity"]] = None
    company: str = ""
    industry: str = ""


class Assignment(BaseModel):
    """What the gateway hands back to the master flow."""
    template_id: Optional[str]                   # None only for a BS line with no catch-all
    template_name: Optional[str] = None
    confidence: float = Field(ge=0, le=1)
    method: Method
    reason: str = ""
    needs_review: bool = False
    steps: list[str] = Field(default_factory=list)   # trace of the fixed sequence
    # model-call timing, set only when this request itself called the model (None for cache hits etc.)
    model_ms: Optional[float] = None                 # time inside the model call (queue wait + generation)
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None


class BatchResult(BaseModel):
    assignments: list[Assignment]
    status: RunStatus
    llm_calls: int = 0
