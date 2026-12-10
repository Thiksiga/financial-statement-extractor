"""D3 - the GenAI gateway: assigns a Template ID (PL_1..PL_8 / BS_1..BS_8) to a line.

Implements section 8 of the solution document as one bounded agent with a fixed
sequence of steps (never a planning loop), temperature 0:

  1  build the Pydantic context            (LineContext)
  2  fast path                              approved label for this company, then answer cache
  3  embedding shortlist                    similarity to the table's template descriptions
  4  quick accept                           one template clearly ahead -> no LLM call
  5  LLM call                               guided JSON, only an allowed ID can come back
  6  catch-all + flag                       confidence < 0.80, or an unusable answer

Arithmetic (sign guard, moves, balancing) lives elsewhere; this module only decides
*which template a line belongs to*.

The LLM and the embedder are injected (`LLMClient`, `Embedder` protocols) so the same
agent runs against a local vLLM / llama.cpp / Ollama server in production and against
a scripted stub in tests. Nothing here talks to a hosted AI service.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections.abc import MutableMapping
from dataclasses import dataclass, field
from fsx.classifier.cache import LRUCache
from fsx.classifier.catalogue import build_answer_model, catalogue_version
from fsx.classifier.clients import LLMClient
from fsx.classifier.embedder import Embedder, LexicalEmbedder
from fsx.classifier.prompt import SYSTEM_PROMPT, build_user_prompt
from fsx.core.types import Assignment, BatchResult, LineContext, Method, RunStatus, Template
from typing import Optional


#--------------------------------------------------------------------------- constants
CONFIDENCE_THRESHOLD = 0.80          # below this -> catch-all + needs_review (step 6)
QUICK_ACCEPT_TAU = 0.50              # shortlist similarity a template must clear (step 4)
QUICK_ACCEPT_MARGIN = 0.20           # ... and its lead over the runner-up
MAX_STEPS = 6                        # the fixed sequence above; asserted at run time (CL-09)

# Where a low-confidence line goes. The BS catalogue has no catch-all template yet,
# so BS lines are left unmapped (None) and flagged instead.
CATCH_ALL: dict[str, Optional[str]] = {"PL": "PL_6", "BS": None}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def enriched_query(ctx: LineContext) -> str:
    """Text embedded in step 3. The label counts double so context refines but never drowns it."""
    return " . ".join(p for p in (ctx.label, ctx.label, ctx.note_title, ctx.section,
                                  ctx.parent_label) if p)


_MISSING = object()
_NO_TIMING = {"model_ms": None, "prompt_tokens": None, "completion_tokens": None}   # cache/shared: no model call


class _Flight:
    """An in-progress model call that identical concurrent requests can wait on."""
    __slots__ = ("event", "result")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.result: Optional[Assignment] = None


@dataclass
class TemplateClassifier:
    templates: list[Template]
    llm: LLMClient
    embedder: Embedder = field(default_factory=LexicalEmbedder)
    tau: float = QUICK_ACCEPT_TAU
    margin: float = QUICK_ACCEPT_MARGIN
    threshold: float = CONFIDENCE_THRESHOLD
    use_quick_accept: bool = True
    cache: MutableMapping = field(default_factory=LRUCache)   # LRUCache, or any dict-like store
    approved: dict[tuple[str, str, str], str] = field(default_factory=dict)
    llm_calls: int = 0
    last_error: str = ""          # why the last LLM answer was unusable (for the run bundle)
    # single-flight: identical lines arriving while one is already being classified wait for it
    _flight_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _inflight: dict = field(default_factory=dict, init=False, repr=False)
    _count_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        tables = {t.statement_type for t in self.templates}
        if len(tables) != 1:
            raise ValueError("a classifier serves one table; pass only PL_* or BS_* templates")
        self.table = tables.pop()
        self.by_id = {t.template_id: t for t in self.templates}
        self.allowed_ids = list(self.by_id)
        self.version = catalogue_version(self.templates)
        self.answer_model = build_answer_model(self.allowed_ids)
        self.embedder.fit([f"{t.name}. {t.description}" for t in self.templates])

    # -- public ------------------------------------------------------------------------
    def approve(self, company: str, label: str, template_id: str) -> None:
        """A reviewer confirmed this label for this company; later years map straight to it."""
        if template_id not in self.by_id:
            raise ValueError(f"{template_id} is not in the {self.table} catalogue")
        self.approved[(company, self.table, _norm(label))] = template_id

    def classify(self, ctx: LineContext) -> Assignment:
        if ctx.table != self.table:
            raise ValueError(f"line is for table {ctx.table}, classifier serves {self.table}")
        steps = ["1:context"]                                           # step 1

        steps.append("2:fast_path")                                     # step 2
        hit = self.approved.get((ctx.company, self.table, _norm(ctx.label)))
        if hit:
            return self._done(hit, 1.0, Method.APPROVED, "label approved for this company", steps)
        key = self.cache_key(ctx)
        cached = self.cache.get(key)
        if cached is not None:
            return cached.model_copy(update={"method": Method.CACHE, "steps": steps, **_NO_TIMING})

        steps.append("3:shortlist")                                     # step 3
        ranked = sorted(zip(self.allowed_ids, self.embedder.similarities(enriched_query(ctx))),
                        key=lambda p: p[1], reverse=True)

        steps.append("4:quick_accept")                                  # step 4
        if self.use_quick_accept and len(ranked) > 1:
            (top_id, top), (_, second) = ranked[0], ranked[1]
            if top >= self.tau and top - second >= self.margin:
                a = self._done(top_id, round(min(top, 1.0), 3), Method.QUICK,
                               f"clearly ahead in shortlist ({top:.2f} vs {second:.2f})", steps)
                self.cache[key] = a
                return a

        flight, leader = self._join_flight(key)
        if not leader:                                                  # same line already in progress
            flight.event.wait()
            if flight.result is not None:
                return flight.result.model_copy(
                    update={"method": Method.SHARED, "steps": steps + ["5:shared_in_flight"], **_NO_TIMING})
            # the leader produced nothing (should not happen): classify it ourselves
        a: Optional[Assignment] = None
        try:
            a = self._llm_steps(ctx, key, steps)
        finally:
            if leader:
                self._leave_flight(key, flight, a)        # waiters get it even when it is not cached
        return a

    def _llm_steps(self, ctx: LineContext, key: str, steps: list[str]) -> Assignment:
        steps.append("5:llm")                                           # step 5
        a, timing = self._ask_llm(ctx, steps)
        model_answered = a is not None

        steps.append("6:catch_all")                                     # step 6
        if a is None or a.confidence < self.threshold:
            a = self._catch_all(a, steps)
        assert len(steps) <= MAX_STEPS, "agent exceeded its fixed sequence"   # CL-09
        a = a.model_copy(update={"steps": list(steps), **timing})
        if model_answered:       # a model failure may be transient: never cache it, retry next time
            self.cache[key] = a
        return a

    def _join_flight(self, key: str):
        """First caller for a key becomes the leader; later callers get the same flight to wait on."""
        with self._flight_lock:
            flight = self._inflight.get(key)
            if flight is None:
                flight = self._inflight[key] = _Flight()
                return flight, True
            return flight, False

    def _leave_flight(self, key: str, flight: "_Flight", result: Optional[Assignment]) -> None:
        with self._flight_lock:
            self._inflight.pop(key, None)
        flight.result = result
        flight.event.set()

    def classify_batch(self, contexts: list[LineContext]) -> BatchResult:
        out = [self.classify(c) for c in contexts]
        status = RunStatus.NEEDS_REVIEW if any(a.needs_review for a in out) else RunStatus.OK
        # counted from the results, not a shared counter, so it stays right under concurrent requests
        return BatchResult(assignments=out, status=status,
                           llm_calls=sum(a.method == Method.LLM for a in out))

    def cache_key(self, ctx: LineContext) -> str:
        """Normalised text + full context + company + industry + model + adapter + catalogue (CL-04/05)."""
        payload = json.dumps({
            "text": _norm(ctx.label), "ctx": ctx.model_dump(mode="json"),
            "model": self.llm.model, "adapter": self.llm.adapter, "catalogue": self.version,
            "embedder": self.embedder.name, "quick": self.use_quick_accept,
        }, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()

    # -- internals ---------------------------------------------------------------------
    def _ask_llm(self, ctx: LineContext, steps: list[str]):
        """Returns (assignment or None, timing). Timing is measured even when the answer is unusable."""
        schema = self.answer_model.model_json_schema()
        with self._count_lock:                                          # classify() may run on many threads
            self.llm_calls += 1
        t0 = time.perf_counter()
        timing: dict = {}
        try:
            raw = self.llm.complete(SYSTEM_PROMPT, build_user_prompt(ctx, self.templates), schema)
            timing["model_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            usage = getattr(self.llm, "last_usage", None) or {}
            timing["prompt_tokens"] = usage.get("prompt_tokens")
            timing["completion_tokens"] = usage.get("completion_tokens")
            ans = self.answer_model.model_validate_json(raw)   # CL-01 / CL-08: strict validation
        except Exception as exc:        # any failure at the model boundary -> flagged catch-all
            timing.setdefault("model_ms", round((time.perf_counter() - t0) * 1000, 1))
            self.last_error = f"{type(exc).__name__}: {str(exc)[:120]}"
            return None, timing
        return self._done(ans.template_id, ans.confidence, Method.LLM, ans.reason, steps), timing

    def _done(self, tid: str, conf: float, method: Method, reason: str,
              steps: list[str]) -> Assignment:
        return Assignment(template_id=tid, template_name=self.by_id[tid].name, confidence=conf,
                          method=method, reason=reason, steps=list(steps))

    def _catch_all(self, rejected: Optional[Assignment], steps: list[str]) -> Assignment:
        tid = CATCH_ALL.get(self.table)
        why = (f"model answer unusable ({self.last_error})" if rejected is None else
               f"confidence {rejected.confidence:.2f} below {self.threshold:.2f}"
               f" (model said {rejected.template_id})")
        return Assignment(template_id=tid, template_name=self.by_id[tid].name if tid else None,
                          confidence=rejected.confidence if rejected else 0.0,
                          method=Method.CATCH_ALL, reason=why, needs_review=True,
                          steps=list(steps))
