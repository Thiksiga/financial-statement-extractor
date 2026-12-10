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
import math
import re
import sqlite3
import threading
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from collections.abc import MutableMapping
from typing import Iterator, Literal, Optional, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model

# --------------------------------------------------------------------------- constants
CONFIDENCE_THRESHOLD = 0.80          # below this -> catch-all + needs_review (step 6)
QUICK_ACCEPT_TAU = 0.50              # shortlist similarity a template must clear (step 4)
QUICK_ACCEPT_MARGIN = 0.20           # ... and its lead over the runner-up
MAX_STEPS = 6                        # the fixed sequence above; asserted at run time (CL-09)

# Where a low-confidence line goes. The BS catalogue has no catch-all template yet,
# so BS lines are left unmapped (None) and flagged instead.
CATCH_ALL: dict[str, Optional[str]] = {"PL": "PL_6", "BS": None}

DEFAULT_TEMPLATES_DB = Path("db/templates.db")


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


# --------------------------------------------------------------------------- embedding
class Embedder(Protocol):
    name: str
    def fit(self, documents: list[str]) -> None: ...
    def similarities(self, query: str) -> list[float]: ...   # one score per fitted document


_STOP = {"a", "an", "and", "the", "of", "or", "to", "in", "on", "for", "as", "at", "by",
         "when", "that", "do", "not", "any", "other", "than", "its", "is", "are", "it",
         "be", "with", "from", "such", "e", "g", "into", "over", "up", "has", "have"}


def _tokens(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z]+", text.lower().replace("&", " and ")):
        if w in _STOP:
            continue
        for suf in ("ation", "ing", "ies", "ed", "es", "s"):    # crude stem, enough to match
            if len(w) > len(suf) + 3 and w.endswith(suf):       # 'wages'/'wage', 'costs'/'cost'
                w = w[: -len(suf)] + ("y" if suf == "ies" else "")
                break
        out.append(w)
    return out


class LexicalEmbedder:
    """Offline, dependency-free stand-in for the embedding model: TF-IDF cosine.

    Gives the same interface as a real embedder (e.g. Qwen3-Embedding-0.6B), so the shortlist
    and quick-accept logic can be built and tested before the model is available. It only
    sees exact (stemmed) words, so it is deliberately conservative about quick accepts.
    """
    name = "lexical-tfidf-v1"

    def __init__(self) -> None:
        self._idf: dict[str, float] = {}
        self._docs: list[dict[str, float]] = []

    def fit(self, documents: list[str]) -> None:
        toks = [_tokens(d) for d in documents]
        df = Counter(t for ts in toks for t in set(ts))
        n = len(documents)
        self._idf = {t: math.log((1 + n) / (1 + c)) + 1 for t, c in df.items()}
        self._docs = [self._vec(ts) for ts in toks]

    def _vec(self, toks: list[str]) -> dict[str, float]:
        tf = Counter(t for t in toks if t in self._idf)
        v = {t: c * self._idf[t] for t, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values()))
        return {t: x / norm for t, x in v.items()} if norm else {}

    def similarities(self, query: str) -> list[float]:
        q = self._vec(_tokens(query))
        return [sum(w * d.get(t, 0.0) for t, w in q.items()) for d in self._docs]


# --------------------------------------------------------------------------- LLM clients
class LLMClient(Protocol):
    """One method: given the prompt and the answer's JSON schema, return the raw reply text."""
    model: str
    adapter: str
    def complete(self, system: str, user: str, schema: dict) -> str: ...


class OpenAICompatClient:
    """Qwen behind any OpenAI-compatible server: llama.cpp `llama-server`, vLLM or Ollama.

    The server owns the model (loaded once, shared by all callers) and may decode several
    requests at once (llama-server `--parallel N`, vLLM continuous batching), so this client
    takes no lock: concurrent callers really run in parallel on the server.

    Temperature 0, thinking off, reply constrained by the JSON schema (guided decoding).
    One pooled HTTP connection set is reused across requests (thread-safe).
    `base_url` is the OpenAI-style root, e.g. http://127.0.0.1:8080/v1 (llama.cpp default port).
    """

    def __init__(self, base_url: str = "http://127.0.0.1:8080/v1",
                 model: str = "qwen2.5-1.5b-instruct-q4_k_m", adapter: str = "none",
                 timeout: float = 120.0, api_key: str = "local", max_tokens: int = 200,
                 max_connections: int = 32) -> None:
        self.base_url, self.model, self.adapter = base_url.rstrip("/"), model, adapter
        self.timeout, self.api_key, self.max_tokens = timeout, api_key, max_tokens
        self.max_connections = max_connections
        self._http = None
        self._http_lock = threading.Lock()
        self._tl = threading.local()                       # per-thread: token usage of the last call

    @property
    def last_usage(self) -> Optional[dict]:
        """Token counts of the most recent call made by the calling thread, if the server reported them."""
        return getattr(self._tl, "usage", None)

    def _client(self):
        if self._http is None:
            import httpx
            with self._http_lock:
                if self._http is None:
                    self._http = httpx.Client(
                        timeout=self.timeout, headers={"Authorization": f"Bearer {self.api_key}"},
                        limits=httpx.Limits(max_connections=self.max_connections,
                                            max_keepalive_connections=self.max_connections))
        return self._http

    def healthy(self) -> bool:
        """True when the server is up and its model is loaded (llama-server and vLLM: /health)."""
        root = self.base_url.removesuffix("/v1")
        try:
            r = self._client().get(f"{root}/health", timeout=5)
            if r.status_code == 404:                       # servers without /health (e.g. Ollama)
                r = self._client().get(f"{self.base_url}/models", timeout=5)
            return r.status_code == 200
        except Exception:
            return False

    def complete(self, system: str, user: str, schema: dict) -> str:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "template_answer", "schema": schema,
                                                "strict": True}},
            "chat_template_kwargs": {"enable_thinking": False},   # Qwen3: thinking off
        }
        r = self._client().post(f"{self.base_url}/chat/completions", json=body)
        r.raise_for_status()
        data = r.json()
        usage = data.get("usage") or {}
        self._tl.usage = ({"prompt_tokens": usage.get("prompt_tokens"),
                           "completion_tokens": usage.get("completion_tokens")} if usage else None)
        return data["choices"][0]["message"]["content"]


class HFTransformersClient:
    """Qwen instruct model run in-process with Hugging Face Transformers (offline once downloaded).

    - Greedy decoding (temperature 0), thinking off.
    - Guided JSON: lm-format-enforcer masks every token that would break the answer schema,
      so only an allowed template ID can be produced (same guarantee as vLLM guided decoding).
    - GPU when CUDA is available (fp16), otherwise CPU. `load_in_4bit=True` uses bitsandbytes
      (GPU only) so a 7B model fits in 8 GB of VRAM.
    - The model is downloaded to `cache_dir` (or HF_HOME) on first use; set it to a roomy drive.

    Any Qwen instruct checkpoint works, e.g. Qwen/Qwen2.5-1.5B-Instruct (dev) or
    Qwen/Qwen2.5-7B-Instruct (needs ~15 GB disk, ~5 GB VRAM in 4-bit).
    """

    def __init__(self, model: str = "Qwen/Qwen2.5-1.5B-Instruct", adapter: str = "none",
                 cache_dir: str | None = None, device: str | None = None,
                 load_in_4bit: bool = False, max_new_tokens: int = 120) -> None:
        self.model, self.adapter = model, adapter
        self.cache_dir, self.load_in_4bit, self.max_new_tokens = cache_dir, load_in_4bit, max_new_tokens
        self._device = device
        self._tok = self._lm = self._enf_data = None
        self._lock = threading.RLock()      # one generation at a time; model is not thread-safe
        self._tl = threading.local()
        self.load_count = 0                 # how many times the weights were loaded (should stay 1)

    @property
    def device(self) -> str:
        return self._device or ("cuda" if _cuda_available() else "cpu")

    @property
    def last_usage(self) -> Optional[dict]:
        return getattr(self._tl, "usage", None)

    @property
    def is_loaded(self) -> bool:
        return self._lm is not None and self._enf_data is not None

    def load(self) -> None:
        """Load weights and build the JSON-enforcer vocabulary once. Idempotent and thread-safe.

        A service calls this at startup so no request ever pays the load time.
        """
        with self._lock:
            if self._lm is None:
                self._load_weights()
                self.load_count += 1
            if self._enf_data is None:
                self._enforcer_data()

    def warmup(self, system: str, user: str, schema: dict) -> float:
        """Run one throw-away generation so the first real request is not slower; returns seconds."""
        import time
        t = time.perf_counter()
        self.complete(system, user, schema)
        return time.perf_counter() - t

    def _load_weights(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        kw: dict = {"cache_dir": self.cache_dir}
        if self.load_in_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
            kw["device_map"] = {"": 0}
        else:
            kw["dtype"] = torch.float16 if self.device == "cuda" else torch.float32
        self._tok = AutoTokenizer.from_pretrained(self.model, cache_dir=self.cache_dir)
        self._lm = AutoModelForCausalLM.from_pretrained(self.model, **kw)
        if not self.load_in_4bit:
            self._lm.to(self.device)
        self._lm.eval()

    def _enforcer_data(self):
        """Tokenizer vocabulary for lm-format-enforcer, built once per client.

        Written against the library's core classes because its transformers integration
        module does not import under transformers 5.
        """
        if self._enf_data is None:
            from lmformatenforcer.tokenenforcer import TokenEnforcerTokenizerData
            tok = self._tok
            zero = tok.encode("0")[-1]
            special = set(tok.all_special_ids)
            vocab = []
            for i in range(len(tok)):
                if i in special:
                    continue
                after0 = tok.decode([zero, i])[1:]          # keeps a leading space if word-start
                vocab.append((i, after0, len(after0) > len(tok.decode([i]))))
            self._enf_data = TokenEnforcerTokenizerData(
                vocab, lambda ids: tok.decode(ids).rstrip("�"), tok.eos_token_id, False, len(tok))
        return self._enf_data

    def complete(self, system: str, user: str, schema: dict) -> str:
        with self._lock:                # serialise generation; callers queue here
            return self._generate(system, user, schema)

    def _generate(self, system: str, user: str, schema: dict) -> str:
        import torch
        from lmformatenforcer import JsonSchemaParser
        from lmformatenforcer.tokenenforcer import TokenEnforcer
        self.load()                     # no-op once loaded
        prompt = self._tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = self._tok(prompt, return_tensors="pt").to(self._lm.device)
        enforcer = TokenEnforcer(self._enforcer_data(), JsonSchemaParser(schema))

        def guide(batch_id, sent):      # allowed next tokens for the schema, given text so far
            return enforcer.get_allowed_tokens(sent.tolist()).allowed_tokens
        with torch.no_grad():
            out = self._lm.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                    temperature=None, top_p=None, top_k=None,
                                    prefix_allowed_tokens_fn=guide,
                                    pad_token_id=self._tok.eos_token_id)
        n_in = int(inputs["input_ids"].shape[1])
        self._tl.usage = {"prompt_tokens": n_in, "completion_tokens": int(out.shape[1]) - n_in}
        return self._tok.decode(out[0, n_in:], skip_special_tokens=True)


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


# --------------------------------------------------------------------------- prompt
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


# --------------------------------------------------------------------------- the agent
def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def enriched_query(ctx: LineContext) -> str:
    """Text embedded in step 3. The label counts double so context refines but never drowns it."""
    return " . ".join(p for p in (ctx.label, ctx.label, ctx.note_title, ctx.section,
                                  ctx.parent_label) if p)


class LRUCache(MutableMapping):
    """Thread-safe in-memory answer cache: bounded (least recently used evicted) with optional expiry.

    Behaves like a dict, so `TemplateClassifier(cache=...)` accepts it or a plain dict. Hit, miss
    and eviction counts feed the service metrics. This is per process: workers and replicas do
    not share it (a shared store such as Redis or PostgreSQL would implement the same mapping).
    """

    def __init__(self, maxsize: int = 10_000, ttl_s: float = 0.0) -> None:
        if maxsize < 1:
            raise ValueError("maxsize must be at least 1")
        self.maxsize, self.ttl_s = maxsize, ttl_s            # ttl_s 0 = entries never expire
        self._data: "OrderedDict[str, tuple[float, Assignment]]" = OrderedDict()
        self._lock = threading.Lock()
        self.hits = self.misses = self.evictions = self.expired = 0

    def get(self, key, default=None):
        with self._lock:
            item = self._data.get(key)
            if item is not None and self.ttl_s and time.monotonic() - item[0] > self.ttl_s:
                del self._data[key]
                self.expired += 1
                item = None
            if item is None:
                self.misses += 1
                return default
            self._data.move_to_end(key)                       # most recently used
            self.hits += 1
            return item[1]

    def __getitem__(self, key):
        value = self.get(key, _MISSING)
        if value is _MISSING:
            raise KeyError(key)
        return value

    def __setitem__(self, key, value) -> None:
        with self._lock:
            self._data[key] = (time.monotonic(), value)
            self._data.move_to_end(key)
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)                # drop the least recently used
                self.evictions += 1

    def __delitem__(self, key) -> None:
        with self._lock:
            del self._data[key]

    def __contains__(self, key) -> bool:                      # does not count as a hit or a miss
        with self._lock:
            return key in self._data

    def __iter__(self) -> Iterator[str]:
        with self._lock:
            return iter(list(self._data))

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def stats(self) -> dict:
        with self._lock:
            looked = self.hits + self.misses
            return {"entries": len(self._data), "max_entries": self.maxsize, "ttl_s": self.ttl_s,
                    "hits": self.hits, "misses": self.misses, "evictions": self.evictions,
                    "expired": self.expired,
                    "hit_rate": round(self.hits / looked, 4) if looked else None}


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
