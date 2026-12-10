"""Step 3: the embedding shortlist (a TF-IDF stand-in behind the `Embedder` protocol).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Protocol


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
