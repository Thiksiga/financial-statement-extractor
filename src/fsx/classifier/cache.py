"""A bounded, thread-safe answer cache.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import MutableMapping
from typing import Iterator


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
