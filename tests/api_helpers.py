"""Fakes and builders shared by the service and tracking tests."""
from __future__ import annotations

import json
import threading
import time

from fastapi.testclient import TestClient

from classifier_helpers import catalogue
from fsx.classifier import HFTransformersClient
from fsx.service.api import Settings, create_app

AMBIGUOUS = {"table": "PL", "label": "Finance costs", "company": "Acme", "industry": "Mfg"}
QUICK = {"table": "PL", "label": "Income tax expense", "company": "Acme"}


class FakeHF(HFTransformersClient):
    """Real client logic (lock, load(), load_count); no weights, no torch."""

    def __init__(self, reply=None, delay: float = 0.0, load_delay: float = 0.0, **kw):
        super().__init__("fake-qwen", "none", **kw)
        self.reply = reply or {"template_id": "PL_7", "confidence": 0.95, "reason": "interest"}
        self.delay, self.load_delay = delay, load_delay
        self.generations = 0
        self._active = self.max_active = 0
        self._count_lock = threading.Lock()

    def _load_weights(self):
        time.sleep(self.load_delay)
        self._lm = object()

    def _enforcer_data(self):
        self._enf_data = self._enf_data or object()
        return self._enf_data

    def _generate(self, system, user, schema):      # called while the real lock is held
        with self._count_lock:
            self._active += 1
            self.max_active = max(self.max_active, self._active)
            self.generations += 1
        time.sleep(self.delay)
        with self._count_lock:
            self._active -= 1
        return json.dumps(self.reply)


def make_client(templates_db, llm=None, **settings):
    llm = llm or FakeHF()
    s = Settings(templates_db=templates_db, backend="hf", warmup=True, **settings)
    return TestClient(create_app(s, llm=llm)), llm


def _distinct(i):
    return AMBIGUOUS | {"label": f"Unclear line number {i}"}
