"""Running a filing for the web app: the gold pass, and the AI pass with a live feed of every classification."""
from __future__ import annotations

import dataclasses
import os
import queue
import subprocess
import time
from pathlib import Path
from typing import Callable, Optional

from fsx.paths import TEMPLATES_DB
from fsx.engine import EngineConfig, FilingInput, ReferenceAssigner, run_filing
from fsx.engine.models import RunResult
from fsx.classifier import LineContext, OpenAICompatClient, TemplateClassifier, load_templates

LLAMA_EXE = Path(os.environ.get("LLAMA_CPP_DIR", r"F:\llama.cpp\bin")) / "llama-server.exe"
LLAMA_MODEL = Path(os.environ.get("LLAMA_MODEL", r"F:\models\qwen2.5-1.5b-instruct-bf16.gguf"))


def run_gold(filing: FilingInput, config: Optional[EngineConfig] = None) -> RunResult:
    """Templates from the filing's reference (gold) labels: tests the arithmetic on its own."""
    return run_filing(filing, ReferenceAssigner(filing), config or EngineConfig())


def run_ai(filing: FilingInput, classifier: TemplateClassifier, config: Optional[EngineConfig] = None,
           on_line: Optional[Callable[[dict], None]] = None) -> tuple[RunResult, list[dict]]:
    """Templates from the AI classifier. `on_line` is called as classifications arrive so a page can show them
    live; the same rows are returned at the end.

    With `config.workers` > 1 the classifier is called from several threads. Those threads only put a row on a
    queue; the rows are numbered and handed to `on_line` on the calling thread (a Streamlit page may only be
    updated from there), in the order the answers came back.
    """
    rows: list[dict] = []
    arrived: queue.SimpleQueue = queue.SimpleQueue()

    def assign(ctx: LineContext):
        t0 = time.perf_counter()
        a = classifier.classify(ctx)
        arrived.put({"where": ctx.note_title or "income statement", "line": ctx.label,
                     "parent": ctx.parent_label or "", "template": a.template_id, "method": a.method.value,
                     "confidence": round(a.confidence, 2), "seconds": round(time.perf_counter() - t0, 1),
                     "reason": a.reason})
        return a

    def drain() -> None:
        while True:
            try:
                row = arrived.get_nowait()
            except queue.Empty:
                return
            row = {"#": len(rows) + 1, **row}
            rows.append(row)
            if on_line:
                on_line(row)

    cfg = dataclasses.replace(config or EngineConfig(), progress=drain)
    result = run_filing(filing, assign, cfg)
    drain()
    return result, rows


def make_classifier(url: str, model: str, quick_accept: bool = True,
                    templates_db: Path = TEMPLATES_DB) -> TemplateClassifier:
    return TemplateClassifier(load_templates("PL", templates_db), OpenAICompatClient(url, model),
                              use_quick_accept=quick_accept)


def server_healthy(url: str) -> bool:
    return OpenAICompatClient(url).healthy()


def start_llama_server(port: int = 8080, slots: int = 8) -> Optional[subprocess.Popen]:
    """Start llama.cpp's server on the local machine if its files are where the project expects them."""
    if not LLAMA_EXE.exists() or not LLAMA_MODEL.exists():
        return None
    return subprocess.Popen([str(LLAMA_EXE), "-m", str(LLAMA_MODEL), "--host", "127.0.0.1", "--port", str(port),
                             "-np", str(slots), "-c", str(1024 * slots), "-t", "8", "--alias", "qwen-bf16"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def stop_process(p: subprocess.Popen) -> None:
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
