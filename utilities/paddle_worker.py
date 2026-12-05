"""PaddleOCR (PP-StructureV3) in its own process.

Why a separate process: PaddlePaddle and Docling's PyTorch both ship native math libraries, and
loading them in one process can kill the interpreter with no Python error. Running Paddle in a
child process means a crash (or a hang) only loses one image, and the parent records the error
and carries on.

Parent side:  PaddleRunner.read(image, origin)  -> (result_dict | None, error_message | None)
Child side:   python utilities/paddle_worker.py --config '{"device": "cpu", ...}'
              reads one JSON job per line on stdin, writes the result to a JSON file and then prints
              a "@@DONE@@ <job id>" line (Paddle itself prints a lot of other text to stdout).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:                    # lets the child import `utilities.*`
    sys.path.insert(0, str(ROOT))

from utilities.html_table import html_to_grid          # noqa: E402
from utilities.structure import crop_box_to_page       # noqa: E402

log = logging.getLogger("stage2.paddle")
SENTINEL = "@@DONE@@"


# =========================================================================== shared
def parse_result(res: dict, crop_origin: list[float], scale: float) -> dict:
    """Turn one PP-StructureV3 result (`results[0].json["res"]`) into this project's dict."""
    blocks = [{
        "label": blk.get("block_label"),
        "content": blk.get("block_content"),
        "bbox": crop_box_to_page(blk["block_bbox"], crop_origin, scale) if blk.get("block_bbox") else None,
    } for blk in res.get("parsing_res_list", [])]
    tables = []
    for t in res.get("table_res_list", []):
        html = t.get("pred_html", "")
        tables.append({"html": html, "grid": html_to_grid(html)})
    ocr = res.get("overall_ocr_res", {}) or {}
    scores = [float(s) for s in ocr.get("rec_scores", [])]
    return {
        "engine": "paddleocr/PP-StructureV3",
        "blocks": blocks,
        "tables": tables,
        "min_text_score": round(min(scores), 4) if scores else None,
        "mean_text_score": round(sum(scores) / len(scores), 4) if scores else None,
    }


# =========================================================================== child process
def _build_pipeline(cfg: dict):
    from paddleocr import PPStructureV3  # imported here on purpose
    kwargs = dict(
        use_doc_orientation_classify=True,   # rotated table images
        use_doc_unwarping=False,             # not photos of paper
        use_textline_orientation=False,
        use_seal_recognition=False,
        use_formula_recognition=False,
        use_table_recognition=True,
        use_chart_recognition=bool(cfg.get("use_chart_recognition", False)),
        # Paddle 3.x oneDNN crashes on some CPUs ("ConvertPirAttribute2RuntimeAttribute not support")
        enable_mkldnn=False,
    )
    if cfg.get("device"):
        kwargs["device"] = cfg["device"]
    return PPStructureV3(**kwargs)


def worker_main(cfg: dict) -> None:
    import numpy as np
    from PIL import Image

    pipe = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        job = json.loads(line)
        try:
            if pipe is None:
                t = time.time()
                pipe = _build_pipeline(cfg)
                print(f"[worker] PP-StructureV3 loaded in {time.time() - t:.1f}s", file=sys.stderr, flush=True)
            arr = np.array(Image.open(job["path"]).convert("RGB"))[:, :, ::-1]   # RGB -> BGR for Paddle
            results = list(pipe.predict(arr))
            res = results[0].json["res"] if results else {}
            out = {"ok": True, "result": parse_result(res, job["origin"], job["scale"])}
        except Exception as e:  # noqa: BLE001 - report any failure to the parent, keep serving
            out = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        Path(job["result_path"]).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        print(f"{SENTINEL} {job['id']}", flush=True)


# =========================================================================== parent side
class PaddleRunner:
    """Starts the worker on first use, restarts it after a crash or timeout."""

    def __init__(self, device: str | None, use_chart_recognition: bool, scale: float,
                 timeout: float = 1800.0, retries: int = 1, worker_cmd: list[str] | None = None,
                 threads: int = 4, fresh_worker_per_job: bool = True):
        self.cfg = {"device": device, "use_chart_recognition": use_chart_recognition}
        self.scale = scale
        self.timeout = timeout
        self.retries = retries
        self._worker_cmd = worker_cmd          # tests substitute a fake worker here
        self.threads = threads                 # caps BLAS/OpenMP threads: each one allocates big buffers
        self.fresh_worker_per_job = fresh_worker_per_job   # PP-StructureV3 peaks ~12 GB per page; don't let it accumulate
        self._proc: subprocess.Popen | None = None
        self._lines: queue.Queue = queue.Queue()
        self._tmp = tempfile.TemporaryDirectory(prefix="stage2_paddle_")
        self._n = 0

    # -- process management
    def _start(self) -> None:
        n = str(self.threads)
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1",
               "OPENBLAS_NUM_THREADS": n, "OMP_NUM_THREADS": n, "MKL_NUM_THREADS": n}
        self._lines = queue.Queue()
        self._proc = subprocess.Popen(
            self._worker_cmd or [sys.executable, str(Path(__file__).resolve()), "--config", json.dumps(self.cfg)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
            bufsize=1, env=env)
        threading.Thread(target=self._pump, args=(self._proc, self._lines), daemon=True).start()

    @staticmethod
    def _pump(proc: subprocess.Popen, q: queue.Queue) -> None:
        for line in proc.stdout:                         # type: ignore[union-attr]
            if line.startswith(SENTINEL):
                q.put(line.split()[1])
            else:
                log.debug("paddle: %s", line.rstrip())
        q.put(None)                                      # EOF: the process ended

    def _kill(self) -> None:
        if self._proc and self._proc.poll() is None:
            self._proc.kill()
        self._proc = None

    def _stop_worker(self) -> None:
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.stdin.close()                 # type: ignore[union-attr]
                self._proc.wait(timeout=10)
            except Exception:  # noqa: BLE001
                self._proc.kill()
        self._proc = None

    def close(self) -> None:
        self._stop_worker()
        self._tmp.cleanup()

    # -- one job
    def _attempt(self, png: Path, origin: list[float], job_id: str) -> tuple[dict | None, str | None]:
        if self._proc is None or self._proc.poll() is not None:
            self._start()
        result_path = Path(self._tmp.name) / f"{job_id}.json"
        job = {"id": job_id, "path": str(png), "origin": origin, "scale": self.scale,
               "result_path": str(result_path)}
        try:
            self._proc.stdin.write(json.dumps(job) + "\n")       # type: ignore[union-attr]
            self._proc.stdin.flush()                             # type: ignore[union-attr]
        except OSError as e:
            self._kill()
            return None, f"worker not reachable: {e}"
        deadline = time.time() + self.timeout
        while True:
            try:
                got = self._lines.get(timeout=1.0)
            except queue.Empty:
                if time.time() > deadline:
                    self._kill()
                    return None, f"timed out after {self.timeout:.0f}s"
                continue
            if got is None:
                code = None
                if self._proc:
                    try:
                        code = self._proc.wait(timeout=5)     # stdout closed; get the real exit code
                    except subprocess.TimeoutExpired:
                        pass
                self._kill()
                return None, f"worker process died (exit code {code})"
            if got == job_id:
                break
        out = json.loads(result_path.read_text(encoding="utf-8"))
        return (out["result"], None) if out["ok"] else (None, out["error"])

    def read(self, image, origin: list[float]) -> tuple[dict | None, str | None]:
        """OCR one PIL image whose top-left corner sits at `origin` (page points)."""
        self._n += 1
        job_id = f"job{self._n}"
        png = Path(self._tmp.name) / f"{job_id}.png"
        image.convert("RGB").save(png)
        err = None
        for attempt in range(self.retries + 1):
            result, err = self._attempt(png, origin, f"{job_id}")
            if result is not None:
                if self.fresh_worker_per_job:
                    self._stop_worker()               # next job starts with empty memory
                return result, None
            log.warning("%s attempt %d failed: %s", job_id, attempt + 1, err)
        return None, err


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="{}")
    worker_main(json.loads(ap.parse_args().config))
