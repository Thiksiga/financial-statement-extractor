"""Stage 2: convert an annual-report PDF into one JSON document.

Two tools only:
  * Docling    - reads the PDF's own text, layout, reading order and digital tables.
                 Docling OCR is switched OFF, so no text is ever guessed on digital pages.
  * PaddleOCR  - PP-StructureV3, run ONLY on regions Docling found to be images:
                 pictures (tables or charts pasted as images), tables with no text
                 layer, and pages that are entirely scanned. It runs in a separate
                 process (utilities/paddle_worker.py), so a PaddleOCR crash or hang loses
                 one image, not the whole document; failures are recorded in the JSON.

Usage:
    python scripts/convert.py path/to/report.pdf -o out/
Produces:
    out/<name>.stage2.json   - the combined document (this project's schema)
    out/<name>.docling.json  - Docling's own lossless JSON, for debugging
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import (BoundingBox, DocItemLabel, DoclingDocument, PictureItem,
                                    TableItem, TextItem)

# Make the repo root importable so `utilities` resolves when run as `python scripts/convert.py`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utilities.paddle_worker import PaddleRunner  # noqa: E402
from utilities.structure import annotate_structure, page_share  # noqa: E402

log = logging.getLogger("stage2")
SCHEMA_VERSION = "stage2/1.0"


@dataclass
class Config:
    images_scale: float = 2.0          # page render scale for crops: 2.0 = 144 DPI
    min_picture_share: float = 0.02    # pictures under 2% of the page are logos/icons: skipped
    min_page_text_chars: int = 30      # fewer real text chars (headers/footers excluded) = scanned page
    use_chart_recognition: bool = True # PP-StructureV3 turns charts into tables (extra model)
    docling_artifacts_path: str | None = None  # local Docling models for offline runs
    paddle_device: str | None = None   # e.g. "cpu" or "gpu:0"; None = Paddle default
    ocr_timeout: float = 1800.0        # seconds allowed per OCR image before it is abandoned
    ocr_threads: int = 4               # OCR CPU threads; more threads = more memory (a page peaks ~12 GB)


# --------------------------------------------------------------------------- geometry
def to_top_left(bbox: BoundingBox, page_height: float) -> list[float]:
    """Docling boxes can be bottom-left based; output is always top-left, in PDF points."""
    b = bbox.to_top_left_origin(page_height=page_height)
    return [round(b.l, 2), round(b.t, 2), round(b.r, 2), round(b.b, 2)]


# --------------------------------------------------------------------------- engines
def build_docling(cfg: Config) -> DocumentConverter:
    opts = PdfPipelineOptions()
    opts.do_ocr = False                 # PaddleOCR handles every image region instead
    opts.do_table_structure = True      # TableFormer for digital tables
    opts.generate_page_images = True    # needed to crop image regions for PaddleOCR
    opts.images_scale = cfg.images_scale
    if cfg.docling_artifacts_path:
        opts.artifacts_path = cfg.docling_artifacts_path
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


# --------------------------------------------------------------------------- helpers
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def table_has_text(table: TableItem) -> bool:
    return any(c.text.strip() for c in table.data.table_cells)


def docling_table_grid(table: TableItem, page_h: float) -> dict:
    cells = [{
        "row": c.start_row_offset_idx, "col": c.start_col_offset_idx,
        "row_span": c.row_span, "col_span": c.col_span,
        "text": c.text, "column_header": c.column_header, "row_header": c.row_header,
        "bbox": to_top_left(c.bbox, page_h) if c.bbox else None,
    } for c in table.data.table_cells]
    grid = [[c.text for c in row] for row in table.data.grid]
    return {"num_rows": table.data.num_rows, "num_cols": table.data.num_cols, "grid": grid, "cells": cells}


# --------------------------------------------------------------------------- main conversion
def convert(pdf: Path, out_dir: Path, cfg: Config) -> dict:
    t0 = time.time()
    converter = build_docling(cfg)
    doc: DoclingDocument = converter.convert(str(pdf)).document
    del converter                                 # free Docling's models before PaddleOCR needs the memory
    gc.collect()
    out_dir.mkdir(parents=True, exist_ok=True)
    doc.save_as_json(out_dir / f"{pdf.stem}.docling.json")      # saved first: Docling work is never lost
    log.info("Docling finished in %.1fs", time.time() - t0)

    pages: dict[int, dict] = {
        no: {"page_no": no, "width": round(p.size.width, 2), "height": round(p.size.height, 2),
             "page_type": "digital", "elements": []}
        for no, p in doc.pages.items()
    }
    text_chars = {no: 0 for no in pages}          # real body text only (headers/footers excluded)
    counter = {"text": 0, "digital_table": 0, "image_region": 0, "skipped_picture": 0}
    pending: list[tuple[int, dict, object, list[float]]] = []   # (page, element, PIL image, origin)

    for item, _level in doc.iterate_items():
        if not getattr(item, "prov", None):
            continue
        prov = item.prov[0]
        no = prov.page_no
        size = doc.pages[no].size
        bbox = to_top_left(prov.bbox, size.height)
        eid = f"p{no}-e{len(pages[no]['elements'])}"

        if isinstance(item, TableItem) and table_has_text(item):
            pages[no]["elements"].append({
                "id": eid, "type": "table", "bbox": bbox, "source": "docling/text_layer",
                "caption": item.caption_text(doc) or None, "table": docling_table_grid(item, size.height)})
            counter["digital_table"] += 1

        elif isinstance(item, (PictureItem, TableItem)):
            # A picture, or a table Docling saw but could not read: pixels only. OCR comes later,
            # once we know which pages are scanned (those get one whole-page OCR instead).
            share = page_share(bbox, size.width, size.height)
            if isinstance(item, PictureItem) and share < cfg.min_picture_share:
                counter["skipped_picture"] += 1
                pages[no]["elements"].append({"id": eid, "type": "decorative_image", "bbox": bbox,
                                              "page_share": round(share, 4), "source": "docling/layout"})
                continue
            img = item.get_image(doc)
            if img is None:
                log.warning("page %s: no image for %s, skipped", no, eid)
                continue
            el = {"id": eid, "type": "image_region", "docling_label": item.label.value,
                  "bbox": bbox, "page_share": round(share, 4), "source": "paddleocr", "paddle": None}
            pages[no]["elements"].append(el)
            pending.append((no, el, img, bbox))

        elif isinstance(item, TextItem):
            el = {"id": eid, "type": item.label.value, "text": item.text, "bbox": bbox,
                  "source": "docling/text_layer"}
            if hasattr(item, "level"):                      # section headers: heading depth
                el["level"] = item.level
            if hasattr(item, "enumerated"):                 # list items: numbered or bulleted
                el["enumerated"] = item.enumerated
                el["marker"] = getattr(item, "marker", None)
            pages[no]["elements"].append(el)
            if item.label not in (DocItemLabel.PAGE_HEADER, DocItemLabel.PAGE_FOOTER):
                text_chars[no] += len(item.text.strip())
            counter["text"] += 1

    # A page with (almost) no body text is a scan, even if it has a real "Page 8 of 30" footer.
    # Whole-page OCR for those; region OCR only for the other pages.
    jobs: list[tuple[int, dict, object, list[float]]] = []
    for no, page in pages.items():
        page_img = doc.pages[no].image.pil_image if doc.pages[no].image else None
        if text_chars[no] < cfg.min_page_text_chars and page_img is not None:
            page["elements"] = [e for e in page["elements"] if e["type"] != "image_region"]
            el = {"id": f"p{no}-full", "type": "image_region", "docling_label": "page",
                  "bbox": [0, 0, page["width"], page["height"]], "page_share": 1.0,
                  "source": "paddleocr", "paddle": None}
            page["elements"].append(el)
            page["page_type"] = "scanned"
            jobs.append((no, el, page_img, [0, 0]))
    scanned = {no for no, *_ in jobs}
    for no, el, img, origin in pending:
        if no in scanned:
            continue
        if pages[no]["page_type"] == "digital":
            pages[no]["page_type"] = "mixed"
        jobs.append((no, el, img, origin))
    counter["image_region"] = len(jobs)

    failures: list[dict] = []
    if jobs:
        runner = PaddleRunner(cfg.paddle_device, cfg.use_chart_recognition, cfg.images_scale, cfg.ocr_timeout,
                              threads=cfg.ocr_threads)
        try:
            for i, (no, el, img, origin) in enumerate(jobs, start=1):
                t = time.time()
                result, err = runner.read(img, origin)
                el["paddle"] = result
                if err:
                    el["error"] = err
                    failures.append({"element": el["id"], "page": no, "error": err})
                log.info("OCR %d/%d (page %d, %s) %s in %.0fs", i, len(jobs), no, el["id"],
                         "FAILED" if err else "ok", time.time() - t)
        finally:
            runner.close()

    page_list = [pages[n] for n in sorted(pages)]
    outline = annotate_structure(page_list)   # reading-order index, section paths, heading tree

    result = {
        "schema_version": SCHEMA_VERSION,
        "source_file": pdf.name,
        "sha256": sha256(pdf),
        "coordinates": "PDF points, top-left origin, [left, top, right, bottom]",
        "summary": {
            "page_count": len(pages),
            "page_types": {t: sum(1 for p in pages.values() if p["page_type"] == t)
                           for t in ("digital", "mixed", "scanned")},
            "pages_with_image_regions": [n for n, p in pages.items() if p["page_type"] != "digital"],
            "element_counts": counter,
            "ocr_failures": failures,
            "seconds": round(time.time() - t0, 1),
        },
        "outline": outline,
        "pages": page_list,
    }

    (out_dir / f"{pdf.stem}.stage2.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 2: PDF -> JSON with Docling + PaddleOCR")
    ap.add_argument("pdf", nargs="+", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path("out"))
    ap.add_argument("--no-charts", action="store_true", help="skip chart-to-table model")
    ap.add_argument("--scale", type=float, default=2.0, help="crop render scale (2.0 = 144 DPI)")
    ap.add_argument("--docling-models", help="local Docling model folder (offline)")
    ap.add_argument("--device", help='Paddle device, e.g. "cpu" or "gpu:0"')
    ap.add_argument("--ocr-threads", type=int, default=4, help="OCR CPU threads (more = more memory)")
    ap.add_argument("--ocr-timeout", type=float, default=1800.0, help="seconds allowed per OCR image")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = Config(images_scale=a.scale, use_chart_recognition=not a.no_charts,
                 docling_artifacts_path=a.docling_models, paddle_device=a.device,
                 ocr_timeout=a.ocr_timeout, ocr_threads=a.ocr_threads)
    for pdf in a.pdf:
        r = convert(pdf, a.out, cfg)
        log.info("%s: %s", pdf.name, json.dumps(r["summary"]))


if __name__ == "__main__":
    main()
