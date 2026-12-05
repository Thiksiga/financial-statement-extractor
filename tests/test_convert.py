"""All tests for the PDF -> JSON conversion, in one file.

Sections
  1. Output validator    - format/structure rules every converted document must satisfy
  2. html_table          - OCR table HTML -> grid (edge cases)
  3. structure helpers   - reading order, section paths, outline, geometry
  4. load_pdf            - input validation and edge cases
  5. number parsing      - value normalisation used when comparing figures
  6. real conversion     - convert.py on real PDFs: completeness, tables, values, structure
                           (skipped automatically when Docling is not installed)

Run:  python -m pytest tests -v
Put extra PDFs in tests/data/ and they are converted and checked too.
"""
from __future__ import annotations

import copy
import re
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "scripts"):          # make `utilities` and `scripts/*` importable
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from load_pdf import PdfLoadError, load_pdf                              # noqa: E402
from utilities.html_table import html_to_grid                            # noqa: E402
from utilities.structure import annotate_structure, crop_box_to_page, page_share  # noqa: E402

DATA = Path(__file__).parent / "data"
PDFS = sorted(DATA.glob("*.pdf")) if DATA.is_dir() else []

# =========================================================================== 1. validator
TEXT_TYPES = {"text", "paragraph", "section_header", "title", "list_item", "caption",
              "footnote", "page_header", "page_footer", "code", "formula"}
TOP_KEYS = {"schema_version", "source_file", "sha256", "coordinates", "summary", "outline", "pages"}


def _bbox_ok(b, w, h, tol=2.0) -> bool:
    return (isinstance(b, list) and len(b) == 4 and all(isinstance(x, (int, float)) for x in b)
            and b[0] <= b[2] and b[1] <= b[3]
            and b[0] >= -tol and b[1] >= -tol and b[2] <= w + tol and b[3] <= h + tol)


def validate(doc: dict) -> list[str]:
    """Return a list of problems with a stage2 document (empty list = valid)."""
    missing = TOP_KEYS - doc.keys()
    if missing:
        return [f"missing top-level keys: {sorted(missing)}"]
    errs: list[str] = []
    if not str(doc["schema_version"]).startswith("stage2/"):
        errs.append("bad schema_version")
    if len(doc["sha256"]) != 64:
        errs.append("sha256 is not 64 hex chars")
    pages = doc["pages"]
    if doc["summary"].get("page_count") != len(pages):
        errs.append("summary.page_count does not match number of pages")
    ids: set[str] = set()
    orders: list[int] = []
    for i, p in enumerate(pages, start=1):
        if p.get("page_no") != i:
            errs.append(f"page {i}: page_no out of sequence")
        if p.get("page_type") not in ("digital", "mixed", "scanned"):
            errs.append(f"page {i}: bad page_type")
        w, h = p.get("width", 0), p.get("height", 0)
        if w <= 0 or h <= 0:
            errs.append(f"page {i}: bad size")
        for e in p.get("elements", []):
            eid = e.get("id", "?")
            if eid in ids:
                errs.append(f"duplicate element id {eid}")
            ids.add(eid)
            orders.append(e.get("order", -1))
            if not isinstance(e.get("section_path"), list):
                errs.append(f"{eid}: missing section_path")
            if not _bbox_ok(e.get("bbox"), w, h):
                errs.append(f"{eid}: bad bbox {e.get('bbox')}")
            t = e.get("type")
            if t == "table":
                tb = e.get("table", {})
                grid = tb.get("grid", [])
                if len(grid) != tb.get("num_rows") or any(len(r) != tb.get("num_cols") for r in grid):
                    errs.append(f"{eid}: table grid is not rectangular / dimensions mismatch")
                for c in tb.get("cells", []):
                    if c["row"] + c["row_span"] > tb.get("num_rows", 0) or \
                       c["col"] + c["col_span"] > tb.get("num_cols", 0):
                        errs.append(f"{eid}: cell at ({c['row']},{c['col']}) spans outside the table")
            elif t == "image_region":
                pd = e.get("paddle")
                if pd is None and e.get("error"):
                    continue                      # OCR failed and the failure is recorded: acceptable
                if not isinstance(pd, dict) or not {"blocks", "tables"} <= pd.keys():
                    errs.append(f"{eid}: image_region lacks paddle blocks/tables")
                for tb in (pd or {}).get("tables", []):
                    rows = tb.get("grid", {}).get("grid", [])
                    if len({len(r) for r in rows}) > 1:
                        errs.append(f"{eid}: OCR table grid is ragged")
            elif t in TEXT_TYPES:
                if not isinstance(e.get("text"), str):
                    errs.append(f"{eid}: text element has no text")
    if orders != list(range(len(orders))):
        errs.append("element `order` is not 0..n-1 in reading order")
    return errs


SAMPLE = {
    "schema_version": "stage2/1.0", "source_file": "r.pdf", "sha256": "a" * 64,
    "coordinates": "PDF points, top-left origin, [left, top, right, bottom]",
    "summary": {"page_count": 1}, "outline": [],
    "pages": [{"page_no": 1, "width": 600, "height": 800, "page_type": "mixed", "elements": [
        {"id": "p1-e0", "type": "section_header", "text": "Balance sheet", "bbox": [10, 10, 200, 30],
         "order": 0, "section_path": ["Balance sheet"], "level": 1},
        {"id": "p1-e1", "type": "table", "bbox": [10, 40, 300, 200], "order": 1,
         "section_path": ["Balance sheet"],
         "table": {"num_rows": 2, "num_cols": 2, "grid": [["", "2024"], ["Cash", "100"]],
                   "cells": [{"row": 1, "col": 0, "row_span": 1, "col_span": 2, "text": "Cash"}]}},
        {"id": "p1-e2", "type": "image_region", "bbox": [10, 300, 300, 500], "order": 2,
         "section_path": ["Balance sheet"],
         "paddle": {"blocks": [], "tables": [{"html": "", "grid": {"grid": [["a", "b"]]}}]}},
    ]}],
}


def test_validator_accepts_good_document():
    assert validate(SAMPLE) == []


@pytest.mark.parametrize("mutate, needle", [
    (lambda d: d["pages"][0]["elements"][1]["table"]["grid"].__setitem__(1, ["Cash"]), "rectangular"),
    (lambda d: d["pages"][0]["elements"][0].__setitem__("bbox", [10, 10, 9999, 30]), "bad bbox"),
    (lambda d: d["pages"][0]["elements"][0].__setitem__("bbox", [50, 10, 20, 30]), "bad bbox"),
    (lambda d: d["pages"][0]["elements"][2].__setitem__("id", "p1-e0"), "duplicate"),
    (lambda d: d["summary"].__setitem__("page_count", 5), "page_count"),
    (lambda d: d.pop("outline"), "missing top-level"),
    (lambda d: d["pages"][0].__setitem__("page_type", "weird"), "page_type"),
    (lambda d: d["pages"][0].__setitem__("page_no", 3), "out of sequence"),
    (lambda d: d["pages"][0]["elements"][2].pop("paddle"), "lacks paddle"),
    (lambda d: d["pages"][0]["elements"][0].__setitem__("order", 7), "order"),
    (lambda d: d["pages"][0]["elements"][1]["table"]["cells"][0].__setitem__("col_span", 5), "spans outside"),
    (lambda d: d["pages"][0]["elements"][0].pop("text"), "no text"),
    (lambda d: d.__setitem__("sha256", "abc"), "sha256"),
])
def test_validator_detects_problem(mutate, needle):
    d = copy.deepcopy(SAMPLE)
    mutate(d)
    assert needle in " | ".join(validate(d))


# =========================================================================== 2. html_table
def test_html_spans_expand_into_rectangular_grid():
    g = html_to_grid("<table><tr><th colspan=2>A</th></tr><tr><td rowspan=2>x</td><td>y</td></tr>"
                     "<tr><td>z</td></tr></table>")
    assert g["grid"] == [["A", "A"], ["x", "y"], ["x", "z"]]
    assert (g["num_rows"], g["num_cols"]) == (3, 2)
    assert g["cells"][0]["column_header"] is True
    assert g["cells"][1]["row_span"] == 2


@pytest.mark.parametrize("html, grid", [
    ("", []),
    (None, []),
    ("<table></table>", []),
    ("<p>no table here</p>", []),
    ("<tr><td>  a \n b </td></tr>", [["a b"]]),                          # whitespace collapsed
    ("<td>x</td><td>y</td>", [["x", "y"]]),                              # no <tr>
    ("<tr><td colspan=abc>a</td></tr>", [["a"]]),                        # garbage span -> 1
    ("<tr><td colspan=0>a</td></tr>", [["a"]]),                          # zero span -> 1
    ("<tr><td>1</td></tr><tr><td>1</td><td>2</td></tr>", [["1", ""], ["1", "2"]]),  # ragged rows padded
    ("<tr><td>(1,234)</td><td>€ 5.0%</td></tr>", [["(1,234)", "€ 5.0%"]]),  # figures kept verbatim
    ("<tr><td></td><td>x</td></tr>", [["", "x"]]),                       # empty cell kept
    ("<tr><td>a<br>b</td></tr>", [["ab"]]),
])
def test_html_edge_cases(html, grid):
    assert html_to_grid(html)["grid"] == grid


def test_html_rowspan_past_last_row_does_not_crash():
    g = html_to_grid("<tr><td rowspan=5>a</td><td>b</td></tr>")
    assert len({len(r) for r in g["grid"]}) == 1 and g["grid"][0] == ["a", "b"]


def test_html_malformed_unclosed_tags():
    g = html_to_grid("<table><tr><td>a<td>b<tr><td>c")
    assert g["grid"] == [["a", "b"], ["c", ""]]


# =========================================================================== 3. structure
def _pg(no, *els):
    return {"page_no": no, "elements": list(els)}


def _el(i, typ, text="", **kw):
    return {"id": i, "type": typ, "text": text, **kw}


def test_outline_nests_by_level_and_sets_section_paths():
    pages = [_pg(1, _el("a", "title", "Report"), _el("b", "section_header", "Intro", level=1),
                 _el("c", "text", "para"), _el("d", "section_header", "Sub", level=2)),
             _pg(2, _el("e", "text", "more"), _el("f", "section_header", "Next", level=1),
                 _el("g", "text", "x"))]
    outline = annotate_structure(pages)
    assert [n["title"] for n in outline] == ["Report"]
    top = outline[0]["children"]
    assert [n["title"] for n in top] == ["Intro", "Next"]
    assert top[0]["children"][0]["title"] == "Sub"
    els = {e["id"]: e for p in pages for e in p["elements"]}
    assert els["c"]["section_path"] == ["Report", "Intro"]
    assert els["e"]["section_path"] == ["Report", "Intro", "Sub"]    # carries across pages
    assert els["g"]["section_path"] == ["Report", "Next"]
    assert [e["order"] for p in pages for e in p["elements"]] == list(range(7))


def test_outline_without_headings_and_empty_pages():
    pages = [_pg(1, _el("a", "text", "x")), _pg(2)]
    assert annotate_structure(pages) == []
    assert pages[0]["elements"][0]["section_path"] == []


def test_outline_skipped_and_missing_levels():
    pages = [_pg(1, _el("a", "section_header", "H1", level=1), _el("b", "section_header", "H3", level=3),
                 _el("c", "section_header", "NoLevel"))]
    outline = annotate_structure(pages)
    assert outline[0]["children"][0]["title"] == "H3"                  # level gap tolerated
    assert [n["title"] for n in outline] == ["H1", "NoLevel"]          # missing level treated as 1


def test_geometry_helpers():
    assert crop_box_to_page([20, 40, 60, 80], [100, 200], 2.0) == [110.0, 220.0, 130.0, 240.0]
    assert page_share([0, 0, 50, 50], 100, 100) == 0.25
    assert page_share([0, 0, 50, 50], 0, 100) == 0.0                   # degenerate page size


# =========================================================================== 4. load_pdf
def make_pdf(path, lines=("Annual report 2024 - consolidated statement of financial position",)):
    """Write a minimal one-page digital PDF, one text line per entry."""
    ops = b"".join(f"BT /F1 12 Tf 50 {700 - 20 * i} Td ({t}) Tj ET\n".encode() for i, t in enumerate(lines))
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length %d >>\nstream\n" % len(ops) + ops + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offs = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offs)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (len(objs) + 1, xref)
    path.write_bytes(out)
    return path


def test_load_digital_pdf(tmp_path):
    r = load_pdf(make_pdf(tmp_path / "a.pdf"))
    assert r.page_count == 1
    assert r.pages_with_text == [1] and r.pages_without_text == []
    assert len(r.sha256) == 64 and r.pdf_version == "1.4"
    assert r.to_dict()["name"] == "a.pdf"


def test_load_page_without_text_flagged_as_scanned(tmp_path):
    assert load_pdf(make_pdf(tmp_path / "b.pdf", ["x"])).pages_without_text == [1]


def test_load_uppercase_extension_ok(tmp_path):
    assert load_pdf(make_pdf(tmp_path / "A.PDF")).page_count == 1


def test_load_same_bytes_same_hash(tmp_path):
    a, b = make_pdf(tmp_path / "a.pdf"), make_pdf(tmp_path / "b.pdf")
    assert load_pdf(a).sha256 == load_pdf(b).sha256


@pytest.mark.parametrize("name, content, match", [
    ("a.txt", b"hi", "Not a .pdf"),
    ("fake.pdf", b"hello", "header"),
    ("empty.pdf", b"", "header"),
    ("trunc.pdf", b"%PDF-1.4\n1 0 obj\n<<", "corrupt|unreadable|EOF|PDF"),
])
def test_load_rejects_bad_files(tmp_path, name, content, match):
    f = tmp_path / name
    f.write_bytes(content)
    with pytest.raises(PdfLoadError, match=match):
        load_pdf(f)


def test_load_missing_file_and_directory(tmp_path):
    with pytest.raises(PdfLoadError, match="not found"):
        load_pdf(tmp_path / "nope.pdf")
    with pytest.raises(PdfLoadError, match="not found"):
        load_pdf(tmp_path)


# =========================================================================== 4b. OCR worker isolation
def _fake_worker(tmp_path, body):
    script = tmp_path / "fake_worker.py"
    script.write_text(body, encoding="utf-8")
    return [sys.executable, str(script)]


_OK = """
import sys, json
for line in sys.stdin:
    job = json.loads(line)
    print('noise that is not a result', flush=True)
    out = {'ok': True, 'result': {'blocks': [], 'tables': [], 'engine': 'fake'}}
    open(job['result_path'], 'w').write(json.dumps(out))
    print('@@DONE@@', job['id'], flush=True)
"""

_CRASH = """
import sys, os
sys.stdin.readline()
os._exit(3)
"""

_HANG = """
import sys, time
sys.stdin.readline()
time.sleep(60)
"""

_PY_ERROR = """
import sys, json
for line in sys.stdin:
    job = json.loads(line)
    open(job['result_path'], 'w').write(json.dumps({'ok': False, 'error': 'ValueError: bad image'}))
    print('@@DONE@@', job['id'], flush=True)
"""

_CRASH_ONCE = """
import os, sys, json
flag = {flag!r}
for line in sys.stdin:
    job = json.loads(line)
    if not os.path.exists(flag):
        open(flag, 'w').write('x')
        os._exit(9)
    open(job['result_path'], 'w').write(json.dumps({{'ok': True, 'result': {{'blocks': [], 'tables': []}}}}))
    print('@@DONE@@', job['id'], flush=True)
"""


def _runner(tmp_path, body, timeout=20, retries=1):
    from PIL import Image

    from utilities.paddle_worker import PaddleRunner
    r = PaddleRunner(None, False, 2.0, timeout=timeout, retries=retries,
                     worker_cmd=_fake_worker(tmp_path, body))
    return r, Image.new("RGB", (10, 10), "white")


def test_worker_returns_result_and_ignores_stdout_noise(tmp_path):
    r, img = _runner(tmp_path, _OK)
    try:
        res, err = r.read(img, [0, 0])
        res2, err2 = r.read(img, [0, 0])           # same process serves a second job
    finally:
        r.close()
    assert err is None and res["engine"] == "fake"
    assert err2 is None and res2 is not None


_ENV_PID = """
import sys, json, os
for line in sys.stdin:
    job = json.loads(line)
    res = {'blocks': [], 'tables': [], 'pid': os.getpid(), 'threads': os.environ.get('OPENBLAS_NUM_THREADS')}
    open(job['result_path'], 'w').write(json.dumps({'ok': True, 'result': res}))
    print('@@DONE@@', job['id'], flush=True)
"""


def test_worker_gets_thread_limit_and_fresh_process_per_job(tmp_path):
    from PIL import Image

    from utilities.paddle_worker import PaddleRunner
    img = Image.new("RGB", (10, 10), "white")
    for fresh, same_pid in ((True, False), (False, True)):
        r = PaddleRunner(None, False, 2.0, threads=3, fresh_worker_per_job=fresh,
                         worker_cmd=_fake_worker(tmp_path, _ENV_PID))
        try:
            a, _ = r.read(img, [0, 0])
            b, _ = r.read(img, [0, 0])
        finally:
            r.close()
        assert a["threads"] == "3"
        assert (a["pid"] == b["pid"]) is same_pid


def test_worker_crash_is_reported_not_raised(tmp_path):
    r, img = _runner(tmp_path, _CRASH)
    try:
        res, err = r.read(img, [0, 0])
    finally:
        r.close()
    assert res is None and "died" in err and "3" in err


def test_worker_recovers_after_crash_on_retry(tmp_path):
    flag = (tmp_path / "crashed").as_posix()
    r, img = _runner(tmp_path, _CRASH_ONCE.format(flag=flag))
    try:
        res, err = r.read(img, [0, 0])
    finally:
        r.close()
    assert err is None and res is not None          # first attempt crashed, restart succeeded


def test_worker_hang_times_out(tmp_path):
    r, img = _runner(tmp_path, _HANG, timeout=2, retries=0)
    try:
        res, err = r.read(img, [0, 0])
    finally:
        r.close()
    assert res is None and "timed out" in err


def test_worker_python_error_is_reported(tmp_path):
    r, img = _runner(tmp_path, _PY_ERROR, retries=0)
    try:
        res, err = r.read(img, [0, 0])
    finally:
        r.close()
    assert res is None and "bad image" in err


def test_validator_accepts_recorded_ocr_failure_but_not_silent_none():
    d = copy.deepcopy(SAMPLE)
    d["pages"][0]["elements"][2].update({"paddle": None, "error": "timed out"})
    assert validate(d) == []
    d["pages"][0]["elements"][2].pop("error")
    assert "lacks paddle" in " | ".join(validate(d))


# =========================================================================== 5. number parsing
def parse_number(text: str) -> Decimal | None:
    """Normalise a financial figure: '(1,234)' -> -1234, '$ 1 200.5' -> 1200.5, '12%' -> 12, '-'/'—' -> None."""
    t = text.strip()
    if not t or t in {"-", "–", "—", "nil", "n/a"}:
        return None
    neg = t.startswith("(") and t.endswith(")") or t.startswith(("-", "−", "–"))
    m = re.search(r"\d[\d.]*", re.sub(r"(?<=\d)[,\s](?=\d)", "", t))   # drop thousands separators
    if not m:
        return None
    t = m.group()
    try:
        v = Decimal(t)
    except InvalidOperation:
        return None
    return -v if neg else v


@pytest.mark.parametrize("text, value", [
    ("1,234", 1234), ("(1,234)", -1234), ("-5", -5), ("−5", -5), ("$ 1 200.50", Decimal("1200.50")),
    ("12%", 12), ("Rs. 3,000", 3000), ("—", None), ("", None), ("n/a", None), ("abc", None),
    ("0", 0), ("1.2.3", None),
])
def test_parse_number(text, value):
    assert parse_number(text) == (None if value is None else Decimal(value))


def test_parse_number_arithmetic_check_catches_wrong_digit():
    revenue, cogs, gross_ok, gross_bad = map(parse_number, ["1,000", "(400)", "600", "680"])
    assert revenue + cogs == gross_ok
    assert revenue + cogs != gross_bad


# =========================================================================== 6. real conversion
def _tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9][A-Za-z0-9.,%/-]*", text)


def _norm(tok: str) -> str:
    return tok.strip(".,-/").lower()


def reference_pages(pdf: Path) -> list[str]:
    """Independent text extraction (pypdf) used as ground truth."""
    from pypdf import PdfReader
    return [(p.extract_text() or "") for p in PdfReader(str(pdf)).pages]


def output_text(page: dict) -> str:
    """Every piece of text the converter produced for one page."""
    parts: list[str] = []
    for e in page["elements"]:
        if "text" in e:
            parts.append(e["text"])
        if e["type"] == "table":
            parts += [c for row in e["table"]["grid"] for c in row]
        if e["type"] == "image_region":
            pd = e["paddle"]
            parts += [b.get("content") or "" for b in pd["blocks"]]
            parts += [c for t in pd["tables"] for row in t["grid"]["grid"] for c in row]
    return "\n".join(parts)


@pytest.fixture(scope="module")
def converted(tmp_path_factory):
    """Convert each PDF in tests/data once; skipped if Docling is missing."""
    pytest.importorskip("docling")
    from convert import Config, convert
    out = {}
    for pdf in PDFS:
        out[pdf.name] = (pdf, convert(pdf, tmp_path_factory.mktemp(pdf.stem), Config()))
    return out


needs_pdfs = pytest.mark.skipif(not PDFS, reason="no PDFs in tests/data")


@needs_pdfs
def test_real_format_and_files(converted):
    for pdf, doc in converted.values():
        assert validate(doc) == [], pdf.name
        assert doc["source_file"] == pdf.name
        assert doc["sha256"] == load_pdf(pdf).sha256
        assert doc["summary"]["page_count"] == load_pdf(pdf).page_count
        assert all(p["elements"] for p in doc["pages"]), f"{pdf.name}: a page has no content"


@needs_pdfs
def test_real_no_missing_text(converted):
    """Every word and every number in the PDF's own text must appear in the JSON."""
    for pdf, doc in converted.values():
        for page, ref in zip(doc["pages"], reference_pages(pdf)):
            got = {_norm(t) for t in _tokens(output_text(page))}
            ref_tokens = [_norm(t) for t in _tokens(ref) if _norm(t)]
            numbers = [t for t in ref_tokens if any(c.isdigit() for c in t)]
            missing_nums = [t for t in numbers if t not in got]
            assert not missing_nums, f"{pdf.name} p{page['page_no']}: numbers missing {missing_nums[:10]}"
            words = [t for t in ref_tokens if t not in numbers]
            recall = sum(t in got for t in words) / max(1, len(words))
            assert recall >= 0.97, f"{pdf.name} p{page['page_no']}: word recall {recall:.3f}"


@needs_pdfs
def test_real_table_structure(converted):
    for pdf, doc in converted.values():
        for page in doc["pages"]:
            for e in page["elements"]:
                if e["type"] != "table":
                    continue
                tb = e["table"]
                assert tb["num_rows"] >= 1 and tb["num_cols"] >= 1, e["id"]
                assert all(len(r) == tb["num_cols"] for r in tb["grid"]), e["id"]
                # a cell's own text must sit at its anchor position in the grid
                for c in tb["cells"]:
                    assert tb["grid"][c["row"]][c["col"]] == c["text"], f"{e['id']} cell {c['row']},{c['col']}"
                assert any(cell.strip() for row in tb["grid"] for cell in row), f"{e['id']} is empty"


@needs_pdfs
def test_real_table_values_exist_in_source(converted):
    """Every numeric cell must be a figure that is really on that page of the PDF (no invented/garbled values)."""
    for pdf, doc in converted.values():
        for page, ref in zip(doc["pages"], reference_pages(pdf)):
            ref_nums = {_norm(t) for t in _tokens(ref)}
            for e in page["elements"]:
                if e["type"] != "table":
                    continue
                for row in e["table"]["grid"]:
                    for cell in row:
                        for tok in _tokens(cell):
                            if any(ch.isdigit() for ch in tok):
                                assert _norm(tok) in ref_nums, f"{e['id']}: '{tok}' not in source page"


@needs_pdfs
def test_real_structure_and_reading_order(converted):
    for pdf, doc in converted.values():
        heads = [e for p in doc["pages"] for e in p["elements"] if e["type"] in ("title", "section_header")]
        titles_in_outline: list[str] = []

        def walk(nodes):
            for n in nodes:
                titles_in_outline.append(n["title"])
                walk(n["children"])
        walk(doc["outline"])
        assert titles_in_outline == [h["text"] for h in heads], "outline must mirror headings in order"
        # on a single-column page, elements run top to bottom (small tolerance for side-by-side blocks)
        for p in doc["pages"]:
            tops = [e["bbox"][1] for e in p["elements"] if e["type"] in ("text", "paragraph")]
            inversions = sum(b < a - 200 for a, b in zip(tops, tops[1:]))
            assert inversions <= max(1, len(tops) // 10), f"p{p['page_no']}: reading order looks scrambled"


@needs_pdfs
def test_real_output_is_deterministic_and_json_roundtrips(converted, tmp_path):
    import json

    from convert import Config, convert
    pdf, first = next(iter(converted.values()))
    second = convert(pdf, tmp_path, Config())
    strip = lambda d: {**d, "summary": {k: v for k, v in d["summary"].items() if k != "seconds"}}  # noqa: E731
    assert strip(first) == strip(second)
    written = json.loads((tmp_path / f"{pdf.stem}.stage2.json").read_text(encoding="utf-8"))
    assert strip(written) == strip(second)
    assert (tmp_path / f"{pdf.stem}.docling.json").exists()


def test_real_generated_pdf_exact_text(tmp_path):
    """Edge case: a tiny generated PDF must come back with exactly the text we put in, in order."""
    pytest.importorskip("docling")
    from convert import Config, convert
    lines = ["Revenue 1250000", "Cost of sales 400000", "Gross profit 850000"]
    pdf = make_pdf(tmp_path / "tiny.pdf", lines)
    doc = convert(pdf, tmp_path / "out", Config())
    assert validate(doc) == []
    text = output_text(doc["pages"][0])
    for token in ("Revenue", "1250000", "400000", "850000", "Gross", "profit"):
        assert token in text
    assert doc["pages"][0]["page_type"] == "digital"
    assert parse_number("1250000") - parse_number("400000") == parse_number("850000")


def test_real_corrupt_input_rejected_before_conversion(tmp_path):
    """Edge case: unusable files fail with a clear error instead of a Docling stack trace."""
    f = tmp_path / "bad.pdf"
    f.write_bytes(b"not a pdf")
    with pytest.raises(PdfLoadError):
        load_pdf(f)
