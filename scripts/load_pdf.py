"""Load and validate a PDF before conversion.

    python scripts/load_pdf.py path/to/report.pdf

Checks that the file exists, is a readable (unencrypted) PDF, and reports basic facts
that decide how convert.py should treat it: page count, size, hash, and how many pages
carry a text layer (pages without one are scanned and will go to PaddleOCR).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

PDF_MAGIC = b"%PDF-"


class PdfLoadError(Exception):
    """The file cannot be used as input."""


@dataclass
class LoadedPdf:
    path: Path
    name: str
    size_bytes: int
    sha256: str
    page_count: int
    pdf_version: str
    metadata: dict = field(default_factory=dict)
    pages_with_text: list[int] = field(default_factory=list)     # 1-based
    pages_without_text: list[int] = field(default_factory=list)  # likely scanned

    def to_dict(self) -> dict:
        d = asdict(self)
        d["path"] = str(self.path)
        return d


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_pdf(path: str | Path, min_text_chars: int = 30) -> LoadedPdf:
    """Validate and inspect a PDF. Raises PdfLoadError with a clear message on failure."""
    path = Path(path)
    if not path.is_file():
        raise PdfLoadError(f"File not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise PdfLoadError(f"Not a .pdf file: {path.name}")
    with open(path, "rb") as f:
        head = f.read(1024)
    if PDF_MAGIC not in head:
        raise PdfLoadError(f"{path.name} does not look like a PDF (missing %PDF- header)")

    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            raise PdfLoadError(f"{path.name} is encrypted; decrypt it first")
        n = len(reader.pages)
        if n == 0:
            raise PdfLoadError(f"{path.name} has no pages")
        with_text, without_text = [], []
        for i, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            (with_text if len(text) >= min_text_chars else without_text).append(i)
        info = reader.metadata or {}
        meta = {k.lstrip("/"): str(v) for k, v in info.items()}
    except PdfReadError as e:
        raise PdfLoadError(f"{path.name} is corrupt or unreadable: {e}") from e

    version = head.split(PDF_MAGIC, 1)[1][:3].decode("ascii", "replace")
    return LoadedPdf(path=path, name=path.name, size_bytes=path.stat().st_size, sha256=_sha256(path),
                     page_count=n, pdf_version=version, metadata=meta,
                     pages_with_text=with_text, pages_without_text=without_text)


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate and inspect a PDF")
    ap.add_argument("pdf", type=Path)
    a = ap.parse_args()
    try:
        print(json.dumps(load_pdf(a.pdf).to_dict(), indent=2, ensure_ascii=False))
    except PdfLoadError as e:
        raise SystemExit(f"error: {e}")


if __name__ == "__main__":
    main()
