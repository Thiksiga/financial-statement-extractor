"""Convert an HTML <table> (as produced by PaddleOCR) into a rectangular grid of cell dicts."""
from __future__ import annotations

from html.parser import HTMLParser


class _TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[dict]] = []
        self._cell: dict | None = None

    def _close_cell(self) -> None:
        if self._cell is not None:
            self._cell["text"] = " ".join(self._cell["text"].split())
            self.rows[-1].append(self._cell)
            self._cell = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in ("tr", "td", "th"):
            self._close_cell()          # tolerate unclosed <td>/<tr>
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th"):
            if not self.rows:
                self.rows.append([])
            self._cell = {"text": "", "row_span": _int(a.get("rowspan")),
                          "col_span": _int(a.get("colspan")), "header": tag == "th"}

    def handle_endtag(self, tag):
        if tag in ("td", "th", "tr"):
            self._close_cell()

    def handle_data(self, data):
        if self._cell is not None:
            self._cell["text"] += data


def _int(v) -> int:
    try:
        return max(1, int(v))
    except (TypeError, ValueError):
        return 1


def html_to_grid(html: str) -> dict:
    """Return {"num_rows", "num_cols", "grid": [[text]], "cells": [{row, col, row_span, col_span, text}]}.
    Spanned cells repeat their text across the area they cover in `grid`."""
    p = _TableParser()
    p.feed(html or "")
    p.close()
    p._close_cell()
    occupied: dict[tuple[int, int], str] = {}
    cells = []
    for r, row in enumerate(p.rows):
        c = 0
        for cell in row:
            while (r, c) in occupied:
                c += 1
            for dr in range(cell["row_span"]):
                for dc in range(cell["col_span"]):
                    occupied[(r + dr, c + dc)] = cell["text"]
            cells.append({"row": r, "col": c, "row_span": cell["row_span"],
                          "col_span": cell["col_span"], "text": cell["text"],
                          "column_header": cell["header"]})
            c += cell["col_span"]
    n_rows = max((k[0] for k in occupied), default=-1) + 1
    n_cols = max((k[1] for k in occupied), default=-1) + 1
    grid = [[occupied.get((r, c), "") for c in range(n_cols)] for r in range(n_rows)]
    return {"num_rows": n_rows, "num_cols": n_cols, "grid": grid, "cells": cells}
