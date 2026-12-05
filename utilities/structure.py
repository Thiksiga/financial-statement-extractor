"""Pure helpers (no Docling/Paddle imports) that give the converted JSON its document structure."""
from __future__ import annotations

HEADING_TYPES = ("title", "section_header")


def crop_box_to_page(box_px: list[float], crop_origin: list[float], scale: float) -> list[float]:
    """Map a PaddleOCR box (pixels inside a crop) back to page coordinates (points)."""
    x0, y0 = crop_origin[0], crop_origin[1]
    l, t, r, b = box_px[:4]
    return [round(x0 + l / scale, 2), round(y0 + t / scale, 2),
            round(x0 + r / scale, 2), round(y0 + b / scale, 2)]


def page_share(bbox: list[float], width: float, height: float) -> float:
    """Fraction of the page area covered by a [l, t, r, b] box."""
    if width <= 0 or height <= 0:
        return 0.0
    return ((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])) / (width * height)


def annotate_structure(pages: list[dict]) -> list[dict]:
    """Walk pages/elements in reading order and
      * give every element a global `order` index,
      * give every element a `section_path` (titles of the headings it sits under, headings include themselves),
      * return the heading outline as a nested tree: {title, level, page_no, element_id, children}.
    Mutates the elements in place."""
    outline: list[dict] = []
    stack: list[dict] = []          # open headings, increasing level
    order = 0
    for page in pages:
        for el in page["elements"]:
            el["order"] = order
            order += 1
            if el["type"] in HEADING_TYPES:
                level = 0 if el["type"] == "title" else max(1, int(el.get("level") or 1))
                while stack and stack[-1]["level"] >= level:
                    stack.pop()
                node = {"title": el.get("text", ""), "level": level, "page_no": page["page_no"],
                        "element_id": el["id"], "children": []}
                (stack[-1]["children"] if stack else outline).append(node)
                stack.append(node)
            el["section_path"] = [n["title"] for n in stack]
    return outline
