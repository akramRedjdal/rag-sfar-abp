"""Native-text PDF page -> Markdown (prose + headings) with HTML tables inserted in place.

Companion of `pdf_tables`: no OCR, PyMuPDF only. The output follows the conventions the
existing `chunker` expects from Chandra Markdown:
- `#` / `##` / `###` headings (CHAMP / PARTIE are re-levelled by the chunker anyway),
- `#### Références` before bibliographies (isolated by the chunker),
- tables as raw HTML `<table>` blocks (parsed by `table_parser`),
- one `<!-- page N -->` marker per page, so pages can be re-assembled into manifest blocks.

Typography of the SFAR Antibioprophylaxie guide (measured on V3.1):
  >= 21 pt bold   PARTIE / CHAMP titles            -> "# "
  16-21 pt bold   section titles / title continuations -> "## " (merged with previous line)
  11 pt bold      "Question : ..."                   -> "### Question : ..."
  10.1 pt bold    "Références"                       -> "#### Références"
  11 pt bold      "R1.3.1 – ..." recommendations, "GRADE ..." grades, "Argumentaire :" -> paragraphs
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import pymupdf as fitz

from sfar_rag.parsing.pymupdf_tables import extract_document_boxed

H1_SIZE = 21.0
H2_SIZE = 16.0
PARA_GAP = 6.0   # extra vertical space (pt) beyond normal line spacing that starts a new paragraph

# Lines that always start a new paragraph.
PARA_START_RE = re.compile(
    r"^(?:R\.?\d+(?:\.\d+)+\s*[–\-:]|GRADE\s*[12]|Avis\s+d['’]experts|Argumentaire\s*:|"
    r"RAPPEL\s+DE\s+LA|EXPERTS?\s*:|Experts?\s*:|En\s+cas\s+d['’]allergie|Si\s+allergie|"
    r"\[\d+\]|[-•▪■§]\s|\*+\s|#\s|Note\s*:|NB\s*:)",
    re.I,
)
QUESTION_RE = re.compile(r"^Question\s*:", re.I)
REFS_RE = re.compile(r"^R[ée]f[ée]rences?\s*:?\s*$", re.I)


@dataclass
class _Line:
    y0: float
    y1: float
    x0: float
    text: str
    size: float
    bold: bool


def _lines(page, skip: list[fitz.Rect]) -> list[_Line]:
    out = []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            spans = [s for s in l["spans"] if s["text"].strip()]
            if not spans:
                continue
            x0, y0, x1, y1 = l["bbox"]
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            if any(r.x0 - 2 <= cx <= r.x1 + 2 and r.y0 - 2 <= cy <= r.y1 + 2 for r in skip):
                continue
            text = re.sub(r"\s+", " ", "".join(s["text"] for s in l["spans"])).strip()
            main = max(spans, key=lambda s: len(s["text"]))
            out.append(_Line(y0, y1, x0, text, round(main["size"], 1), bool(main["flags"] & 16)))
    # Reading order: top-to-bottom, then left-to-right for items on the same baseline
    # (e.g. "R1.3.1 –" and its text, or a right-aligned GRADE).
    out.sort(key=lambda l: (round(l.y0 / 3), l.x0))
    merged: list[_Line] = []
    for l in out:
        if merged and abs(l.y0 - merged[-1].y0) < 3 and l.size == merged[-1].size:
            m = merged[-1]
            merged[-1] = _Line(m.y0, max(m.y1, l.y1), m.x0, f"{m.text} {l.text}", m.size, m.bold or l.bold)
        else:
            merged.append(l)
    return merged


def _join(a: str, b: str) -> str:
    """Join two wrapped lines, re-gluing words hyphenated at the line end."""
    if re.search(r"[A-Za-zÀ-ÿ]-$", a) and b[:1].islower():
        return a[:-1] + b
    return f"{a} {b}"


def page_to_markdown(page, tables: list[tuple[fitz.Rect, str]], page_no: int) -> str:
    """Markdown for one page: headings, paragraphs and the page's tables at their position."""
    lines = _lines(page, [r for r, _ in tables])
    items: list[tuple[float, str]] = []   # (y, markdown block)

    heading: _Line | None = None
    para: list[_Line] = []

    def flush_para():
        nonlocal para
        if para:
            txt = para[0].text
            for l in para[1:]:
                txt = _join(txt, l.text)
            # The guide uses "#" as a footnote call ("# Si allergie aux pénicillines…"):
            # at line start Markdown would read it as a heading. Move the mark to the end.
            m = re.match(r"^(#+)\s*(.*)$", txt, re.S)
            if m:
                txt = f"{m.group(2)} ({m.group(1)})"
            items.append((para[0].y0, txt))
            para = []

    def flush_heading():
        nonlocal heading
        if heading:
            prefix = "#" if heading.size >= H1_SIZE else "##"
            items.append((heading.y0, f"{prefix} {heading.text}"))
            heading = None

    for l in lines:
        is_title = l.bold and l.size >= H2_SIZE
        if is_title:
            flush_para()
            # Wrapped title: next title-styled line right below continues the same heading.
            if heading and l.y0 - heading.y1 < l.size * 1.2:
                heading = _Line(heading.y0, l.y1, heading.x0, f"{heading.text} {l.text}", heading.size, True)
            else:
                flush_heading()
                heading = l
            continue
        flush_heading()

        if l.bold and REFS_RE.match(l.text):
            flush_para()
            items.append((l.y0, "#### Références"))
            continue
        if l.bold and QUESTION_RE.match(l.text):
            flush_para()
            para = [l]   # its bold wrapped continuation lines are appended below
            continue

        if para:
            prev = para[-1]
            gap = l.y0 - prev.y1
            question_cont = QUESTION_RE.match(para[0].text) and l.bold and gap < PARA_GAP
            new_para = (
                gap > PARA_GAP
                or PARA_START_RE.match(l.text)
                or (l.bold != prev.bold and not question_cont and abs(l.x0 - prev.x0) > 1)
            )
            if new_para and not question_cont:
                flush_para()
        para.append(l)
    flush_para()
    flush_heading()

    # Questions become level-3 headings so each argument block gets its own section path.
    items = [(y, f"### {t}" if QUESTION_RE.match(t) else t) for y, t in items]
    items += [(r.y0, html_) for r, html_ in tables]
    items.sort(key=lambda it: it[0])
    return f"<!-- page {page_no} -->\n\n" + "\n\n".join(t for _, t in items) + "\n"


def document_to_markdown(doc) -> dict[int, str]:
    """{1-based page number: page Markdown} for the whole document."""
    tables = extract_document_boxed(doc)
    return {i + 1: page_to_markdown(doc[i], tables[i + 1], i + 1) for i in range(len(doc))}
