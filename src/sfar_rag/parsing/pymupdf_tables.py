"""Prototype: extract ruled tables from native-text PDF pages as HTML with rowspan/colspan.

Rules are drawn as thin filled rectangles. We rebuild the grid from them, then merge
grid cells across boundaries that have no drawn rule (=> rowspan / colspan).
"""
from __future__ import annotations

import html
import sys

import pymupdf as fitz

THIN = 2.0      # max thickness of a rule (pt)
TOL = 2.5       # coordinate snapping tolerance (pt)
COVER = 0.6     # fraction of a boundary that must be ruled to count as a separator


def _snap(values: list[float], tol: float = TOL) -> list[float]:
    out: list[float] = []
    for v in sorted(values):
        if not out or v - out[-1] > tol:
            out.append(v)
    return out


def _is_white(fill) -> bool:
    return fill is not None and all(c > 0.97 for c in fill)


def _segments(page):
    hs, vs, boxes = [], [], []
    for d in page.get_drawings():
        r = d["rect"]
        if r.height <= THIN and r.width > THIN:
            hs.append(((r.y0 + r.y1) / 2, r.x0, r.x1))
        elif r.width <= THIN and r.height > THIN:
            vs.append(((r.x0 + r.x1) / 2, r.y0, r.y1))
        elif d.get("fill") is not None and THIN < r.width < 560 and THIN < r.height < 300:
            # (skip page-size backgrounds, which would "contain" every real box)
            boxes.append((fitz.Rect(r), d["fill"]))
    # Drop inset boxes nested in another box (banners are drawn as outer + inner rect).
    outer = [
        (r, f) for k, (r, f) in enumerate(boxes)
        if not any(j != k and o.contains(r) and o != r for j, (o, _) in enumerate(boxes))
    ]
    for r, fill in outer:
        if _is_white(fill):
            # In-table note box drawn over column rules: hide the rules underneath,
            # and use its top/bottom as row separators.
            cut = []
            for x, y0, y1 in vs:
                if r.x0 + TOL < x < r.x1 - TOL and y0 < r.y1 and y1 > r.y0:
                    if y0 < r.y0:
                        cut.append((x, y0, r.y0))
                    if y1 > r.y1:
                        cut.append((x, r.y1, y1))
                else:
                    cut.append((x, y0, y1))
            vs = cut
            hs.append((r.y0, r.x0, r.x1))
            hs.append((r.y1, r.x0, r.x1))
        elif 300 < r.width < 560 and r.height < 60:
            # Shaded banner (sub-category row): its edges act as rules.
            hs.append((r.y0, r.x0, r.x1))
            hs.append((r.y1, r.x0, r.x1))
    return hs, vs


def _covered(segs, pos, a, b, tol: float = TOL) -> bool:
    """Is the boundary at `pos` between `a` and `b` mostly covered by rule segments?"""
    if b - a <= 0:
        return True
    spans = sorted((max(s0, a), min(s1, b)) for p, s0, s1 in segs if abs(p - pos) <= tol and s1 > a and s0 < b)
    total, cur_end = 0.0, a
    for s0, s1 in spans:
        s0 = max(s0, cur_end)
        if s1 > s0:
            total += s1 - s0
            cur_end = s1
    return total >= COVER * (b - a)


def _table_regions(hs, vs):
    """Group vertical rules into table regions by vertical overlap/adjacency."""
    if not vs:
        return []
    vs_sorted = sorted(vs, key=lambda s: s[1])
    regions = []
    for x, y0, y1 in vs_sorted:
        for reg in regions:
            if y0 <= reg[3] + TOL * 2 and y1 >= reg[1] - TOL * 2:
                reg[0], reg[1], reg[2], reg[3] = min(reg[0], x), min(reg[1], y0), max(reg[2], x), max(reg[3], y1)
                break
        else:
            regions.append([x, y0, x, y1])
    return [fitz.Rect(*r) for r in regions if r[2] - r[0] > 50 and r[3] - r[1] > 15]


def _cell_text(page, rect: fitz.Rect, words) -> str:
    lines: dict[int, list[tuple[float, str]]] = {}
    for w in words:
        cx, cy = (w[0] + w[2]) / 2, (w[1] + w[3]) / 2
        if rect.x0 <= cx <= rect.x1 and rect.y0 <= cy <= rect.y1:
            lines.setdefault(round(w[1] / 3), []).append((w[0], w[4]))
    return "\n".join(" ".join(t for _, t in sorted(ws)) for _, ws in sorted(lines.items()))


COL_TOL = 8.0   # same column rule is sometimes drawn a few pt off between rows


def _build_cells(page, words, hs, vs, xs, ys):
    R, C = len(ys) - 1, len(xs) - 1
    owner = [[None] * C for _ in range(R)]
    cells = []
    for i in range(R):
        for j in range(C):
            if owner[i][j] is not None:
                continue
            # extend right while no vertical rule between j and j+1 (on this row band)
            cs = 1
            while (
                j + cs < C
                and owner[i][j + cs] is None  # never overlap a cell spanning down from above
                and not _covered(vs, xs[j + cs], ys[i], ys[i + 1], tol=COL_TOL)
            ):
                cs += 1
            # extend down while no horizontal rule under the whole span
            rs = 1
            while i + rs < R and not _covered(hs, ys[i + rs], xs[j], xs[j + cs]):
                rs += 1
            for di in range(rs):
                for dj in range(cs):
                    owner[i + di][j + dj] = len(cells)
            rect = fitz.Rect(xs[j], ys[i], xs[j + cs], ys[i + rs])
            cells.append((i, j, rs, cs, _cell_text(page, rect, words)))
    return cells


def _near(x: float, grid: list[float]) -> bool:
    return any(abs(x - g) <= COL_TOL for g in grid)


def _raw_grids(page):
    """Per table region on the page: (xs, ys) straight from the drawn rules."""
    hs, vs = _segments(page)
    grids = []
    for reg in _table_regions(hs, vs):
        xs = _snap([x for x, y0, y1 in vs if reg.y0 - TOL <= y0 and y1 <= reg.y1 + TOL], COL_TOL)
        ys = _snap([y for y, x0, x1 in hs if reg.y0 - TOL <= y <= reg.y1 + TOL and x1 > reg.x0 and x0 < reg.x1])
        if len(xs) >= 3 and len(ys) >= 2:
            grids.append((xs, ys))
    return hs, vs, grids


def _canonical_for(xs: list[float], canon: list[list[float]]) -> list[float] | None:
    """Canonical grid with the same outer edges as `xs`, containing all its rules but one at most."""
    best = None
    for g in canon:
        if abs(g[0] - xs[0]) <= COL_TOL and abs(g[-1] - xs[-1]) <= COL_TOL:
            extra = sum(1 for x in xs if not _near(x, g))
            if extra <= 1 and (best is None or len(g) > len(best)):
                best = g
    return best


def _alternative_splits(words, hs, xs, ys) -> list[tuple[float, float, float]]:
    """Virtual horizontal rules separating a first-line regimen from its "Alternative :".

    In the guide, "Céfazoline + Métronidazole / Alternative : Céfoxitine" sit in ONE ruled
    row, so doses and re-injection schemes of both regimens share cells. For each row band
    whose molecule column (col 1) contains an "Alternative :" line, we cut cols 1..end at the
    widest empty horizontal gap above that line (all those columns considered together), so
    each regimen keeps its own dose / re-injection / grade. The procedure column (col 0) is
    left uncut and becomes a rowspan over both regimens.
    """
    if len(xs) < 4:
        return []
    # Row bands as delimited in the molecule column (other columns may have internal rules).
    bounds = [ys[0]] + [y for y in ys[1:-1] if _covered(hs, y, xs[1], xs[2])] + [ys[-1]]
    rules = []
    for y_top, y_bot in zip(bounds, bounds[1:]):
        band = [w for w in words if y_top <= (w[1] + w[3]) / 2 <= y_bot and (w[0] + w[2]) / 2 >= xs[1]]
        mol = sorted((w for w in band if (w[0] + w[2]) / 2 <= xs[2]), key=lambda w: (round(w[1]), w[0]))
        alt_y = next((w[1] for w in mol if w[4].lower().startswith("alternative")), None)
        if alt_y is None or not mol or alt_y - mol[0][1] < 5:
            continue
        # Merge text-line intervals of cols 1..end lying between first molecule line and the alternative.
        spans = sorted((w[1], w[3]) for w in band if mol[0][1] - 1 <= w[1] and w[3] <= alt_y + 1)
        merged: list[list[float]] = []
        for a, b in spans:
            if merged and a <= merged[-1][1] + 1:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        gaps = [(merged[k + 1][0] - merged[k][1], merged[k][1], merged[k + 1][0]) for k in range(len(merged) - 1)]
        # the alternative's own block may start above the "Alternative :" label (centred text),
        # so take the widest gap, not the last one
        if not gaps:
            y_split = alt_y - 1
        else:
            _, g0, g1 = max(gaps)
            y_split = (g0 + g1) / 2
        # A single grade written once for both regimens: leave the last column uncut so the
        # grade cell spans (and applies to) both.
        last = [w for w in band if (w[0] + w[2]) / 2 >= xs[-2]]
        both = any(w[3] <= y_split for w in last) and any(w[1] >= y_split for w in last)
        rules.append((y_split, xs[1], xs[-1] if both else xs[-2]))
    return rules


def extract_tables_boxed(page, canon: list[list[float]] | None = None) -> list[tuple[fitz.Rect, str]]:
    """Extract ruled tables of `page` as HTML.

    `canon` = the document's recurring column grids. A table whose outer edges match one
    gets its missing interior columns added back (continuation tables whose rows are all
    merged, e.g. only "PAS D'ANTIBIOPROPHYLAXIE"). Adding a boundary is harmless: with no
    rule under it, cells simply get a colspan.
    """
    hs, vs, grids = _raw_grids(page)
    words = page.get_text("words")
    tables = []
    for xs, ys in grids:
        g = _canonical_for(xs, canon or [])
        if g:
            # Only fill truly missing columns; a rule merely shifted 9-20 pt is the same column.
            xs = sorted(xs + [c for c in g if all(abs(c - x) > 20 for x in xs)])
        alt_rules = _alternative_splits(words, hs, xs, ys)
        hs_t = hs + alt_rules
        ys = sorted(ys + [r[0] for r in alt_rules])
        cells = _build_cells(page, words, hs_t, vs, xs, ys)
        # Drop boundaries used only by the header row AND foreign to the canonical grid,
        # e.g. a "Nomenclature" sub-header over the procedure column.
        used = {cj for (ci, cj, _, _, _) in cells if ci > 0}
        keep = [0] + [k for k in range(1, len(xs) - 1) if k in used or (g and _near(xs[k], g))] + [len(xs) - 1]
        # ...but never below the guide's 5-column layout (a table whose rows are all
        # "PAS D'ANTIBIOPROPHYLAXIE" uses its middle columns only in the header).
        if len(xs) > len(keep) >= min(6, len(xs)):
            xs = [xs[k] for k in keep]
            cells = _build_cells(page, words, hs_t, vs, xs, ys)
        # Grid rows where no cell starts would be dropped as empty <tr>: recompute each
        # rowspan as the number of *emitted* rows it covers, or it swallows the next row.
        starts = {ci for (ci, _, _, _, _) in cells}
        rows_html = []
        for i in range(len(ys) - 1):
            tds = []
            for (ci, cj, rs, cs, txt) in cells:
                if ci != i:
                    continue
                rs = sum(1 for k in range(ci, ci + rs) if k in starts)
                attrs = (f' rowspan="{rs}"' if rs > 1 else "") + (f' colspan="{cs}"' if cs > 1 else "")
                tds.append(f"<td{attrs}>{html.escape(txt).replace(chr(10), '<br>')}</td>")
            if tds:
                rows_html.append("<tr>" + "".join(tds) + "</tr>")
        box = fitz.Rect(xs[0], ys[0], xs[-1], ys[-1])
        tables.append((box, "<table>\n" + "\n".join(rows_html) + "\n</table>"))
    return tables


def extract_tables(page, canon: list[list[float]] | None = None) -> list[str]:
    """Extract ruled tables of `page` as HTML (see `extract_tables_boxed`)."""
    return [html_ for _, html_ in extract_tables_boxed(page, canon)]


def canonical_grids(doc, min_count: int = 3) -> list[list[float]]:
    """Column grids drawn identically (within COL_TOL) on at least `min_count` tables."""
    counts: list[tuple[list[float], int]] = []
    for i in range(len(doc)):
        for xs, _ in _raw_grids(doc[i])[2]:
            for k, (g, n) in enumerate(counts):
                if len(g) == len(xs) and all(abs(a - b) <= COL_TOL for a, b in zip(g, xs)):
                    counts[k] = (g, n + 1)
                    break
            else:
                counts.append((xs, 1))
    return [g for g, n in counts if n >= min_count]


def extract_document(doc) -> dict[int, list[str]]:
    """{1-based page number: [table HTML, ...]}."""
    canon = canonical_grids(doc)
    return {i + 1: extract_tables(doc[i], canon) for i in range(len(doc))}


def extract_document_boxed(doc) -> dict[int, list[tuple[fitz.Rect, str]]]:
    """{1-based page number: [(table bbox, table HTML), ...]}."""
    canon = canonical_grids(doc)
    return {i + 1: extract_tables_boxed(doc[i], canon) for i in range(len(doc))}


if __name__ == "__main__":
    pdf, *pages = sys.argv[1:]
    res = extract_document(fitz.open(pdf))
    for p in pages:
        for k, t in enumerate(res[int(p)]):
            print(f"<!-- page {p} table {k} -->\n{t}\n")
