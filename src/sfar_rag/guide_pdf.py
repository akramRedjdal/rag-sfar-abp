"""Retrouver un passage dans le PDF de la RFE : page exacte, extrait de la page avec le passage surligné.

Chaque passage indexé connaît ses pages (`guide_integral.pdf#p72-74`). On cherche dans ces pages des morceaux du texte
du passage (PyMuPDF `search_for`), on garde la page qui en contient le plus, puis on rend la zone de la page autour des
morceaux trouvés, surlignés. Le PDF est réservé au datathon : il reste en local (data/, non publié).
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
PDF = PROJECT / "data" / "rfe-3.1" / "source_integrale" / "guide_integral.pdf"


def utiliser(chemin: Path) -> None:
    """Change le PDF utilisé (par exemple celui téléchargé avec le corpus en ligne) et vide les caches."""
    global PDF
    PDF = Path(chemin)
    for fonction in (_doc, localiser, zones_ciblees, extrait_png):
        fonction.cache_clear()


def disponible() -> bool:
    return PDF.exists()


@lru_cache(maxsize=1)
def _doc():
    import pymupdf
    return pymupdf.open(PDF)


def pages_de(source: str) -> list[int]:
    """'guide_integral.pdf#p72-74' ou 'p72-74' -> [72, 73, 74] (pages du PDF, à partir de 1)."""
    m = re.search(r"p(\d+)(?:-(\d+))?", source or "")
    if not m:
        return []
    debut = int(m.group(1))
    return list(range(debut, int(m.group(2) or debut) + 1))


def _morceaux(texte: str, n: int = 10) -> list[str]:
    """Morceaux du passage assez longs pour être distinctifs, sans la mise en forme ajoutée à l'indexation."""
    t = re.sub(r"\*\*|`|#+ ", "", texte or "")
    t = re.sub(r"\b(Section|Sous-catégorie|Actes chirurgicaux ou interventionnels|Molécules|Dose initiale|"
               r"Réinjections et durée|Force de la recommandation)\s*:", "|", t)
    out = []
    for m in re.split(r"[|\n]| / ", t):
        m = re.sub(r"\s+", " ", m).strip(" §-•*:")
        if len(m) >= 18 and not set(m) <= set("-| "):
            out.append(m[:80])
    uniques = []                      # sans doublon, dans l'ordre du texte
    for m in out:
        if m not in uniques:
            uniques.append(m)
    return uniques[:n]


@lru_cache(maxsize=256)
def localiser(texte: str, source: str) -> tuple[int | None, tuple]:
    """(page du PDF, zones trouvées) pour un passage ; (None, ()) si rien n'est retrouvé."""
    if not disponible():
        return None, ()
    doc, morceaux = _doc(), _morceaux(texte)
    meilleur = (None, ())
    for p in pages_de(source):
        if not 1 <= p <= len(doc):
            continue
        pg = doc[p - 1]
        zones = []                        # rectangles de la page où un morceau du passage apparaît
        for m in morceaux:
            zones.extend(pg.search_for(m))
        zones = tuple(zones)
        if len(zones) > len(meilleur[1]):
            meilleur = (p, zones)
    return meilleur


@lru_cache(maxsize=256)
def zones_ciblees(texte: str, source: str) -> tuple[int | None, tuple]:
    """(page, zones à surligner). Ancre : le morceau le plus long retrouvé sur la page (en général le nom de l'acte).
    Les morceaux communs (« 1g si durée > 4h… ») existent dans plusieurs lignes : on ne garde que les zones proches de
    l'ancre."""
    page, zones = localiser(texte, source)
    if page is None or not zones:
        return page, ()
    pg = _doc()[page - 1]
    for m in sorted(_morceaux(texte), key=len, reverse=True):
        trouves = pg.search_for(m)
        if trouves:
            ancre = trouves[0]
            return page, tuple(r for r in zones if abs(r.y0 - ancre.y0) <= 70) or (ancre,)
    return page, zones


@lru_cache(maxsize=128)
def extrait_png(texte: str, source: str, marge: float = 90, dpi: int = 110) -> tuple[int | None, bytes | None]:
    """(page, image PNG de la zone de la page autour du passage, surligné) ; (page ou None, None) si non retrouvé."""
    import pymupdf
    page, zones = zones_ciblees(texte, source)
    if page is None or not zones:
        return page, None
    pg = _doc()[page - 1]
    annots = [pg.add_highlight_annot(r) for r in zones]
    try:
        haut = max(pg.rect.y0, min(r.y0 for r in zones) - marge)
        bas = min(pg.rect.y1, max(r.y1 for r in zones) + marge)
        clip = pymupdf.Rect(pg.rect.x0, haut, pg.rect.x1, bas)
        png = pg.get_pixmap(clip=clip, dpi=dpi).tobytes("png")
    finally:
        for a in annots:
            pg.delete_annot(a)
    return page, png


def pdf_surligne(texte: str, source: str, dossier: Path, garder: int = 40) -> tuple[int | None, Path | None]:
    """Copie du guide où le passage est surligné (annotation PDF, visible dans tout lecteur), gardée en cache dans
    `dossier` sous un nom tiré du passage. (page, chemin) ; (page ou None, None) si le passage n'est pas retrouvé.
    Seules les `garder` copies les plus récentes sont conservées."""
    import hashlib
    import pymupdf
    page, zones = zones_ciblees(texte, source)
    if page is None or not zones:
        return page, None
    dossier.mkdir(parents=True, exist_ok=True)
    cible = dossier / (hashlib.sha256(f"{source}\n{texte}".encode("utf-8")).hexdigest()[:16] + ".pdf")
    if not cible.exists():
        doc = pymupdf.open(PDF)
        pg = doc[page - 1]
        for r in zones:
            a = pg.add_highlight_annot(r)
            a.set_info(title="Assistant RFE", content="Passage cité par l'assistant")
            a.update()
        doc.save(cible, garbage=1, deflate=True)
        doc.close()
        # ménage : on ne garde que les `garder` copies les plus récentes
        copies = sorted(dossier.glob("*.pdf"), key=lambda f: f.stat().st_mtime, reverse=True)
        for f in copies[garder:]:
            f.unlink(missing_ok=True)
    return page, cible
