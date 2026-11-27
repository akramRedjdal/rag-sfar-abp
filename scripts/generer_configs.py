"""Generate configs/ : one YAML per combination (edit a line to change model / prompt / retrieval).

    python scripts/generer_configs.py --fournisseur mistral --modele mistral-small-latest
    python scripts/generer_configs.py --fournisseur ldh --modele <modèle LDH> --dossier configs/ldh
"""
import argparse
from pathlib import Path

import yaml

CORPUS = ["pymupdf_structure", "pymupdf_mots", "pdftotext_mots", "docling_structure", "docling_mots", "arbre_actes"]
METHODES = ["bm25", "dense", "hybrid", "rerank"]
PROMPTS = ["P01", "P02", "P03", "PEVAL", "PTIM"]

ap = argparse.ArgumentParser()
ap.add_argument("--fournisseur", default="mistral")
ap.add_argument("--modele", default="mistral-small-latest")
ap.add_argument("--dossier", default="configs")
a = ap.parse_args()
root = Path(a.dossier)
gen = {"fournisseur": a.fournisseur, "modele": a.modele, "temperature": 0, "paralleles": 4}


def write(sub, cfg):
    p = root / sub / f"{cfg['nom']}.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")


# 1. retrieval only (free): every corpus x method (+ allergy boxes for the structure corpus)
for c in CORPUS:
    for m in METHODES:
        for enc in ([False, True] if c == "pymupdf_structure" else [False]):
            write("recherche", {"nom": f"{c}__{m}{'__encadres' if enc else ''}", "corpus": c,
                                "recherche": {"methode": m, "k": 6, "encadres": enc}})
write("recherche", {"nom": "pymupdf_structure__timothim_c8", "corpus": "pymupdf_structure",
                    "recherche": {"methode": "timothim_c8", "k": 8}})

# 2. end-to-end systems: retrieval x prompt (the grid is filtered by stage-A results, see README)
for c, m, enc in [("pymupdf_structure", "bm25", True), ("pymupdf_structure", "hybrid", True),
                  ("pymupdf_structure", "rerank", True), ("pymupdf_structure", "timothim_c8", False),
                  ("pymupdf_mots", "bm25", False), ("pymupdf_mots", "hybrid", False),
                  ("pdftotext_mots", "bm25", False), ("pdftotext_mots", "hybrid", False),
                  ("docling_structure", "bm25", False), ("docling_mots", "bm25", False),
                  ("arbre_actes", "bm25", False)]:
    for p in PROMPTS:
        write("systemes", {"nom": f"{c}__{m}{'__encadres' if enc else ''}__{p}", "corpus": c,
                           "recherche": {"methode": m, "k": 8 if m == "timothim_c8" else 6, "encadres": enc},
                           "generation": {**gen, "prompt": p}})
write("systemes", {"nom": "samuel_sfar_arbre", "systeme": "sfar-arbre", "generation": gen})
print(sum(1 for _ in root.rglob("*.yaml")), "configurations ->", root)
