"""CRAG clinical facets from an editable file (configs/crag_facettes.yaml) instead of hard-coded rules.

timothim's code (rag_sfar.retrieval.crag) reads the module-level list FACET_RULES at every query; we
replace its CONTENT in place, so his code stays unchanged and the file becomes the single source of truth.
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

DEFAULT = Path(__file__).resolve().parents[3] / "configs" / "crag_facettes.yaml"


def _alt(patterns: list[str]) -> re.Pattern:
    pats = [p for p in patterns if p and p.strip()]
    return re.compile(pats[0] if len(pats) == 1 else "|".join(f"(?:{p})" for p in pats), re.I)


def load_facets(path: Path = DEFAULT) -> list[tuple[str, re.Pattern, str, re.Pattern]]:
    """Parse and validate the YAML file -> FACET_RULES tuples (name, trigger, sub-query, evidence)."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    rules, names = [], set()
    for i, f in enumerate(data.get("facettes") or [], 1):
        where = f"facette n°{i} ({f.get('nom', '?')})"
        for k in ("nom", "declencheurs", "sous_requete", "preuves"):
            if not f.get(k):
                raise ValueError(f"{where} : champ « {k} » manquant")
        if f["nom"] in names:
            raise ValueError(f"{where} : nom en double")
        names.add(f["nom"])
        if f.get("active", True) is False:
            continue
        try:
            rules.append((f["nom"], _alt(f["declencheurs"]), " ".join(str(f["sous_requete"]).split()), _alt(f["preuves"])))
        except re.error as e:
            raise ValueError(f"{where} : expression régulière invalide ({e})") from e
    return rules


def apply_facets(path: Path = DEFAULT) -> list[str]:
    """Install the file's facets into timothim's CRAG. Returns the active facet names."""
    from rag_sfar.retrieval import crag
    rules = load_facets(path)
    crag.FACET_RULES[:] = rules
    return [r[0] for r in rules]
