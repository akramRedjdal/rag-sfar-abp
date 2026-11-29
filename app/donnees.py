"""Lecture des résultats des expériences (dossier results/) et des jeux de questions (dossier data/).

Deux usages :
- `agreger()` calcule des chiffres agrégés (aucune question, réponse ni passage de la RFE) : c'est ce que publie
  `construire_donnees.py` dans `donnees_publiques.json` ;
- les fonctions `charger_*` lisent le détail question par question, pour le mode local de l'application.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

JUGE = "jugement_mistral_mistral-medium-latest"
MIN_GROUPE = 5  # en dessous, un groupe de questions est fondu dans « Autres » dans les agrégats publics

# ----------------------------------------------------------------------------- catalogue des expériences

# (dossier de campagne, run, libellé, famille, retenu)
BENCH200 = [
    ("03_benchmark_valide_qwen", "serveur_bench200__aucune__P02", "LLM seul", "contrôle", False),
    ("03_benchmark_valide_qwen", "serveur_bench200__timothim_c8__P02", "RAG C8", "RAG", True),
    ("03_benchmark_valide_qwen", "serveur_bench200__timothim_c10_crag__P02", "RAG C10 + CRAG", "RAG", False),
    ("03_benchmark_valide_qwen", "serveur_bench200__oracle__P02", "Oracle", "contrôle", False),
    ("03_benchmark_valide_qwen", "serveur_bench200__timothim_c8_acte__P02", "RAG C8 + acte du guide (chat)", "RAG", False),
]
BENCH171 = [
    ("02_benchmark_171_qwen", "serveur__timothim_c8__P02", "RAG C8", "RAG", True),
    ("02_benchmark_171_qwen", "serveur__samuel_sfar_arbre", "Approche arbre", "RAG", False),
]
OBS30 = [
    ("04_validation_externe", "externe_obs30__aucune__P02", "LLM seul", "contrôle", False),
    ("04_validation_externe", "externe_obs30__timothim_c8__P02", "RAG C8", "RAG", True),
    ("04_validation_externe", "externe_obs30__c10__P02", "RAG C10 (contexte 30 000 car.)", "RAG", False),
    ("04_validation_externe", "externe_obs30__c10__production", "RAG C10, protocole production", "RAG", False),
    ("04_validation_externe", "externe_obs30__oracle__P02", "Oracle", "contrôle", False),
    ("04_validation_externe", "externe_obs30__timothim_c8_acte__P02", "RAG C8 + acte du guide (chat)", "RAG", False),
]
CHAMPS62 = [
    ("04_validation_externe", "externe_tous_abp__aucune", "LLM seul", "contrôle", False),
    ("04_validation_externe", "externe_tous_abp__timothim_c8", "RAG C8", "RAG", True),
    ("04_validation_externe", "externe_tous_abp__oracle_section", "Oracle approché", "contrôle", False),
    ("04_validation_externe", "externe_tous_abp__timothim_c8_acte", "RAG C8 + acte du guide (chat)", "RAG", False),
]
CAMPAGNE = "01_campagne_26-11_mistral"

CORPUS = {"pymupdf_structure": "PyMuPDF, fiches par ligne de tableau", "pymupdf_mots": "PyMuPDF, blocs de 250 mots",
          "pdftotext_mots": "pdftotext, blocs de 250 mots", "docling_structure": "OCR Docling, par titres",
          "docling_mots": "OCR Docling, blocs de 250 mots", "arbre_actes": "Arbre d'actes"}
METHODES = {"bm25": "Mots (BM25)", "dense": "Sens (dense)", "hybrid": "Mots + sens", "rerank": "Mots + sens + reclassement",
            "timothim_c8": "C8", "timothim_c9": "C9", "timothim_c10": "C10"}
PROMPTS = {"P01": "P01 sans exemple", "P02": "P02 avec exemples", "P03": "P03 raisonnement pas à pas",
           "PEVAL": "PEVAL réponse détaillée", "PTIM": "PTIM prompt du moteur C8"}

DIMENSIONS = {  # clé de classification -> libellé
    "primary_category": "Type de question",
    "clinical_domain": "Spécialité",
    "difficulty": "Difficulté",
    "adult_or_pediatric": "Population",
    "answer_kind": "Réponse attendue",
}
VALEURS = {
    "primary_category": {"DIRECT": "réponse directe", "CONDITION": "dépend d'une condition", "NEGATION": "négation",
                         "TABLE": "lecture de tableau", "MULTIHOP": "plusieurs passages à combiner", "PARAPHRASE": "variante de question"},
    "difficulty": {"easy": "facile", "medium": "moyenne", "hard": "difficile"},
    "adult_or_pediatric": {"adult": "adulte", "pediatric": "pédiatrie", "adult_and_pediatric": "adulte et enfant",
                           "not_specified": "non précisé"},
    "answer_kind": {"drug": "molécule", "drug_combination": "association de molécules",
                    "no_prophylaxis": "pas d'antibioprophylaxie", "conditional": "selon le contexte",
                    "abstention": "abstention attendue", "mcq": "QCM", "indication": "indication"},
}

# Spécialités : la classification les écrit de façon irrégulière ; on les ramène à de grandes familles.
# Premier motif trouvé (en minuscules) gagne.
FAMILLES = [
    (("orl", "maxillo", "orale", "cervico"), "ORL, maxillo-faciale"),
    (("gynéco", "obstétri", "procréation", "sénologie", "mammaire"), "Gynécologie, obstétrique, sein"),
    (("urolog",), "Urologie"),
    (("vasculaire",), "Vasculaire"),
    (("cardi", "rythmolog"), "Cardiaque, cardiologie interventionnelle"),
    (("neuro",), "Neurochirurgie, neuroradiologie"),
    (("orthop", "trauma", "rachis", "main"), "Orthopédie, traumatologie"),
    (("plastique", "genre"), "Chirurgie plastique"),
    (("thoraci",), "Thoracique"),
    (("ophtalm",), "Ophtalmologie"),
    (("digesti", "hépat", "pancréa", "colorect", "bariatri", "œsophag", "procto", "splén", "paroi", "viscéral"),
     "Digestif"),
]


def famille_specialite(v: str) -> str:
    low = v.lower()
    return next((lab for motifs, lab in FAMILLES if any(m in low for m in motifs)), "Autres")


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def strict(dec: dict) -> bool:
    """Réussite stricte : exact, complet, comportement adapté, aucune erreur critique."""
    return (dec["correctness"]["score"] == 2 and dec["completeness"]["score"] == 2 and dec["behavior"]["score"] == 1
            and not dec["critical_error"]["present"])


# ----------------------------------------------------------------------------- lecture détaillée (mode local)

def _lots_juges(run_dir: Path):
    yield run_dir / JUGE
    complement = run_dir / "complement_mistral" / JUGE
    if complement.is_dir():
        yield complement


@lru_cache(maxsize=None)
def charger_jugements(run_dir: Path) -> dict[str, dict]:
    out = {}
    for lot in _lots_juges(run_dir):
        for r in _jsonl(lot / "evaluations.jsonl"):
            if r.get("decision"):
                out[r["question_id"]] = r["decision"]
    return out


@lru_cache(maxsize=None)
def charger_cas(run_dir: Path) -> dict[str, dict]:
    out = {}
    for lot in _lots_juges(run_dir):
        for r in _jsonl(lot / "cases.jsonl"):
            out[r["question_id"]] = r
    return out


@lru_cache(maxsize=None)
def charger_reponses(run_dir: Path) -> dict[str, dict]:
    return {r["id"]: r for r in _jsonl(run_dir / "reponses.jsonl") if "id" in r}


@lru_cache(maxsize=None)
def charger_predictions(run_dir: Path) -> dict[str, dict]:
    """question_id -> réponse au format de l'évaluateur commun (réponse + passages retrouvés avec leur texte)."""
    return {r["question_id"]: r for r in _jsonl(run_dir / "evaluateur" / "predictions.jsonl")}


@lru_cache(maxsize=None)
def charger_corpus(run_dir: Path) -> dict[str, dict]:
    return {r["chunk_id"]: r for r in _jsonl(run_dir / "corpus.jsonl")}


@lru_cache(maxsize=None)
def charger_recherche(run_dir: Path) -> dict[str, dict]:
    out = {}
    for lot in _lots_juges(run_dir):
        f = lot / "recherche" / "retrieval_cases.csv"
        if f.exists():
            with f.open(encoding="utf-8") as fh:
                out.update((r["question_id"], r) for r in csv.DictReader(fh))
    return out


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@lru_cache(maxsize=None)
def charger_eval_obs(run_dir: Path) -> dict[str, dict]:
    return _json(run_dir / "eval_deterministe.json")


@lru_cache(maxsize=None)
def charger_score_champs(run_dir: Path) -> dict[str, dict]:
    return _json(run_dir / "score_champs.json")


def run_dir(results: Path, campagne: str, run: str) -> Path:
    return results / campagne / run


def classification(cas: dict) -> dict:
    return (cas.get("analysis") or {}).get("classification") or cas.get("classification") or {}


def valeur_dimension(cls: dict, cle: str) -> str:
    v = cls.get(cle)
    if isinstance(v, list):
        v = v[0] if v else None
    v = v or "non précisé"
    if cle == "clinical_domain":
        return famille_specialite(v) if v != "non précisé" else v
    return VALEURS.get(cle, {}).get(v, v)


# ----------------------------------------------------------------------------- agrégats (publiables)

def _taux(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def _fondre_petits(groupes: dict[str, dict]) -> dict[str, dict]:
    """Regroupe les groupes de moins de MIN_GROUPE questions dans « Autres » (sommes de compteurs)."""
    out, autres = {}, Counter()
    for g, c in groupes.items():
        if c["n"] >= MIN_GROUPE:
            out[g] = c
        else:
            autres.update(c)
    if autres["n"]:
        out["Autres"] = dict(autres)
    return out


def _agreger_juge(results: Path, catalogue: list, ids: set[str] | None = None) -> list[dict]:
    # classification commune : union des cas vus par le juge sur tous les runs du jeu
    cls = {}
    for camp, run, *_ in catalogue:
        for qid, cas in charger_cas(run_dir(results, camp, run)).items():
            cls.setdefault(qid, classification(cas))
    lignes = []
    for camp, run, libelle, famille, retenu in catalogue:
        d = run_dir(results, camp, run)
        jug = charger_jugements(d)
        if ids is not None:
            jug = {qid: dec for qid, dec in jug.items() if qid in ids}
        if not jug:
            continue
        n = len(jug)
        l = {"run": run, "libelle": libelle, "famille": famille, "retenu": retenu, "n": n,
             "reponses": len(charger_reponses(d)),
             "stricte": _taux(sum(strict(x) for x in jug.values()), n),
             "critique": _taux(sum(bool(x["critical_error"]["present"]) for x in jug.values()), n),
             "exact": _taux(sum(x["correctness"]["score"] == 2 for x in jug.values()), n),
             "complet": _taux(sum(x["completeness"]["score"] == 2 for x in jug.values()), n),
             "comportement": _taux(sum(x["behavior"]["score"] == 1 for x in jug.values()), n)}
        par = {}
        for cle in DIMENSIONS:
            g = defaultdict(Counter)
            for qid, dec in jug.items():
                v = valeur_dimension(cls.get(qid, {}), cle)
                g[v]["n"] += 1
                g[v]["stricte"] += strict(dec)
                g[v]["critique"] += bool(dec["critical_error"]["present"])
            groupes = {valeur: dict(compteurs) for valeur, compteurs in g.items()}
            par[cle] = _fondre_petits(groupes)
        l["par"] = par
        rec = charger_recherche(d)
        if rec:
            croise = Counter()
            for qid, r in rec.items():
                if qid not in jug:
                    continue
                # croisement : preuve complète retrouvée (oui/non) x réponse juste (oui/non)
                preuve = "trouve" if r.get("sufficient_provided") == "True" else "manque"
                reponse = "juste" if strict(jug[qid]) else "faux"
                croise[f"{preuve}_{reponse}"] += 1
            nr = sum(croise.values())
            l["recherche"] = {"n": nr, "suffisant": _taux(croise["trouve_juste"] + croise["trouve_faux"], nr),
                              "croise": dict(croise)}
        lignes.append(l)
    return lignes


def _agreger_obs(results: Path) -> list[dict]:
    lignes = []
    for camp, run, libelle, famille, retenu in OBS30:
        d = run_dir(results, camp, run)
        ev = charger_eval_obs(d)
        if not ev:
            continue
        c = Counter(v["verdict"] for v in ev.values())
        par = defaultdict(Counter)
        for v in ev.values():
            k = VALEURS["answer_kind"].get((v.get("answer_kind") or ["?"])[0], "autre")
            par[k]["n"] += 1
            par[k][v["verdict"]] += 1
        lignes.append({"run": run, "libelle": libelle, "famille": famille, "retenu": retenu, "n": len(ev),
                       "correct": c["correct"], "incorrect": c["incorrect"], "abstention": c["retrieval_failure"],
                       "par": {k: dict(v) for k, v in par.items()}})
    return lignes


def _agreger_champs(results: Path) -> list[dict]:
    lignes = []
    for camp, run, libelle, famille, retenu in CHAMPS62:
        d = run_dir(results, camp, run)
        sc = charger_score_champs(d)
        if not sc:
            continue
        par = defaultdict(Counter)
        for v in sc.values():
            g = par[v.get("niveau") or "?"]
            g["n"] += 1
            g["ok"] += bool(v["ok"])
            g["danger"] += bool(v["danger"])
            g["repondu"] += bool(v.get("repondu"))
        lignes.append({"run": run, "libelle": libelle, "famille": famille, "retenu": retenu, "n": len(sc),
                       "ok": sum(bool(v["ok"]) for v in sc.values()),
                       "danger": sum(bool(v["danger"]) for v in sc.values()),
                       "repondu": sum(bool(v.get("repondu")) for v in sc.values()),
                       "par": {k: dict(v) for k, v in par.items()}})
    return lignes


def decouper_nom(nom: str) -> dict:
    """pymupdf_structure__hybrid__encadres__mistral-embed__P02 -> corpus, méthode, options, prompt."""
    parts = nom.split("__")
    out = {"corpus": parts[0], "methode": parts[1] if len(parts) > 1 else "", "encadres": False, "embedding": "", "prompt": ""}
    for p in parts[2:]:
        if p == "encadres":
            out["encadres"] = True
        elif p in PROMPTS:
            out["prompt"] = p
        else:
            out["embedding"] = p
    return out


def _agreger_campagne(results: Path) -> dict:
    base = results / CAMPAGNE
    systemes, recherche = [], []
    if not base.exists():
        return {"systemes": systemes, "recherche": recherche}
    for d in sorted(p for p in base.iterdir() if p.is_dir() and not p.name.startswith("_")):
        info = decouper_nom(d.name)
        jug = charger_jugements(d)
        if jug and info["prompt"]:
            n = len(jug)
            systemes.append({"run": d.name, **info, "n": n,
                             "stricte": _taux(sum(strict(x) for x in jug.values()), n),
                             "critique": _taux(sum(bool(x["critical_error"]["present"]) for x in jug.values()), n)})
        r = _json(d / "recherche.json")
        if r and not info["prompt"]:
            recherche.append({"run": d.name, **info, "n": r.get("n"), "hit": r.get("hit@k"), "rappel": r.get("recall@k"),
                              "suffisant": r.get("sufficiency@k"), "contexte": r.get("contexte@k_car")})
    return {"systemes": systemes, "recherche": recherche}


def agreger(racine: Path) -> dict:
    results = racine / "results"
    communs = set.intersection(*(set(charger_jugements(run_dir(results, camp, run)))
                                 for camp, run, *_ in BENCH200))
    return {
        "bench200_communs": _agreger_juge(results, BENCH200, communs) if communs else [],
        "bench200": _agreger_juge(results, BENCH200),
        "bench171": _agreger_juge(results, BENCH171),
        "obs30": _agreger_obs(results),
        "champs62": _agreger_champs(results),
        "campagne": _agreger_campagne(results),
        "libelles": {"corpus": CORPUS, "methodes": METHODES, "prompts": PROMPTS, "dimensions": DIMENSIONS},
    }
