"""Catalogue des actes de la RFE et mesure du rattachement d'une question à un acte (sans LLM).

Étape 1 d'un rattachement question -> acte du guide : chaque ligne des tableaux de la RFE (un acte chirurgical ou
interventionnel, avec sa spécialité et sa rubrique) devient une entrée du catalogue. Pour une question, on cherche
les actes les plus proches (mots, sens, fusion des deux) et on mesure si la ligne de tableau attendue figure parmi
les premiers candidats.

Mise au point sur le benchmark de développement seulement (questions_validated.jsonl, lignes attendues dans
evidence_current[].table_coordinates.row). Les 30 cas simulés et les 62 questions chiffrées ne sont pas lus.

    python3 scripts/catalogue_actes.py construire      # -> data/rfe-3.1/catalogue_actes.jsonl (non publié)
    python3 scripts/catalogue_actes.py mesurer         # rappel@1/5/10/20 de la ligne attendue
    python3 scripts/catalogue_actes.py plafond         # suffisance de C8, C8 + 1er candidat, C8 + bonne ligne
"""
from __future__ import annotations

import argparse
import ast
import html
import json
import re
import sys
import unicodedata
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
DATA = RACINE / "data" / "rfe-3.1"
CATALOGUE = DATA / "catalogue_actes.jsonl"
BENCH = RACINE / "data" / "benchmark" / "questions_validated.jsonl"
DENSE = __import__("os").environ.get("SFAR_DENSE", "intfloat/multilingual-e5-small")

sys.path.insert(0, str(RACINE / "src"))
from sfar_rag.retrieval.actes import plat, texte_entree  # noqa: E402
from sfar_rag.retrieval import actes as A  # noqa: E402


def construire() -> list[dict]:
    entrees = A.construire(DATA, CATALOGUE)
    print(f"{len(entrees)} actes -> {CATALOGUE} ({len({e['specialite'] for e in entrees})} spécialités)")
    return entrees


VIDES = set("de du des la le les l d et ou a au aux en un une sur par pour avec sans dont note notes appel".split())


def correspond(attendue: str, e: dict) -> bool:
    """La ligne attendue (souvent abrégée ou annotée « et note * ») correspond à l'entrée si au moins 75 % de ses
    mots pleins se retrouvent dans l'acte ou sa rubrique."""
    a = [m for m in plat(attendue).split() if m not in VIDES and len(m) > 1]
    b = set(plat(e["acte"] + " " + e.get("rubrique", "")).split())
    return bool(a) and sum(m in b for m in a) / len(a) >= 0.75


def position_bonne_ligne(classement: list[int], cat: list[dict], attendues: list[str]) -> int | None:
    """Position (0 = premier) du premier acte du classement qui correspond à une des lignes attendues, sinon None."""
    for pos, i in enumerate(classement):
        if any(correspond(a, cat[i]) for a in attendues):
            return pos
    return None


def mesurer() -> None:
    sys.path.insert(0, str(RACINE / "src"))
    import numpy as np
    from rag_sfar.retrieval.bm25 import BM25Index
    from rag_sfar.retrieval.medical_lexicon import expand_medical_query
    from sentence_transformers import SentenceTransformer

    cat = [json.loads(l) for l in CATALOGUE.read_text(encoding="utf-8").splitlines() if l.strip()]
    textes = [texte_entree(e) for e in cat]
    questions = []
    for r in map(json.loads, BENCH.read_text(encoding="utf-8").splitlines()):
        rows = [(e.get("table_coordinates") or {}).get("row") for e in r.get("evidence_current") or []]
        rows = [x for x in rows if x]
        if rows:
            p = r.get("proposed") or {}
            questions.append((r["question_id"], p.get("question", ""), rows))
    # questions dont la ligne attendue existe dans le catalogue (on ne peut pas faire mieux que cette borne)
    couvertes = [q for q in questions if position_bonne_ligne(list(range(len(cat))), cat, q[2]) is not None]
    print(f"{len(questions)} questions avec ligne attendue ; ligne présente dans le catalogue : "
          f"{len(couvertes)}/{len(questions)} (borne haute)")

    bm = BM25Index().build(textes)
    modele = SentenceTransformer(DENSE, device="cpu")
    pq, pp = ("query: ", "passage: ") if "e5" in DENSE else ("", "")   # préfixes propres aux modèles e5
    V = modele.encode([pp + t for t in textes], batch_size=32, normalize_embeddings=True, show_progress_bar=False)

    def rang_bm25(q, lexique):
        if lexique:
            q = expand_medical_query(q)[0]
        return [i for i, _ in bm.search(q, top_k=len(cat))]

    def rang_dense(q, lexique):
        if lexique:
            q = expand_medical_query(q)[0]
        v = modele.encode([pq + q], normalize_embeddings=True, show_progress_bar=False)[0]
        return list(np.argsort(-(V @ v)))

    def fusion(*rangs, k=60):
        score = {}
        for rg in rangs:
            for pos, i in enumerate(rg[:200]):
                score[i] = score.get(i, 0) + 1 / (k + pos + 1)
        return sorted(score, key=lambda i: -score[i])

    # chaque méthode : question -> actes du catalogue classés du plus proche au moins proche
    methodes = {
        "mots (BM25)": lambda q: rang_bm25(q, False),
        "mots + lexique": lambda q: rang_bm25(q, True),
        "sens (e5)": lambda q: rang_dense(q, False),
        "sens + lexique": lambda q: rang_dense(q, True),
        "fusion mots + sens, lexique": lambda q: fusion(rang_bm25(q, True), rang_dense(q, True)),
    }
    K = (1, 5, 10, 20)
    variantes = [q for q in couvertes if q[0].endswith("-V")]      # formulations proches de celles d'un clinicien
    for nom_jeu, jeu in (("toutes (couvertes)", couvertes), ("variantes -V", variantes)):
        print(f"\n== {nom_jeu} : {len(jeu)} questions")
        print(f"{'méthode':<30}" + "".join(f"{'@' + str(k):>8}" for k in K))
        for nom, f in methodes.items():
            trouves = {k: 0 for k in K}
            for _, q, rows in jeu:
                pos = position_bonne_ligne(f(q)[: max(K)], cat, rows)
                for k in K:
                    if pos is not None and pos < k:     # la bonne ligne est parmi les k premiers candidats
                        trouves[k] += 1
            print(f"{nom:<30}" + "".join(f"{trouves[k] / max(len(jeu), 1):>8.0%}" for k in K))


def plafond(budget: int = 12000) -> None:
    """Suffisance de la recherche (toute la preuve attendue présente) pour trois conditions, en mode ajout :
    A = C8 seul ; B = C8 + passages du 1er acte candidat (sans LLM) ; C = C8 + passages de la bonne ligne quand elle
    figure parmi les 20 candidats (plafond d'un choix parfait par un LLM). Mesurée sur ce qui atteint le LLM
    (passages dans la limite de `budget` caractères, comme format_context) et sans limite."""
    sys.path.insert(0, str(RACINE / "src"))
    from rag_sfar.retrieval.bm25 import BM25Index
    from rag_sfar.retrieval.medical_lexicon import expand_medical_query
    from sfar_rag import chat as CH
    from sfar_rag.evaluation import benchmark as E
    from sfar_rag.evaluation.retrieval_metrics import coverage
    from sfar_rag.generation import rag as P

    cat = [json.loads(l) for l in CATALOGUE.read_text(encoding="utf-8").splitlines() if l.strip()]
    textes = [texte_entree(e) for e in cat]
    bm = BM25Index().build(textes)
    exemples = {e["id"] for e in E.few_shot_examples(E.load_enriched(RACINE / "data/benchmark/questions_enriched_draft.jsonl"))}
    lignes = [r for r in E.load_enriched(BENCH) if r.get("evidence_sets")
              and r["question_id"].removesuffix("-V") not in exemples]
    c8 = CH.construire_c8()

    def borne(docs):
        out, total = [], 0
        for d in docs:
            n = len(d.text) + 60                     # en-tête [Sx] (spécialité | page) ajouté par format_context
            if total + n > budget and out:
                break
            out.append(d.text)
            total += n
        return out

    def union(*listes):
        vus, out = set(), []
        for l in listes:
            for d in l:
                if d.chunk_id not in vus:
                    vus.add(d.chunk_id)
                    out.append(d)
        return out

    res = {c: {"borne": [], "libre": []} for c in "ABC"}
    details = []
    for row in lignes:
        q = P.question_text(row["q"])
        rows = [(e.get("table_coordinates") or {}).get("row") for e in row.get("evidence_current") or []]
        rows = [x for x in rows if x]
        cand = [i for i, _ in bm.search(expand_medical_query(q)[0], top_k=20)]
        base = c8.search(q)
        top1 = union(base, c8.search(textes[cand[0]])) if cand else base
        pos = position_bonne_ligne(cand, cat, rows)
        bonne = cand[pos] if pos is not None else None        # bonne ligne si elle est parmi les 20 candidats
        ideal = union(base, c8.search(textes[bonne])) if bonne is not None else base
        etat = {}
        for c, docs in (("A", base), ("B", top1), ("C", ideal)):
            b, l = coverage(row, borne(docs)), coverage(row, [d.text for d in docs])
            if b is None:
                break
            res[c]["borne"].append(b[2]); res[c]["libre"].append(l[2]); etat[c] = b[2]
        if etat:
            details.append((row["question_id"], etat))
    n = len(res["A"]["borne"])
    noms = {"A": "C8 seul", "B": "C8 + 1er candidat (sans LLM)", "C": "C8 + bonne ligne (plafond)"}
    print(f"\n{n} questions (5 exemples du prompt exclus) · suffisance de la recherche")
    print(f"{'condition':<32}{'≤ ' + str(budget) + ' car.':>14}{'sans limite':>14}")
    for c in "ABC":
        print(f"{noms[c]:<32}{sum(res[c]['borne']) / n:>14.1%}{sum(res[c]['libre']) / n:>14.1%}")
    for c in "BC":
        g = [q for q, e in details if e.get(c) and not e.get("A")]
        p = [q for q, e in details if e.get("A") and not e.get(c)]
        print(f"{noms[c]} contre C8 seul (≤ {budget} car.) : {len(g)} gagnées, {len(p)} perdues"
              + (f" · gagnées : {', '.join(g[:12])}" if g else "") + (f" · perdues : {', '.join(p[:12])}" if p else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["construire", "mesurer", "plafond"])
    a = ap.parse_args()
    {"construire": construire, "mesurer": mesurer, "plafond": plafond}[a.action]()


if __name__ == "__main__":
    main()
