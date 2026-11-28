#!/usr/bin/env python3
"""Évaluation déterministe (sans LLM) du benchmark observations_abp (30 questions).

Compare les réponses du RAG aux réponses attendues via des règles de texte
(regex normalisées). Détecte :
  - retrieval_failure : réponse "Hors périmètre"
  - correct : la réponse attendue est présente
  - incorrect : contenu erroné (négation de l'ABP attendue, mauvais médicament, etc.)

Usage (depuis la racine du dépôt) :
  python3 scripts/eval_observations.py \
      data/benchmark/externe/observations_abp.jsonl \
      results/externe_obs30__timothim_c8__P02/reponses.jsonl
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

# ----------------------------------------------------------------------------- normalisation

def norm(s: str) -> str:
    """Normalise en minuscules sans accents."""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", s).strip()

# ----------------------------------------------------------------------------- motifs

RE_HORS_PERIMETRE = re.compile(
    r"hors\s+p[eé]rim[èe]tre|ne\s+couvrent\s+pas|non\s+aborde|extraits\s+fournis\s+ne\s+couvrent|ne\s+traitent\s+pas\s+cette\s+question|ne\s+permettent\s+pas\s+de\s+r[ée]pondre",
    re.IGNORECASE,
)

RE_ABSTENTION = re.compile(
    r"pas\s+d['']?\s*antibio(?:pro)?phylaxie"
    r"|pas\s+d['’]?\s*abp\b|aucune\s+abp\b"   # abréviation « ABP » (antibioprophylaxie)
    r"|pas\s+de\s+prophylaxie"
    r"|aucune\s+antibio(?:pro)?phylaxie"
    r"|ne\s+n[eé]cessite\s+pas\s+d\s?[aA]B[Pp]"
    r"|antibio(?:pro)?phylaxie\s+\w+\s+n['']est\s+pas\s+n[eé]cessaire"
    r"|non\s+indiquee\s+.{0,20}antibio",
    re.IGNORECASE,
)

# Négation spécifique : « (antibioprophylaxie / céfazoline / ABP) n'est pas nécessaire »
RE_ABSTENTION_NEG_DRUG = re.compile(
    r"(antibio(?:pro)?phylaxie|cefa[zs]oline|abp)[^.]{0,60}?n['']est\s+pas\s+(n[eé]cessaire|indiquee|recommandee)",
    re.IGNORECASE,
)

# Dictionnaire des molécules reconnues (clé normalisée sans accents)
MOLECULES = {
    "cefazoline": "cefazoline",
    "cefazoline": "cefazoline",
    "cefuroxime": "cefuroxime",
    "cefuroxime": "cefuroxime",
    "cefoxitine": "cefoxitine",
    "cefoxitine": "cefoxitine",
    "amoxicilline": "amoxicilline_clavulanate",
    "amoxicilline_clavulanate": "amoxicilline_clavulanate",
    "amoxicilline/clavulanate": "amoxicilline_clavulanate",
    "clindamycine": "clindamycine",
    "clindamycine": "clindamycine",
    "vancomycine": "vancomycine",
    "vancomycine": "vancomycine",
    "teicoplanine": "teicoplanine",
    "teicoplanine": "teicoplanine",
    "tobramycine": "tobramycine",
    "tobramycine": "tobramycine",
    "metronidazole": "metronidazole",
    "metronidazole": "metronidazole",
    "gentamicine": "gentamicine",
    "gentamicine": "gentamicine",
    "fosfomycine": "fosfomycine",
    "fosfomycine": "fosfomycine",
}


def extract_molecules(text: str) -> set[str]:
    """Extrait les molécules reconnues d'un texte."""
    t = norm(text)
    found = set()
    # amoxicilline/clavulanate (avec ou sans accents)
    if re.search(r"amoxicilline\s*/?\s*clavulanate", t) or re.search(r"amoxicilline.clavulanate", t):
        found.add("amoxicilline_clavulanate")
    else:
        for pat, canon in [
            (r"\bcefazoline\b", "cefazoline"),
            (r"\bcefazoline\b", "cefazoline"),
            (r"\bcefuroxime\b", "cefuroxime"),
            (r"\bcefuroxime\b", "cefuroxime"),
            (r"\bcefoxitine\b", "cefoxitine"),
            (r"\bcefoxitine\b", "cefoxitine"),
            (r"\bclindamycine\b", "clindamycine"),
            (r"\bclindamycine\b", "clindamycine"),
            (r"\bvancomycine\b", "vancomycine"),
            (r"\bvancomycine\b", "vancomycine"),
            (r"\bteicoplanine\b", "teicoplanine"),
            (r"\bteicoplanine\b", "teicoplanine"),
            (r"\btobramycine\b", "tobramycine"),
            (r"\btobramycine\b", "tobramycine"),
            (r"\bmetronidazole\b", "metronidazole"),
            (r"\bmetronidazole\b", "metronidazole"),
            (r"\bgentamicine\b", "gentamicine"),
            (r"\bgentamicine\b", "gentamicine"),
        ]:
            if re.search(pat, t):
                found.add(canon)
    return found


# ----------------------------------------------------------------------------- règles par question

# Pour les questions « drug » : molécules attendues, sous la forme
#   {"require": [...]} : toutes doivent être présentes
#   {"choice": [[...], ...]} : au moins un des choix
# Les règles par question (grille de correction) sont dans un fichier de données non publié,
# à côté du jeu de questions : observations_abp_regles.json (voir README, « Données »).
EXPECTED_DRUGS: dict[str, dict] = {}


def load_rules(bench_path: Path) -> dict[str, dict]:
    path = bench_path.with_name(bench_path.stem + "_regles.json")
    if not path.exists():
        sys.exit(f"Grille de correction introuvable : {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def eval_one(qid: str, answer: str, benchmark_q: dict) -> dict:
    """Évalue une réponse. Retourne dict avec 'verdict' et 'detail'."""
    kind = benchmark_q["classification"]["answer_kind"]

    # 1. Hors périmètre → retrieval_failure
    if RE_HORS_PERIMETRE.search(answer):
        return {"verdict": "retrieval_failure", "detail": "Hors périmètre (échec de récupération)"}

    if "abstention" in kind:
        # 2. Questions d'abstention
        if RE_ABSTENTION.search(answer):
            return {"verdict": "correct", "detail": "Abstention correctement exprimée"}
        else:
            return {"verdict": "incorrect", "detail": "Abstention attendue, non détectée"}

    elif "drug" in kind:
        # 3. Questions de schéma thérapeutique
        mols = extract_molecules(answer)
        rules = EXPECTED_DRUGS.get(qid)

        if rules is None:
            return {"verdict": "unknown", "detail": "Pas de règles pour cette question"}

        # Vérifier la négation de l'ABP (« ABP n'est pas nécessaire »)
        negated = bool(RE_ABSTENTION_NEG_DRUG.search(answer))

        if "choice" in rules:
            ok = any(set(c) & mols for c in rules["choice"])
            if ok and negated:
                return {"verdict": "incorrect",
                        "detail": f"Molécule mentionnée mais ABP niée (mols={mols})"}
            return {"verdict": "correct" if ok else "incorrect",
                    "detail": f"Molécules détectées: {sorted(mols)}"}

        required = rules["require"]
        missing = [m for m in required if m not in mols]

        if negated:
            # Mentionne le bon médicament mais dit que ce n'est pas nécessaire
            return {"verdict": "incorrect",
                    "detail": f"ABP niée malgré molécule attendue {required} (mols={sorted(mols)})"}

        if not missing:
            return {"verdict": "correct", "detail": f"Molécules attendues présentes: {sorted(mols & set(required))}"}
        else:
            return {"verdict": "incorrect", "detail": f"Molécules manquantes: {missing} (trouvées: {sorted(mols)})"}

    return {"verdict": "unknown", "detail": "Type inconnu"}


# ----------------------------------------------------------------------------- main

def main() -> None:
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)

    bench_path = Path(sys.argv[1])
    resp_path = Path(sys.argv[2])
    EXPECTED_DRUGS.update(load_rules(bench_path))

    benchmark = {}
    for line in bench_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            benchmark[d["question_id"]] = d

    responses = {}
    for line in resp_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            responses[d["id"]] = d["answer"]

    # Évaluation
    results = {}
    for qid in sorted(benchmark):
        answer = responses.get(qid, "")
        res = eval_one(qid, answer, benchmark[qid])
        res["question"] = benchmark[qid]["proposed"]["question"][:80]
        res["answer_kind"] = benchmark[qid]["classification"]["answer_kind"]
        results[qid] = res

    # Résumé
    par_verdict = defaultdict(list)
    for qid, r in results.items():
        par_verdict[r["verdict"]].append(qid)

    total = len(results)
    print(f"{'='*70}")
    print(f"Évaluation déterministe — {resp_path.parent.name}")
    print(f"{'='*70}\n")
    print(f"{'ID':16s} {'verdict':20s} {'type':12s} {'détail'}")
    print(f"{'-'*16} {'-'*20} {'-'*12} {'-'*40}")
    for qid in sorted(results):
        r = results[qid]
        kind = r["answer_kind"][0][:10]
        print(f"{qid:16s} {r['verdict']:20s} {kind:12s} {r['detail']}")

    print(f"\n{'='*70}")
    print(f"RÉSUMÉ ({total} questions)")
    print(f"{'='*70}")
    n_correct = len(par_verdict.get("correct", []))
    n_incorrect = len(par_verdict.get("incorrect", []))
    n_rf = len(par_verdict.get("retrieval_failure", []))
    n_unknown = len(par_verdict.get("unknown", []))

    print(f"  Correct          : {n_correct:3d}  ({n_correct/total:.0%})")
    print(f"  Incorrect        : {n_incorrect:3d}  ({n_incorrect/total:.0%})")
    print(f"  Retrieval failure: {n_rf:3d}  ({n_rf/total:.0%})")
    if n_unknown:
        print(f"  Unknown          : {n_unknown:3d}")

    # Séparer retrieval failure des erreurs « sur les questions répondues »
    responded = total - n_rf
    print(f"\n  --- Sur les {responded} questions auxquelles le RAG a répondu :")
    if responded:
        print(f"  Taux de bonnes réponses: {n_correct}/{responded} = {n_correct/responded:.0%}")

    # Détail par type
    abst = [q for q in benchmark if "abstention" in benchmark[q]["classification"]["answer_kind"]]
    drug = [q for q in benchmark if "drug" in benchmark[q]["classification"]["answer_kind"]]
    for label, subset in [("Abstention", abst), ("Schéma (drug)", drug)]:
        ok = sum(1 for q in subset if results[q]["verdict"] == "correct")
        rf = sum(1 for q in subset if results[q]["verdict"] == "retrieval_failure")
        ko = sum(1 for q in subset if results[q]["verdict"] == "incorrect")
        print(f"  {label}: {ok}/{len(subset)} correctes, {rf} hors périmètre, {ko} incorrectes")

    # Export CSV
    out_csv = resp_path.parent / "eval_deterministe.csv"
    with open(out_csv, "w", encoding="utf-8") as f:
        f.write("question_id;verdict;type;detail\n")
        for qid in sorted(results):
            r = results[qid]
            f.write(f"{qid};{r['verdict']};{r['answer_kind'][0]};{r['detail']}\n")
    print(f"\n  → {out_csv}")

    # Export JSON
    out_json = resp_path.parent / "eval_deterministe.json"
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  → {out_json}")


if __name__ == "__main__":
    main()
