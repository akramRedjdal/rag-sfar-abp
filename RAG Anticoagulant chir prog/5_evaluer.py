"""
Étape 5 : vérifier les réponses du benchmark contre les références, sans LLM.

Contrôles automatiques, question par question :
  - localisation : les recommandations attendues (evidence_sets du benchmark) sont-elles citées
    dans la "localisation" rendue par le LLM ? (rappel, et complète oui / non)
  - recherche    : ces recommandations étaient-elles au moins dans les extraits fournis au LLM ?
                   (si non, c'est la recherche qui a raté, pas le LLM)
  - mots-clés    : quand le benchmark donne un answer_key (« J-6 », « 1,2 », « très élevé »...),
                   chaque élément figure-t-il dans la réponse ?
  - hors extraits : le LLM a-t-il cité un identifiant qu'on ne lui avait pas fourni ?

Ce qui n'est PAS vérifié automatiquement : le fond des réponses sans answer_key (relais oui / non,
modalités de reprise...). Pour celles-là, la colonne reference_answer est à côté de la réponse dans
evaluation.csv : relecture médicale, ou juge LLM dans un second temps.

Usage :
    python 5_evaluer.py benchmark/anticoag2026.jsonl benchmark/reponses.jsonl

Sorties (à côté de reponses.jsonl) :
  - evaluation.csv          une ligne par question, à ouvrir dans Excel (séparateur ;)
  - evaluation_resume.json  les taux globaux, par question type et par classe d'anticoagulant
"""

import csv
import json
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path


def plat(s):
    s = unicodedata.normalize("NFKD", str(s).lower()).encode("ascii", "ignore").decode()
    for a, b in (("−", "-"), ("–", "-"), ("—", "-"), (" ", " ")):
        s = s.replace(a, b)
    s = " ".join(s.split())
    s = s.replace(" -", "-").replace("- ", "-")          # « J - 6 » -> « j-6 »
    return "".join("," if c == "." and 0 < i < len(s) - 1 and s[i - 1].isdigit() and s[i + 1].isdigit() else c
                   for i, c in enumerate(s))           # 1.5 -> 1,5


def attendus(item):
    ids = []
    for es in item.get("evidence_sets") or []:
        ids += es.get("required_evidence_ids") or []
    return list(dict.fromkeys(ids))


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    bench_path, rep_path = Path(sys.argv[1]), Path(sys.argv[2])
    items = [json.loads(l) for l in bench_path.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    reps = {}
    for l in rep_path.read_text(encoding="utf-8").splitlines():
        if l.strip():
            d = json.loads(l)
            reps[d["id"]] = d                                # la dernière ligne d'un id fait foi

    lignes, groupes = [], defaultdict(lambda: defaultdict(list))
    for it in items:
        r = reps.get(it["id"])
        gold = attendus(it)
        cles = (it.get("answer_key") or {}).get("all_of") or []
        loc = [x["id"] for x in r["localisation"]] if r else []
        fournis = set(r["extraits_fournis"]) if r else set()
        rep = r["reponse"] if r else ""
        ligne = {
            "id": it["id"], "cas": it.get("group"), "question_no": it.get("meta", {}).get("question_no"),
            "question_courte": it.get("meta", {}).get("question", ""),
            "classe": "AOD" if "aod" in it.get("tags", []) else "AVK" if "avk" in it.get("tags", []) else "",
            "reference_answer": it.get("reference_answer", ""), "reponse": rep,
            "localisation": ", ".join(loc), "attendu": ", ".join(gold),
            "repondu": bool(r and rep),
            "loc_rappel": (len(set(gold) & set(loc)) / len(gold)) if gold and r else None,
            "loc_complete": (set(gold) <= set(loc)) if gold and r else None,
            "loc_1er_juste": (bool(loc) and loc[0] in gold) if gold and r else None,
            "recherche_complete": (set(gold) <= fournis) if gold and r else None,
            "mots_cles": (all(plat(c) in plat(rep) for c in cles)) if cles and r else None,
            "hors_extraits": ", ".join(r.get("localisation_hors_extraits", [])) if r else "",
            "json_valide": r.get("json_valide") if r else None,
            "recherches": " || ".join(r.get("recherches", [])) if r else "",
        }
        lignes.append(ligne)
        for cle in ("global", f"question {ligne['question_no']} : {ligne['question_courte']}", f"classe {ligne['classe']}"):
            for m in ("repondu", "loc_rappel", "loc_complete", "loc_1er_juste", "recherche_complete", "mots_cles"):
                if ligne[m] is not None:
                    groupes[cle][m].append(float(ligne[m]))
            groupes[cle]["hors_extraits"].append(float(bool(ligne["hors_extraits"])))

    sortie = rep_path.parent
    with (sortie / "evaluation.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0]), delimiter=";")
        w.writeheader()
        for l in lignes:
            w.writerow({k: ("" if v is None else ("oui" if v is True else "non" if v is False else
                                                  round(v, 2) if isinstance(v, float) else v))
                        for k, v in l.items()})

    resume = {g: {m: {"taux": round(sum(v) / len(v), 3), "n": len(v)} for m, v in ms.items()}
              for g, ms in groupes.items()}
    (sortie / "evaluation_resume.json").write_text(json.dumps(resume, ensure_ascii=False, indent=1), encoding="utf-8")

    noms = [("repondu", "répondu"), ("recherche_complete", "preuves retrouvées"), ("loc_complete", "localisation complète"),
            ("loc_rappel", "rappel localisation"), ("loc_1er_juste", "1re localisation juste"),
            ("mots_cles", "mots-clés présents"), ("hors_extraits", "cite hors extraits")]
    print(f"{len(reps)} réponses pour {len(items)} questions\n")
    print(f"{'':58}" + "".join(f"{n[:13]:>15}" for _, n in noms))
    for g in sorted(resume, key=lambda x: (x != "global", x)):
        cells = []
        for m, _ in noms:
            v = resume[g].get(m)
            cells.append(f"{v['taux']:>9.0%} ({v['n']:>2})" if v else f"{'-':>15}")
        print(f"{g[:58]:58}" + "".join(cells))
    print(f"\nDétail par question -> {sortie / 'evaluation.csv'}\nRésumé -> {sortie / 'evaluation_resume.json'}")


if __name__ == "__main__":
    main()
