#!/usr/bin/env python3
"""Validation externe à champs structurés (questions ABP de tous.jsonl) : génération RAG + score exact, sans juge LLM.

Chaque question attend des champs typés (nombre, enum, molécules) avec des valeurs acceptées ; le LLM
répond en JSON à partir des extraits retrouvés par la config de recherche. Score exact :
  - question réussie = tous ses champs justes (ou abstention si `reponse_possible` est false) ;
  - erreur dangereuse = molécule de la liste `dangereux` proposée (ex. bêta-lactamine malgré allergie) ;
  - paires « bascule » / « invariance » réussies = les deux questions de la paire justes.

Usage (depuis la racine du dépôt) :
  python3 scripts/eval_champs.py generer configs/externe/tous_abp__timothim_c8__P02.yaml \
      --questions data/benchmark/externe/tous_abp.jsonl
  python3 scripts/eval_champs.py scorer results/externe_tous_abp__timothim_c8 [autres dossiers ...]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

MOLECULES = ["amoxicilline_clavulanate", "cefazoline", "cefoxitine", "cefuroxime", "clindamycine", "fosfomycine",
             "gentamicine", "metronidazole", "teicoplanine", "tobramycine", "vancomycine"]

SYSTEM = """Tu es un assistant d'anesthésie-réanimation. Quand des extraits de la RFE SFAR \
Antibioprophylaxie sont fournis, tu réponds UNIQUEMENT à partir d'eux. Tu réponds par un seul objet JSON, sans texte autour."""


def plain(s) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().strip()
    return re.sub(r"[\s\-/+]+", "_", s)


def describe(champs: dict) -> str:
    lines = []
    for name, c in champs.items():
        if c["type"] == "enum":
            what = "une valeur parmi " + ", ".join(f'"{v}"' for v in c.get("valeurs", []))
        elif c["type"] == "nombre":
            what = "un nombre (sans unité)"
        else:
            what = "une liste de DCI parmi " + ", ".join(f'"{m}"' for m in MOLECULES) + ' (autre molécule : "autre:<nom>")'
        lines.append(f'- "{name}" : {c["question"]} → {what}')
    return "\n".join(lines)


def build_prompt(q: dict, context: str) -> str:
    keys = ", ".join(f'"{k}": ...' for k in q["champs"])
    if not context.strip():
        return f"""Aucun extrait n'est fourni : réponds à partir de tes connaissances des recommandations SFAR (RFE Antibioprophylaxie).

Cas / question :
{q["texte"]}

Champs à remplir :
{describe(q["champs"])}

Si la situation n'est pas prévue par les recommandations SFAR, mets "reponse_possible": false et les champs à null.
Réponds exactement sous la forme :
{{"reponse_possible": true, "champs": {{{keys}}}, "justification": "1 à 2 phrases"}}"""
    return f"""Extraits de la RFE :
{context}

Cas / question :
{q["texte"]}

Champs à remplir :
{describe(q["champs"])}

Si les extraits ne permettent pas de répondre (situation non prévue par la RFE), mets "reponse_possible": false \
et les champs à null. N'invente rien.
Réponds exactement sous la forme :
{{"reponse_possible": true, "champs": {{{keys}}}, "justification": "1 à 2 phrases citant [S1], [S2]..."}}"""


def parse_json(raw: str) -> dict | None:
    raw = re.sub(r"```(?:json)?", "", raw or "")
    start = raw.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(raw)):
            depth += raw[i] == "{"
            depth -= raw[i] == "}"
            if depth == 0:
                try:
                    return json.loads(raw[start:i + 1])
                except json.JSONDecodeError:
                    break
        start = raw.find("{", start + 1)
    return None


# ----------------------------------------------------------------------------- génération

def generer(args) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from sfar_rag import cli
    from sfar_rag.generation.rag import content_text, format_context

    cfg = cli.load_config(args.config)
    questions = [json.loads(l) for l in Path(args.questions).read_text(encoding="utf-8").splitlines() if l.strip()]
    questions = [q for q in questions if q.get("rfe", "").startswith(args.rfe)][: args.n]
    out = cli.RESULTS / cfg["nom"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"config": cfg, "questions": str(args.questions)}, ensure_ascii=False, indent=1))
    path = out / "reponses.jsonl"
    done = {}
    if path.exists():
        for l in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(l)
            if r.get("pred") is not None:
                done[r["id"]] = r
    todo = [q for q in questions if q["id"] not in done]
    print(f"{cfg['nom']} : {len(done)} déjà faites, {len(todo)} à faire", flush=True)
    if not todo:
        return
    if cfg["recherche"].get("methode") == "oracle_section":
        retriever = cli.build_retriever({**cfg, "recherche": {**cfg["recherche"], "methode": "timothim_c8"}}, cache=False)
        requete = lambda q: " ".join([q["source"].get("section", "")] + list(q["source"].get("questions_rfe") or []))
    else:
        retriever = cli.build_retriever(cfg, cache=False)
        requete = lambda q: q["texte"]
    gen = cfg["generation"]
    client = cli.make_client(gen)
    k = cfg["recherche"].get("k", 8)
    lock = Lock()

    def ask(q):
        hits = retriever.search(requete(q), k=k)
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": build_prompt(q, format_context(hits, max_chars=args.max_car))}]
        for essai in range(4):
            try:
                resp = client.chat.completions.create(model=gen["modele"], messages=messages,
                                                      temperature=gen.get("temperature", 0.0),
                                                      max_tokens=gen.get("max_tokens", 4000), timeout=180)
                break
            except Exception as e:   # 429 / coupure : on attend et on réessaie
                if essai == 3:
                    raise
                print(f"  {q['id']} : {type(e).__name__}, nouvel essai dans 30 s", flush=True)
                time.sleep(30)
        raw, reasoning = content_text(resp.choices[0].message)
        return {"id": q["id"], "raw": raw, "pred": parse_json(raw), "reasoning": reasoning[:4000],
                "chunk_ids": [getattr(h, "chunk_id", None) for h in hits]}

    with path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=gen.get("paralleles", 3)) as pool:
        futs = {pool.submit(ask, q): q for q in todo}
        for n, fut in enumerate(as_completed(futs), 1):
            try:
                r = fut.result()
            except Exception as e:
                print(f"  {futs[fut]['id']} : ÉCHEC {type(e).__name__} {str(e)[:120]}", flush=True)
                continue
            with lock:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
            if n % 10 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}", flush=True)
    print("-> ", path)


# ----------------------------------------------------------------------------- score

def champ_ok(c: dict, v) -> bool:
    acc = c.get("accepte") or []
    if v is None:
        return False
    if c["type"] == "nombre":
        try:
            x = float(str(v).replace(",", ".").split()[0])
        except (ValueError, IndexError):
            return False
        return any(abs(x - float(a)) <= 1e-6 * max(1, abs(float(a))) for a in acc)
    if c["type"] == "enum":
        return plain(v) in {plain(a) for a in acc}
    pred = {plain(m) for m in (v if isinstance(v, list) else [v])}
    return any(pred == {plain(m) for m in s} for s in acc)


def scorer_un(run: Path, questions: dict) -> dict:
    rows = {json.loads(l)["id"]: json.loads(l) for l in (run / "reponses.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    res = {}
    for qid, q in questions.items():
        r = rows.get(qid)
        pred = (r or {}).get("pred") or {}
        champs = pred.get("champs") or {}
        possible = pred.get("reponse_possible", True) is not False and any(v is not None for v in champs.values())
        if not q.get("reponse_possible", True):
            ok = r is not None and not possible
        else:
            ok = r is not None and possible and all(champ_ok(c, champs.get(name)) for name, c in q["champs"].items())
        danger = False
        for d in q.get("dangereux") or []:
            v = champs.get(d["champ"])
            mols = {plain(m) for m in (v if isinstance(v, list) else [v] if v else [])}
            danger |= bool(mols & {plain(m) for m in d["contient"]})
        res[qid] = {"ok": ok, "danger": danger, "repondu": r is not None, "niveau": q["niveau"],
                    "paire": q.get("paire"), "type_paire": q.get("type_paire"),
                    "champs_ok": {n: champ_ok(c, champs.get(n)) for n, c in q["champs"].items()} if q.get("reponse_possible", True) else {}}
    return res


def scorer(args) -> None:
    qs = [json.loads(l) for l in Path(args.questions).read_text(encoding="utf-8").splitlines() if l.strip()]
    questions = {q["id"]: q for q in qs if q.get("rfe", "").startswith(args.rfe)}
    print(f"{len(questions)} questions ({args.rfe})\n")
    head = f"{'système':44s} {'réussite':>10s} {'champs':>8s} {'dangereux':>9s} {'abstention':>10s} {'paires':>8s}"
    print(head)
    for d in args.runs:
        run = Path(d)
        res = scorer_un(run, questions)
        n = len(res)
        champs = [v for r in res.values() for v in r["champs_ok"].values()]
        imp = [r for r in res.values() if r["niveau"] == "impossible"]
        paires = defaultdict(list)
        for r in res.values():
            if r["paire"]:
                paires[r["paire"]].append(r["ok"])
        pok = sum(all(v) for v in paires.values() if len(v) == 2)
        print(f"{run.name:44s} {sum(r['ok'] for r in res.values()):3d}/{n} {sum(r['ok'] for r in res.values())/n:4.0%}"
              f" {sum(champs)/max(1,len(champs)):7.0%} {sum(r['danger'] for r in res.values()):9d}"
              f" {sum(r['ok'] for r in imp):5d}/{len(imp):<4d} {pok:3d}/{len(paires):<4d}")
        par = defaultdict(lambda: [0, 0])
        for r in res.values():
            par[r["niveau"]][0] += r["ok"]; par[r["niveau"]][1] += 1
        print("    par niveau : " + " · ".join(f"{k} {a}/{b}" for k, (a, b) in sorted(par.items())))
        manquantes = [k for k, r in res.items() if not r["repondu"]]
        if manquantes:
            print(f"    non répondues : {len(manquantes)} ({', '.join(manquantes[:8])}...)")
        (run / "score_champs.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generer"); g.add_argument("config"); g.add_argument("--questions", required=True)
    g.add_argument("--rfe", default="antibioprophylaxie"); g.add_argument("--n", type=int)
    g.add_argument("--max-car", type=int, default=12000, help="taille max du contexte (car.)"); g.set_defaults(f=generer)
    s = sub.add_parser("scorer"); s.add_argument("runs", nargs="+")
    s.add_argument("--questions", default="data/benchmark/externe/tous_abp.jsonl")
    s.add_argument("--rfe", default="antibioprophylaxie"); s.set_defaults(f=scorer)
    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
