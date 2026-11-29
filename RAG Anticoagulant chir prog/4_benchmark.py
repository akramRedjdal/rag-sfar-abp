"""
Étape 4 : faire passer un benchmark (JSONL) au RAG anticoagulants, avec un LLM OpenRouter.

Pour chaque question, le LLM dispose d'un outil, rechercher_rfe_anticoagulants, qui lance la
recherche de 3_rag.py SANS modification (bge-m3 via Ollama, similarité cosinus dans la base DuckDB,
puis ajout des passages liés : conditions, exclusions, définitions, renvois, voir aussi).
  - 1er tour : la recherche est IMPOSÉE (toutes les questions du benchmark sont cliniques) ;
  - ensuite le LLM peut relancer jusqu'à MAX_RECHERCHES recherches ciblées (insuffisance rénale,
    risque hémorragique de l'acte, valve mécanique...), puis il répond ;
  - il rend un JSON : {"reponse": "...", "localisation": ["R3.1", "Q3-ARG-2", ...]}.

Le LLM ne voit QUE le champ "question" du benchmark : ni la réponse de référence, ni les preuves.

Entrée  : le benchmark, par exemple benchmark/anticoag2026.jsonl
Sorties (dossier benchmark/) :
  - questions.jsonl   une ligne par question : id, groupe, question (texte strictement identique à l'entrée)
  - reponses.jsonl    une ligne par question : id, reponse, localisation (identifiants + pages + titres),
                      recherches lancées, extraits fournis au LLM, modèle, durée, tokens

Prérequis : Ollama lancé avec bge-m3 ; base construite (étapes 1 et 2) ;
            clé OpenRouter dans OPENROUTER_API_KEY ou dans le fichier .env de ce dossier.

Usage :
    python 4_benchmark.py --ollama --verifier                 SANS CLÉ : LLM local d'Ollama (gemma4:12b de 3_rag.py)
    python 4_benchmark.py benchmark/anticoag2026.jsonl --ollama          tout le benchmark en local
    python 4_benchmark.py --verifier                          vérifie la clé, le modèle et l'appel d'outils
    python 4_benchmark.py benchmark/anticoag2026.jsonl --n 3   essai sur 3 questions
    python 4_benchmark.py benchmark/anticoag2026.jsonl         tout le benchmark (reprend où il s'est arrêté)
    python 4_benchmark.py benchmark/anticoag2026.jsonl --modele qwen/qwen3-32b --sortie benchmark/qwen3
"""

import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path

DOSSIER = Path(__file__).resolve().parent

# 3_rag.py est réutilisé tel quel (recherche, mise en forme des passages, consignes)
_spec = importlib.util.spec_from_file_location("rag3", DOSSIER / "3_rag.py")
rag3 = importlib.util.module_from_spec(_spec)
sys.modules["rag3"] = rag3
_spec.loader.exec_module(rag3)

OPENROUTER_URL = "https://openrouter.ai/api/v1"
MODELE_LLM = os.environ.get("OPENROUTER_MODEL", "mistralai/mistral-small-3.2-24b-instruct")
TEMPERATURE = 0.0
MAX_TOKENS = 2000
MAX_RECHERCHES = 3

NOM_OUTIL = "rechercher_rfe_anticoagulants"
OUTIL = {
    "type": "function",
    "function": {
        "name": NOM_OUTIL,
        "description": (
            "Recherche dans la RFE GIHP/SFAR 2026 « Gestion des anticoagulants pour une procédure invasive "
            "programmée » : recommandations R1 à R11, argumentaires, définitions, annexes de classification du "
            "risque hémorragique par spécialité. Renvoie des extraits identifiés entre crochets ([R3.1], "
            "[Q3-ARG-2], [ANX-ORTHO-1]...). Peut être rappelée avec une requête ciblée sur une condition "
            "manquante (fonction rénale, risque hémorragique de l'acte, ALR, valve mécanique, MTEV...)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "requete": {"type": "string",
                            "description": "Question clinique en français, autonome : anticoagulant, indication, "
                                           "procédure et anesthésie, DFGe, poids, antécédents utiles."}
            },
            "required": ["requete"],
        },
    },
}

CONSIGNE_OUTIL = """
Utilisation de l'outil :
- Appelle rechercher_rfe_anticoagulants avant de répondre. Si une condition du cas (fonction rénale, risque hémorragique de la procédure, type d'ALR, indication de l'anticoagulant) n'est pas couverte par les extraits, relance une recherche ciblée.
"""

FORMAT_REPONSE = """
Format de la réponse finale, OBLIGATOIRE : un seul objet JSON, sans texte autour, sans bloc de code :
{"reponse": "<réponse courte et directe à la question posée, avec les conditions qui la déterminent>",
 "localisation": ["<identifiant d'extrait>", "..."]}
- "localisation" : les identifiants EXACTS des extraits (entre crochets dans les extraits, par exemple R3.1, R10.3.1, Q3-ARG-5, ANX-ORTHO-1) qui fondent la réponse, du plus important au moins important. Uniquement des identifiants qui figurent dans les extraits reçus.
- Si les extraits ne permettent pas de répondre : "reponse" le dit, "localisation" est une liste vide.
"""


# ---------------------------------------------------------------------------
# OpenRouter
# ---------------------------------------------------------------------------

def cle_openrouter():
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"]
    env = DOSSIER / ".env"
    if env.exists():
        for ligne in env.read_text(encoding="utf-8-sig").splitlines():
            if ligne.strip().startswith("OPENROUTER_API_KEY="):
                val = ligne.split("=", 1)[1].strip().strip("'\"")
                if val:
                    return val
    sys.exit("Clé OpenRouter introuvable : variable OPENROUTER_API_KEY ou ligne OPENROUTER_API_KEY=... dans .env")


def client_openrouter():
    from openai import OpenAI
    return OpenAI(base_url=OPENROUTER_URL, api_key=cle_openrouter(), max_retries=4, timeout=180,
                  default_headers={"X-Title": "Benchmark RAG anticoagulants"})


def texte_message(m):
    c = m.content
    if isinstance(c, list):
        c = "".join(p.get("text", "") if isinstance(p, dict) else getattr(p, "text", "") or "" for p in c)
    return c or ""


def verifier(modele):
    """Trois contrôles : la clé est acceptée, le modèle répond, le modèle sait appeler un outil."""
    client = client_openrouter()
    print(f"Modèle : {modele}")
    t = time.time()
    r = client.chat.completions.create(model=modele, messages=[{"role": "user", "content": "Réponds juste : OK"}],
                                       max_tokens=20, temperature=0)
    print(f"  1. clé et modèle : OK ({time.time() - t:.1f} s) -> {texte_message(r.choices[0].message).strip()!r}"
          f" | modèle servi : {r.model}")
    r = client.chat.completions.create(
        model=modele, messages=[{"role": "user", "content": "Quand arrêter l'apixaban avant une colectomie ?"}],
        tools=[OUTIL], tool_choice={"type": "function", "function": {"name": NOM_OUTIL}}, max_tokens=200, temperature=0)
    appels = r.choices[0].message.tool_calls or []
    if appels:
        print(f"  2. appel d'outil : OK -> {appels[0].function.name}({appels[0].function.arguments})")
    else:
        print("  2. appel d'outil : NON. Ce modèle (ou son fournisseur) n'appelle pas les outils : "
              "le script lancera la recherche lui-même, mais choisis plutôt un modèle avec le filtre « Tools ».")
    base = rag3.Base(rag3.BASE)
    principaux, _ = rag3.contexte_pour(base, "apixaban colectomie arrêt")
    print(f"  3. base + Ollama ({base.modele}) : OK -> meilleur extrait [{principaux[0]['id']}]")


# ---------------------------------------------------------------------------
# Une question
# ---------------------------------------------------------------------------

def rechercher(base, requete, deja):
    """Recherche de 3_rag.py inchangée ; renvoie le texte pour le LLM et les extraits NOUVEAUX."""
    principaux, ajouts = rag3.contexte_pour(base, requete)
    nouveaux = [c for c in principaux + ajouts if c["id"] not in deja]
    if not nouveaux:
        return "Aucun nouvel extrait (déjà fournis par une recherche précédente).", []
    return "\n\n---\n\n".join(rag3.formater_passage(c) for c in nouveaux), nouveaux


def extraire_json(texte):
    """Dernier objet JSON contenant "reponse" ; à défaut, le texte brut et les identifiants cités entre crochets."""
    t = re.sub(r"```(?:json)?", "", texte)
    for m in reversed(list(re.finditer(r"\{", t))):
        try:
            obj, _ = json.JSONDecoder().raw_decode(t[m.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "reponse" in obj:
            loc = obj.get("localisation") or []
            if isinstance(loc, str):
                loc = [loc]
            return str(obj["reponse"]).strip(), [str(x).strip().strip("[]") for x in loc], True
    return texte.strip(), re.findall(r"\[([A-Z][A-Z0-9.\-]+)\]", texte), False


def repondre(base, client, modele, question):
    messages = [{"role": "system", "content": rag3.CONSIGNES + "\n" + CONSIGNE_OUTIL + FORMAT_REPONSE},
                {"role": "user", "content": question}]
    recherches, fournis, tokens = [], {}, [0, 0]
    while True:
        if not recherches:
            choix = {"type": "function", "function": {"name": NOM_OUTIL}}
        elif len(recherches) >= MAX_RECHERCHES:
            choix = "none"
        else:
            choix = "auto"
        r = client.chat.completions.create(model=modele, messages=messages, tools=[OUTIL], tool_choice=choix,
                                           temperature=TEMPERATURE, max_tokens=MAX_TOKENS)
        if r.usage:
            tokens[0] += r.usage.prompt_tokens or 0
            tokens[1] += r.usage.completion_tokens or 0
        m = r.choices[0].message
        appels = []
        if choix != "none":
            for tc in m.tool_calls or []:
                try:
                    req = json.loads(tc.function.arguments or "{}").get("requete") or question
                except json.JSONDecodeError:
                    req = question
                appels.append((tc.id, req))
        if not recherches and not appels:          # tool_choice ignoré par le fournisseur
            appels = [("recherche_imposee", question)]
        if not appels:
            return texte_message(m), recherches, fournis, tokens, r.model
        contenu = "" if appels[0][0] == "recherche_imposee" else (m.content or "")
        messages.append({"role": "assistant", "content": contenu, "tool_calls": [
            {"id": i, "type": "function",
             "function": {"name": NOM_OUTIL, "arguments": json.dumps({"requete": q}, ensure_ascii=False)}}
            for i, q in appels]})
        for i, req in appels:
            texte, nouveaux = rechercher(base, req, fournis)
            for c in nouveaux:
                fournis[c["id"]] = c
            recherches.append(req)
            messages.append({"role": "tool", "tool_call_id": i, "content": texte})


def repondre_ollama(base, modele, question):
    """Mode local sans clé : la chaîne de 3_rag.py telle quelle (une recherche + passages liés, même prompt,
    même contexte de 32 768 tokens), avec la consigne de rendre la réponse et la localisation en JSON."""
    principaux, ajouts = rag3.contexte_pour(base, question)
    fournis = {c["id"]: c for c in principaux + ajouts}
    r = rag3.ollama("/api/chat", {
        "model": modele,
        "messages": [{"role": "system", "content": rag3.CONSIGNES + "\n" + FORMAT_REPONSE},
                     {"role": "user", "content": rag3.construire_prompt(question, principaux, ajouts)}],
        "stream": False, "format": "json", "think": False,   # gemma4 : sans cela, réponses vides (tout part dans la réflexion)
        "options": {"num_ctx": rag3.CONTEXTE_LLM, "temperature": TEMPERATURE, "num_predict": 2048},
    })
    tokens = [r.get("prompt_eval_count") or 0, r.get("eval_count") or 0]
    return r.get("message", {}).get("content", ""), [question], fournis, tokens, f"ollama:{modele}"


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Benchmark du RAG anticoagulants via OpenRouter")
    p.add_argument("benchmark", nargs="?", type=Path)
    p.add_argument("--verifier", action="store_true", help="vérifier la clé, le modèle, l'appel d'outils et la base")
    p.add_argument("--modele", default=MODELE_LLM, help="modèle OpenRouter")
    p.add_argument("--ollama", nargs="?", const=rag3.MODELE_LLM, metavar="MODELE",
                   help=f"LLM local via Ollama, sans clé (défaut : {rag3.MODELE_LLM}, celui de 3_rag.py)")
    p.add_argument("--n", type=int, help="ne traiter que les N premières questions (essai)")
    p.add_argument("--sortie", type=Path, default=DOSSIER / "benchmark")
    args = p.parse_args()

    if args.ollama:
        args.modele = f"ollama:{args.ollama}"
    if args.verifier:
        if args.ollama:
            base = rag3.Base(rag3.BASE)
            t = time.time()
            brut, _, fournis, _, _ = repondre_ollama(base, args.ollama, "Apixaban, colectomie, DFGe 80 : dernière prise ?")
            print(f"Ollama {args.ollama} + base {base.modele} : OK ({time.time() - t:.0f} s)\n{brut[:300]}")
        else:
            verifier(args.modele)
        return
    if not args.benchmark:
        p.error("indiquer le fichier du benchmark, ou --verifier")

    lignes = [l for l in args.benchmark.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    items = [json.loads(l) for l in lignes]
    args.sortie.mkdir(parents=True, exist_ok=True)

    # 1. Fichier questions : texte strictement identique à l'entrée, vérifié
    f_q = args.sortie / "questions.jsonl"
    with f_q.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps({"id": it["id"], "group": it.get("group"), "question": it["question"]},
                               ensure_ascii=False) + "\n")
    relu = [json.loads(l) for l in f_q.read_text(encoding="utf-8").splitlines()]
    assert [q["question"] for q in relu] == [it["question"] for it in items], "question modifiée !"
    empreinte = hashlib.sha256("\n".join(it["question"] for it in items).encode()).hexdigest()[:12]
    print(f"{len(items)} questions -> {f_q} (textes identiques à l'entrée, empreinte {empreinte})")

    # 2. Réponses (reprise : les questions déjà répondues sont sautées)
    f_r = args.sortie / "reponses.jsonl"
    faites = set()
    if f_r.exists():
        for l in f_r.read_text(encoding="utf-8").splitlines():
            if l.strip():
                d = json.loads(l)
                if d.get("reponse") and d.get("modele_demande") == args.modele:
                    faites.add(d["id"])
    a_faire = [it for it in items if it["id"] not in faites][: args.n]
    print(f"{len(faites)} déjà faites, {len(a_faire)} à faire avec {args.modele}")

    base = rag3.Base(rag3.BASE)
    client = None if args.ollama else client_openrouter()
    n_err = 0
    for k, it in enumerate(a_faire, 1):
        t = time.time()
        try:
            if args.ollama:
                brut, recherches, fournis, tokens, servi = repondre_ollama(base, args.ollama, it["question"])
            else:
                brut, recherches, fournis, tokens, servi = repondre(base, client, args.modele, it["question"])
        except Exception as e:  # noqa: BLE001 (on continue, la question sera refaite au prochain lancement)
            n_err += 1
            print(f"  [{k}/{len(a_faire)}] {it['id']} ERREUR {type(e).__name__}: {str(e)[:200]}")
            if n_err >= 5:
                sys.exit("5 erreurs : arrêt. Vérifier avec --verifier.")
            continue
        reponse, loc, json_ok = extraire_json(brut)
        localisation, hors_extraits = [], []
        for ident in dict.fromkeys(loc):
            c = fournis.get(ident) or base.lire(ident)
            if c is None:
                hors_extraits.append(ident)          # identifiant inexistant dans la base
                continue
            if ident not in fournis:
                hors_extraits.append(ident)          # existe, mais n'a pas été fourni au LLM
            localisation.append({"id": ident, "type": c["type"], "pages": c["meta"].get("pages", []),
                                 "titre": c["titre"], "sous_titres": c["meta"].get("sous_titres", [])})
        ligne = {"id": it["id"], "reponse": reponse, "localisation": localisation,
                 "localisation_hors_extraits": hors_extraits, "json_valide": json_ok,
                 "recherches": recherches, "extraits_fournis": list(fournis),
                 "modele_demande": args.modele, "modele_servi": servi,
                 "tokens_entree": tokens[0], "tokens_sortie": tokens[1],
                 "secondes": round(time.time() - t, 1), "reponse_brute": brut}
        with f_r.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ligne, ensure_ascii=False) + "\n")
        print(f"  [{k}/{len(a_faire)}] {it['id']} ({ligne['secondes']} s) "
              f"{', '.join(x['id'] for x in localisation) or '-'} | {reponse[:90]}")
    print(f"Réponses -> {f_r}\nÉtape suivante : python 5_evaluer.py {args.benchmark} {f_r}")


if __name__ == "__main__":
    main()
