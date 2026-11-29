"""
Étape 3 : poser une question au LLM local, augmentée par les recommandations (RAG).

Ce script est lancé à chaque question (ou une fois, en mode interactif) :
  1. il vectorise la question avec le MÊME modèle d'embedding que la base (bge-m3) ;
  2. il cherche les passages les plus proches dans la base (similarité cosinus, rien d'autre) ;
  3. il ajoute les passages liés (conditions, exclusions, définitions, renvois) ;
  4. il construit le prompt et l'envoie au LLM (gemma4:12b), qui rédige la réponse.

La force des recommandations (GRADE, accord) n'intervient JAMAIS dans la recherche ni
dans le classement : elle est seulement affichée au LLM et à l'utilisateur, à titre informatif.

Prérequis : pip install duckdb ; ollama pull bge-m3 ; ollama pull gemma4:12b ; étape 2 faite.

Usage :
    python 3_rag.py                         mode interactif (Ctrl+C pour quitter)
    python 3_rag.py "ma question"           une seule question
    python 3_rag.py --recherche "question"  montre seulement les passages retrouvés (sans LLM)
    python 3_rag.py --prompt "question"     affiche aussi le prompt complet envoyé au LLM
"""

import argparse
import csv
import json
import re
import sys
import unicodedata
import urllib.request
from pathlib import Path

import duckdb

DOSSIER = Path(__file__).resolve().parent
BASE = DOSSIER / "sortie" / "base_vectorielle.duckdb"

OLLAMA = "http://localhost:11434"
MODELE_LLM = "gemma4:12b"
CONTEXTE_LLM = 16384        # longueur de contexte demandée à Ollama pour cette requête
K = 6                       # nombre de passages retrouvés par la recherche principale
MAX_VOIR_AUSSI = 4          # nombre maximum de passages « voir aussi » ajoutés
MARGE_RENVOI = 0.08         # un renvoi n'est gardé que s'il est presque aussi proche que le meilleur passage
INCLUSIONS = DOSSIER / "corrections_manuelles.csv"   # correction 1 : lignes « inclusion » (extraits ajoutés d'office)
SOUS_REQUETES = True        # correction 2 : sous-requêtes courtes sur l'acte et l'anesthésie
K_SOUS_REQUETE = 2          # extraits de classification retenus par sous-requête
MAX_SOUS_REQUETES = 3
# Une phrase de la question qui décrit l'acte ou l'anesthésie (texte normalisé : minuscules, sans accents)
# (« sous » seul est exclu : « sous apixaban » décrit le traitement, pas l'acte)
RE_PHRASE_ACTE = re.compile(r"\bpour une?\b|\bintervention\b|chirurg|anesthesi|rachi|peridural|\bblocs?\b|\balr\b|"
                            r"procedure|\bgeste\b|prothese|ectomie|otomie|plastie|scopie|biopsi|ponction|cure de|infiltration")

CONSIGNES = """Tu es un assistant d'aide à la lecture des recommandations formalisées d'experts (RFE) de la SFAR et du GIHP.
Tu réponds en français, à un médecin anesthésiste-réanimateur.

Règles :
1. Réponds UNIQUEMENT à partir des extraits fournis. N'utilise pas tes connaissances générales pour compléter.
2. Cite l'identifiant de chaque extrait utilisé entre crochets, par exemple [R3.3] ou [Q3-ARG-5].
3. Si les extraits ne permettent pas de répondre, ou seulement en partie, dis-le clairement et précise ce qui manque.
4. Respecte les conditions d'application : population, type d'anticoagulant, risque hémorragique de la procédure,
   fonction rénale, poids, exclusions (par exemple les cas complexes de MTEV). Si une information du cas clinique
   nécessaire pour choisir entre deux recommandations manque, signale-la au lieu de supposer.
5. La force des recommandations (GRADE 1+/2+/avis d'experts, accord) est une donnée informative : tu peux la mentionner,
   mais tu ne dois PAS t'en servir pour hiérarchiser, privilégier ou écarter une recommandation.
6. Les extraits « Annexe » bruts proviennent de tableaux mal convertis depuis le PDF : l'appartenance d'une procédure à une
   colonne (risque faible / élevé) peut y être erronée. Les extraits « Classification du risque hémorragique (ligne de
   tableau d'annexe) » ont été restructurés et vérifiés : appuie-toi sur eux en priorité.
7. Une intervention associe un acte et souvent un geste d'anesthésie (ALR) : chacun a sa propre classification. Le risque
   hémorragique qui détermine la gestion des anticoagulants est celui du geste le plus à risque des deux.
8. Donne les valeurs chiffrées prévues par les extraits (seuils, délais, doses) plutôt qu'une formulation générale.
9. Ta réponse est une aide à la lecture des recommandations, pas une décision médicale."""


# ---------------------------------------------------------------------------
# Appels à Ollama
# ---------------------------------------------------------------------------

def ollama(route, charge, flux=False):
    requete = urllib.request.Request(
        f"{OLLAMA}{route}",
        data=json.dumps(charge).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    rep = urllib.request.urlopen(requete, timeout=900)
    if not flux:
        with rep:
            return json.loads(rep.read())
    return rep


def vectoriser(texte, modele):
    return ollama("/api/embed", {"model": modele, "input": [texte]})["embeddings"][0]


def generer(prompt, afficher=True):
    rep = ollama("/api/chat", {
        "model": MODELE_LLM,
        "messages": [{"role": "system", "content": CONSIGNES}, {"role": "user", "content": prompt}],
        "stream": True,
        "options": {"num_ctx": CONTEXTE_LLM, "temperature": 0.2},
    }, flux=True)
    morceaux = []
    with rep:
        for ligne in rep:
            if not ligne.strip():
                continue
            msg = json.loads(ligne)
            txt = msg.get("message", {}).get("content", "")
            morceaux.append(txt)
            if afficher:
                print(txt, end="", flush=True)
            if msg.get("done"):
                break
    if afficher:
        print()
    return "".join(morceaux)


# ---------------------------------------------------------------------------
# Recherche
# ---------------------------------------------------------------------------

class Base:
    def __init__(self, chemin):
        if not chemin.exists():
            sys.exit(f"Base introuvable : {chemin}\nLancer d'abord 1_extraire_et_chunker.py puis 2_construire_base.py")
        self.con = duckdb.connect(str(chemin), read_only=True)
        infos = dict(self.con.execute("SELECT cle, valeur FROM infos").fetchall())
        self.modele = infos["modele_embedding"]
        self.dim = int(infos["dimension"])

    def _ligne(self, r):
        meta = json.loads(r[5])
        return {"id": r[0], "type": r[1], "question": r[2], "titre": r[3], "texte": r[4],
                "meta": meta, "score": r[6] if len(r) > 6 else None}

    def chercher(self, vecteur, k, filtre="", params=()):
        """Similarité cosinus pure : aucun poids lié au grade ou à l'accord."""
        sql = f"""
            SELECT id, type, question, titre, texte, meta,
                   array_cosine_similarity(embedding, ?::FLOAT[{self.dim}]) AS score
            FROM chunks {('WHERE ' + filtre) if filtre else ''}
            ORDER BY score DESC LIMIT {int(k)}"""
        return [self._ligne(r) for r in self.con.execute(sql, [vecteur, *params]).fetchall()]

    def lire(self, id_):
        r = self.con.execute("SELECT id, type, question, titre, texte, meta FROM chunks WHERE id = ?", [id_]).fetchone()
        return self._ligne(r) if r else None

    def liens(self, id_):
        return self.con.execute("SELECT cible, type, justification FROM liens WHERE source = ?", [id_]).fetchall()


def normaliser(texte):
    texte = texte.replace("’", "'").replace("œ", "oe").lower()
    return unicodedata.normalize("NFKD", texte).encode("ascii", "ignore").decode()


def lire_inclusions(chemin=INCLUSIONS):
    """Correction 1 : [(motif compilé, [cibles], justification)] depuis les lignes « inclusion » de corrections_manuelles.csv."""
    regles = []
    if not chemin.exists():
        return regles
    with chemin.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, delimiter=";"):
            if (row.get("categorie") or "").strip() != "inclusion":
                continue
            motif = (row.get("source") or "").strip()
            if not motif:
                continue
            cibles = [c.strip() for c in (row.get("cible") or "").split(",") if c.strip()]
            regles.append((re.compile(motif, re.S), cibles, (row.get("justification") or "").strip()))
    return regles


_INCLUSIONS = lire_inclusions()


def sous_requetes(question):
    """Correction 2 : une requête courte par phrase décrivant l'acte ou l'anesthésie
    (« ... pour une prothèse totale de genou », « ... sous rachianesthésie »)."""
    phrases = [p.strip() for p in re.split(r"(?<=[.?!])\s+|\n+", question) if p.strip()]
    # la phrase « Question : ... » et les antécédents ne décrivent pas l'acte prévu
    retenues = [p for p in phrases if RE_PHRASE_ACTE.search(normaliser(p))
                and not re.match(r"(question|ses antecedents|antecedents)\b", normaliser(p))]
    return retenues[:MAX_SOUS_REQUETES]


def contexte_pour(base, question, k=K):
    vecteur = vectoriser(question, base.modele)
    principaux = base.chercher(vecteur, k)
    for p in principaux:
        p["raison"] = f"recherche (similarité {p['score']:.3f})"
    meilleur = principaux[0]["score"]

    retenus = {p["id"]: p for p in principaux}
    ajouts = []
    nb_voir_aussi = 0

    def ajouter(id_, raison):
        if id_ in retenus:
            return False
        c = base.lire(id_)
        if c:
            c["raison"] = raison
            retenus[id_] = c
            ajouts.append(c)
            return True
        return False

    # Correction 1 : inclusion forcée selon les mots de la question (corrections_manuelles.csv)
    q_norm = normaliser(question)
    forces = []
    for motif, cibles, _justif in _INCLUSIONS:
        if motif.search(q_norm):
            for cible in cibles:
                if ajouter(cible, "inclusion forcée par un mot-clé de la question"):   # la justification n'est pas montrée au LLM
                    forces.append(retenus[cible])

    # Correction 2 : sous-requêtes ciblées sur l'acte et l'anesthésie, limitées aux fiches et annexes
    if SOUS_REQUETES:
        for phrase in sous_requetes(question):
            requete = f"Classification du risque hémorragique de la procédure : {phrase}"
            for r in base.chercher(vectoriser(requete, base.modele), K_SOUS_REQUETE, "type IN ('fiche', 'annexe')"):
                ajouter(r["id"], f"sous-requête sur « {phrase[:80]} » (similarité {r['score']:.3f})")

    # Liens de dépendance (deux niveaux : 10.6.1 -> 10.6 -> ...)
    a_traiter = list(principaux) + forces
    for _ in range(2):
        suivants = []
        for c in a_traiter:
            for cible, typ, justif in base.liens(c["id"]):
                if typ in ("condition", "exclusion", "definition"):
                    if ajouter(cible, f"lien « {typ} » depuis {c['id']} : {justif}"):
                        suivants.append(retenus[cible])
                elif typ == "voir_aussi" and nb_voir_aussi < MAX_VOIR_AUSSI and c in principaux:
                    if ajouter(cible, f"voir aussi, depuis {c['id']} : {justif}"):
                        nb_voir_aussi += 1
                elif typ == "renvoi" and cible.startswith("Q") and c in principaux:
                    num = int(cible[1:])
                    for r in base.chercher(vecteur, 2, "type = 'recommandation' AND question = ?", (num,)):
                        if r["score"] >= meilleur - MARGE_RENVOI:
                            ajouter(r["id"], f"renvoi de {c['id']} vers la question {num} : {justif}")
        a_traiter = suivants

    # Un argumentaire retrouvé seul : on rappelle la recommandation la plus proche de sa question
    for c in principaux:
        if c["type"] == "argumentaire":
            deja = any(r["type"] == "recommandation" and r["question"] == c["question"] for r in retenus.values())
            if not deja:
                r = base.chercher(vecteur, 1, "type = 'recommandation' AND question = ?", (c["question"],))
                if r:
                    ajouter(r[0]["id"], f"recommandation de la question {c['question']}, dont l'argumentaire {c['id']} a été retrouvé")

    return principaux, ajouts


def formater_passage(c):
    m = c["meta"]
    entete = f"[{c['id']}] {c['titre']}"
    if m.get("sous_titres"):
        entete += " > " + " > ".join(m["sous_titres"])
    lignes = [entete]
    if c["type"] == "recommandation":
        lignes.append(f"Recommandation {m['numero']} : {c['texte']}")
        for n in m.get("notes", []):
            lignes.append(f"Note : {n}")
        if m.get("grade"):
            lignes.append(f"(Information : force {m['grade']}, accord {m['accord']}. Donnée informative, à ne pas utiliser pour hiérarchiser.)")
    else:
        etiquette = {"argumentaire": "Argumentaire", "annexe": "Annexe (tableau converti, colonnes possiblement mélangées)",
                     "definition": "Définitions", "figure": "Figure", "introduction": "Introduction",
                     "fiche": "Classification du risque hémorragique (ligne de tableau d'annexe)"}[c["type"]]
        lignes.append(f"{etiquette} : {c['texte']}")
    lignes.append(f"(Pages {', '.join(map(str, m.get('pages', [])))} | Pourquoi cet extrait : {c['raison']})")
    return "\n".join(lignes)


def construire_prompt(question, principaux, ajouts):
    blocs = [formater_passage(c) for c in principaux + ajouts]
    return (
        "Extraits des recommandations :\n\n" + "\n\n---\n\n".join(blocs)
        + f"\n\n=====\n\nQuestion : {question}\n\n"
        "Réponds à partir des extraits ci-dessus, en citant leurs identifiants."
    )


def afficher_sources(principaux, ajouts):
    print("\nExtraits utilisés :")
    for c in principaux + ajouts:
        m = c["meta"]
        force = f" | {m['grade']}, accord {m['accord']}" if m.get("grade") else ""
        print(f"  [{c['id']}] {c['type']}, p. {', '.join(map(str, m.get('pages', [])))}{force} <- {c['raison']}")


def repondre(base, question, recherche_seule=False, montrer_prompt=False):
    principaux, ajouts = contexte_pour(base, question)
    if recherche_seule:
        for c in principaux + ajouts:
            print("\n" + formater_passage(c))
        return
    prompt = construire_prompt(question, principaux, ajouts)
    if montrer_prompt:
        print("\n========== PROMPT ==========\n" + prompt + "\n============================\n")
    print()
    generer(prompt)
    afficher_sources(principaux, ajouts)


def main():
    p = argparse.ArgumentParser(description="RAG local sur les RFE SFAR")
    p.add_argument("question", nargs="*")
    p.add_argument("--recherche", action="store_true", help="montrer les passages retrouvés, sans appeler le LLM")
    p.add_argument("--prompt", action="store_true", help="afficher le prompt envoyé au LLM")
    args = p.parse_args()

    base = Base(BASE)
    if args.question:
        repondre(base, " ".join(args.question), args.recherche, args.prompt)
        return
    print(f"RAG local - LLM {MODELE_LLM}, embedding {base.modele}. Ctrl+C pour quitter.")
    try:
        while True:
            q = input("\nQuestion > ").strip()
            if q:
                repondre(base, q, args.recherche, args.prompt)
    except (KeyboardInterrupt, EOFError):
        print()


if __name__ == "__main__":
    main()
