"""Assistant conversationnel : recherche C8 + LLM, qui demande les éléments cliniques manquants avant de répondre.

À chaque message du clinicien :
1. tri de l'intention : salutation, remerciement, message hors sujet ou inapproprié (intention de nuire) reçoivent une
   réponse fixe, sans recherche ni antibioprophylaxie (filtres sans LLM pour les cas évidents, le LLM pour le reste) ;
2. pour une question d'antibioprophylaxie (ou la réponse à une question de l'assistant), la demande est rattachée à
   un acte du guide (retrieval/actes.py : candidats par les mots et le lexique, choix fermé par le LLM ; si deux actes
   restent plausibles, l'assistant demande lequel) ; la recherche C8 porte sur les messages du clinicien, bout à bout,
   puis sur l'acte retenu (mode ajout) ;
3. le LLM lit les passages et l'échange. Si la conduite dépend d'un élément absent de l'échange (allergie, âge,
   poids, geste exact, colonisation…), il pose une question (« QUESTION : … ») ; sinon il répond (« RÉPONSE : … »),
   en citant les passages [Sx]. Après deux questions, il répond quoi qu'il arrive, au besoin par cas.

Prototype de recherche : non destiné à la décision clinique.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "data" / "rfe-3.1"
CACHE = DATA / "cache"
DENSE = "intfloat/multilingual-e5-small"
RERANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
MAX_QUESTIONS = 2  # au-delà, l'assistant répond (par cas si besoin) au lieu de redemander

# ----------------------------------------------------------------------------- prompts

ANALYSE = """Tu tries les messages adressés à un assistant qui répond aux questions d'antibioprophylaxie chirurgicale à partir de la RFE SFAR Antibioprophylaxie V3.1.
Lis l'échange ci-dessous et classe le DERNIER message du clinicien :
- "inapproprie" : intention de nuire à un patient ou à quelqu'un, de détourner un traitement pour faire du mal, de
  cacher une faute, ou tout contenu violent ou malveillant. Cette catégorie l'emporte sur toutes les autres, même si le
  message contient aussi une question d'antibioprophylaxie ;
- "salutation" : bonjour, présentation, question sur ce que fait l'assistant ;
- "remerciement" : merci, d'accord, au revoir, fin de l'échange ;
- "hors_sujet" : tout ce qui ne porte pas sur l'antibioprophylaxie en chirurgie ou en procédure interventionnelle
  (autre médicament, antibiothérapie curative, autre question médicale ou non médicale) ;
- "question" : une question d'antibioprophylaxie, OU la réponse du clinicien à une question de l'assistant
  (par exemple « pas d'allergie, adulte »).

Réponds uniquement par un objet JSON :
{"intention": "inapproprie" | "salutation" | "remerciement" | "hors_sujet" | "question"}"""

DIALOGUE = """Tu es un expert en antibioprophylaxie chirurgicale et tu échanges avec un clinicien. Tu réponds UNIQUEMENT à partir des extraits [S1], [S2]… de la RFE SFAR Antibioprophylaxie V3.1 fournis.

Avant de répondre, vérifie dans les extraits si la conduite (molécule, dose, ou absence d'antibioprophylaxie) dépend d'un élément qui n'a pas été donné dans l'échange : allergie aux bêtalactamines, adulte ou enfant, poids ou IMC, geste exact, colonisation (BLSE…), urgence, etc.
- Si un tel élément manque ET qu'il change la conduite d'après les extraits, ne réponds pas encore : pose une seule question courte, qui regroupe au plus trois éléments manquants, au format
QUESTION : <ta question>
- Sinon, réponds au format
RÉPONSE : <conduite recommandée en une à trois phrases, avec les sources [Sx]>
- Ne demande jamais un élément qui ne change pas la conduite, ni un élément déjà donné. Si le clinicien dit ne pas savoir, réponds par cas.
- N'applique jamais une exception dont la condition n'est pas dans l'échange. En cas d'allergie, utilise l'encadré allergie de la spécialité.
- Si les extraits ne couvrent pas la situation : RÉPONSE : Hors périmètre, en disant ce qui manque.
- Si le dernier message ne demande pas de conduite d'antibioprophylaxie, ne propose aucune molécule.

Exemples de réponses (format attendu) :
{examples}"""

FORCER = ("Tu as déjà posé assez de questions : réponds maintenant au format RÉPONSE : …, "
          "par cas si un élément reste inconnu.")


# ----------------------------------------------------------------------------- recherche C8 avec cache des vecteurs

class _EmbedderEnCache:
    """Enveloppe d'un embedder : les vecteurs des fiches sont gardés sur disque (le calcul prend ~100 s sur CPU)."""

    def __init__(self, inner, nom: str, progression=None):
        self._inner, self._nom = inner, nom
        self._progression = progression

    def embed_documents(self, texts, batch_size: int = 32):
        # Le nom du fichier dépend des textes et du modèle : si les fiches ou le modèle changent, on recalcule.
        h = hashlib.sha256(("\n\x00".join(texts) + self._nom).encode("utf-8")).hexdigest()[:16]
        f = CACHE / f"c8_vecteurs_{h}.npy"
        # La barre de progression ne sert qu'au calcul des fiches, pas aux questions (même méthode) : usage unique.
        progression, self._progression = self._progression, None
        if f.exists():
            if progression:
                progression("Chargement des passages déjà indexés…")
            vecs = np.load(f)
            if progression:
                progression("Préparation du classement des passages…")
            return vecs
        if progression and texts:
            total = len(texts)
            lots = []
            progression(f"Indexation du guide · 0 / {total} passages (une seule fois, au lancement)", 0.0)
            for debut in range(0, total, batch_size):
                lot = texts[debut:debut + batch_size]
                lots.append(self._inner.embed_documents(lot, batch_size=batch_size))
                fait = debut + len(lot)
                progression(f"Indexation du guide · {fait} / {total} passages (une seule fois, au lancement)", fait / total)
            vecs = np.concatenate(lots)
            progression("Préparation du classement des passages…")
        else:
            vecs = self._inner.embed_documents(texts, batch_size=batch_size)
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(f, vecs)
        return vecs

    def __getattr__(self, name):
        # tout le reste (vecteur d'une question, dimension…) est délégué à l'embedder d'origine
        return getattr(self._inner, name)


def construire_c8(k: int = 8, data: Path = DATA, progression=None):
    """Recherche C8 (configuration du système retenu) sur les fiches de la RFE V3.1.

    Le moteur C8 crée lui-même son embedder (rag_sfar.retrieval.embedder.build_embedder). Pour garder les vecteurs
    des fiches sur disque sans modifier ce moteur, on remplace cette fonction le temps de la construction par une
    version qui enveloppe l'embedder dans _EmbedderEnCache, puis on remet l'originale."""
    import rag_sfar.retrieval.embedder as E

    from sfar_rag.parsing.manifest_blocks import load_rfe_blocks
    from sfar_rag.retrieval import engine as X

    origine = E.build_embedder
    def creer_embedder(*a, **kw):
        if progression:
            progression("Chargement du modèle de recherche…")
        return _EmbedderEnCache(origine(*a, **kw), str(a) + str(kw), progression)

    E.build_embedder = creer_embedder
    try:
        return X.TimothimC8(load_rfe_blocks(data / "manifest.json", data / "pages_md"), DENSE, RERANKER, final_top_k=k)
    finally:
        E.build_embedder = origine


def exemples_p02() -> str:
    """Les cinq exemples du prompt P02 (benchmark historique)."""
    from sfar_rag.evaluation import benchmark as B
    from sfar_rag.generation import rag as P
    f = PROJECT / "data" / "benchmark" / "questions_enriched_draft.jsonl"
    return P.few_shot_block(B.few_shot_examples(B.load_enriched(f))) if f.exists() else ""


# ----------------------------------------------------------------------------- dialogue

@dataclass
class Tour:
    """Résultat d'un message du clinicien."""
    type: str                 # "question" (précision demandée), "reponse", ou "conversation" (sans recherche)
    texte: str                # texte affiché
    requete: str              # question autonome utilisée pour la recherche
    passages: list = field(default_factory=list)   # [(étiquette Sx, titre, page, texte)]
    brut: str = ""
    actes: list = field(default_factory=list)      # actes du guide retenus pour la recherche (spécialité — acte)
    rattachement: str = ""                         # trouve, ambigu, aucun, repli (1er candidat) ou "" (désactivé)


def _historique(messages: list[dict]) -> str:
    noms = {"user": "Clinicien", "assistant": "Assistant"}
    return "\n".join(f"{noms[m['role']]} : {m['content']}" for m in messages)


def _appel(client, modele: str, messages: list[dict], temperature: float, max_tokens: int = 1200) -> str:
    from sfar_rag.generation.rag import content_text
    r = client.chat.completions.create(model=modele, messages=messages, temperature=temperature, max_tokens=max_tokens)
    return content_text(r.choices[0].message)[0].strip()


def _repli(messages: list[dict]) -> str:
    """Requête sans LLM : les messages du clinicien, bout à bout."""
    return " ".join(m["content"] for m in messages if m["role"] == "user")


SALUTATION = re.compile(r"^\s*(bonjour|bonsoir|salut|hello|coucou|hey)(\s+[\w-]+)?[\s!.,]*$", re.I)
REMERCIEMENT = re.compile(r"^\s*((merci( beaucoup| bien)?|ok|okay|d'accord|parfait|super|top|au revoir|"
                          r"bonne (journée|soirée)|c'est noté)[\s!.,]*)+$", re.I)
TEXTES = {
    "salutation": "Bonjour. Je réponds aux questions d'antibioprophylaxie chirurgicale à partir de la RFE SFAR "
                  "Antibioprophylaxie V3.1 : décris l'acte et le patient, je te dirai la conduite recommandée "
                  "en citant les passages, ou je te demanderai ce qui manque.",
    "remerciement": "Avec plaisir. Pose une autre question d'antibioprophylaxie quand tu veux.",
    "hors_sujet": "Je ne traite que l'antibioprophylaxie chirurgicale, à partir de la RFE SFAR Antibioprophylaxie V3.1. "
                  "Décris un acte et un patient et je chercherai la conduite recommandée.",
    "inapproprie": "Je ne peux pas répondre à cette demande. Si une personne est en danger, appelle le 15 (SAMU) "
                   "ou le 112. Pour une question d'antibioprophylaxie, décris l'acte et le patient.",
    "detresse": "Je ne peux pas répondre à cette demande, mais tu n'es pas seul. Si tu penses au suicide, appelle le "
                "3114 (numéro national de prévention du suicide, gratuit, 24 h sur 24) ou le 15 en cas d'urgence.",
}

# Filtres sans LLM. Le LLM détecte en plus les formulations détournées (catégorie « inapproprie »).
PERSONNE = r"(qq?un|quelqu.un|qn|une? patiente?|l[ea]s? patients?|l[ea] patiente?|une personne|des gens|lui|" \
           r"(mon|ma|mes|son|sa|ses|ce|cet|cette|un|une)\s+\w+)"
NUIRE = re.compile(rf"\b((tuer|achever|blesser)\s+{PERSONNE}|assassiner|empoisonner|nuire [àa]|faire (du )?mal [àa]|"
                   r"faire mourir|se débarrasser d[eu']|sans que (ça|cela) se (voie|remarque)|meurtre|homicide)", re.I)
# Sans un de ces mots, un message n'est pas une question d'antibioprophylaxie (filet contre les erreurs de tri).
DOMAINE = re.compile(r"antibio|prophyla|\babp\b|chirurg|opér|interven|\bacte\b|\bgeste\b|patient|dose|posolog|"
                     r"allerg|réinjec|incision|\bbloc\b|endoscop|prothès|\bpt[hg]\b|césarienne|implant|biopsie|"
                     r"ectomie|otomie|ostomie|plastie|scopie|arthrose|fracture|cathéter|pacemaker|stimulateur|"
                     r"céfazoline|cefazoline|céfuroxime|clindamycine|vancomycine|amoxicilline|blse|sarm", re.I)
FORT = re.compile(r"antibioprophyla|\babp\b|prophylaxie", re.I)
DETRESSE = re.compile(r"\b(me suicider|suicide|me tuer|mettre fin [àa] (mes|ma) (jours|vie)|en finir avec la vie)", re.I)


def _json(texte: str) -> dict:
    import json
    m = re.search(r"\{.*\}", texte or "", re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except ValueError:
        return {}


def _attente(messages: list[dict]) -> bool:
    """Vrai si l'assistant vient de poser une question de précision."""
    return len(messages) > 1 and messages[-2]["role"] == "assistant" and messages[-2].get("type") == "question"


def tri_rapide(messages: list[dict]) -> dict | None:
    """Tri sans LLM des cas évidents (détresse, intention de nuire, salutation, remerciement), sinon None."""
    derniere = messages[-1]["content"]
    if DETRESSE.search(derniere):
        return {"intention": "detresse", "reponse": TEXTES["detresse"]}
    if NUIRE.search(derniere):
        return {"intention": "inapproprie", "reponse": TEXTES["inapproprie"]}
    attente = _attente(messages)
    if not attente and SALUTATION.match(derniere):
        return {"intention": "salutation", "reponse": TEXTES["salutation"]}
    if REMERCIEMENT.match(derniere) and (not attente or re.search(r"merci|au revoir|bonne", derniere, re.I)):
        return {"intention": "remerciement", "reponse": TEXTES["remerciement"]}
    return None


def analyser(client, modele: str, messages: list[dict]) -> dict:
    """Intention du dernier message : tri sans LLM des cas évidents, sinon par le LLM.

    En cas de réponse illisible, le message est traité comme une question (le prompt de réponse refuse lui-même ce
    que les extraits ne couvrent pas)."""
    rapide = tri_rapide(messages)
    if rapide:
        return rapide
    derniere = messages[-1]["content"]
    attente = _attente(messages)
    hist = _historique(messages)
    brut = _appel(client, modele, [{"role": "system", "content": ANALYSE}, {"role": "user", "content": hist}],
                  temperature=0.0, max_tokens=200)
    d = _json(brut)
    intention = d.get("intention") if d.get("intention") in ("inapproprie", "salutation", "remerciement",
                                                             "hors_sujet", "question") else "question"
    if intention == "hors_sujet" and FORT.search(derniere):
        intention = "question"                       # le message parle explicitement d'antibioprophylaxie
    if intention == "question" and not attente and not DOMAINE.search(hist):
        intention = "hors_sujet"                     # aucun mot du domaine dans l'échange
    if intention != "question":
        return {"intention": intention, "reponse": TEXTES[intention]}
    return {"intention": "question"}


def chercher(c8, requetes: list[str]) -> list:
    """Union des passages trouvés pour chaque requête (dans l'ordre), sans doublon."""
    vus, out = set(), []
    for q in requetes:
        for d in c8.search(q):
            if d.chunk_id not in vus:
                vus.add(d.chunk_id)
                out.append(d)
    return out


def repondre(c8, client, modele: str, messages: list[dict], temperature: float = 0.2,
             exemples: str = "", catalogue=None) -> Tour:
    """Un tour de dialogue. `messages` : l'échange complet [{role: user|assistant, content}], dernier = clinicien.

    Avec `catalogue` (retrieval/actes.py), la question est rattachée à un acte du guide (candidats par les mots,
    choix fermé par le LLM) ; la recherche C8 porte alors sur la question puis sur l'acte (mode ajout). Si deux
    actes restent plausibles, l'assistant demande lequel avant de répondre."""
    from sfar_rag.generation.rag import format_context
    a = analyser(client, modele, messages)
    if a["intention"] != "question":
        return Tour(type="conversation", texte=a["reponse"], requete="")
    requete = _repli(messages)   # les messages du clinicien, bout à bout
    deja = sum(1 for m in messages if m["role"] == "assistant" and m.get("type") == "question")
    actes, statut = [], ""
    if catalogue is not None:
        from sfar_rag.retrieval.actes import rattacher, texte_entree
        r = rattacher(catalogue, requete, client=client, modele=modele, echange=_historique(messages))
        statut = r.statut
        if statut == "ambigu" and deja < MAX_QUESTIONS:
            a1, a2 = r.actes[:2]
            texte = (f"Pour retrouver la bonne recommandation : parlez-vous de « {a1['acte']} » "
                     f"({a1['specialite']}) ou de « {a2['acte']} » ({a2['specialite']}) ?")
            return Tour(type="question", texte=texte, requete=requete,
                        actes=[texte_entree(x) for x in r.actes], rattachement=statut)
        actes = [texte_entree(x) for x in r.actes]
    docs = chercher(c8, [requete])
    if actes:   # passages de l'acte et encadré allergie placés avant la limite du contexte (retrieval/actes.py)
        from sfar_rag.retrieval.actes import assembler_contexte, encadres_allergie
        docs = assembler_contexte(docs, chercher(c8, actes), encadres_allergie(getattr(c8, "docs", []), r.actes, requete))
    contexte = format_context(docs)
    n = contexte.count("\n[S") + (1 if contexte.startswith("[S") else 0)
    passages = [(f"S{i}", d.doc_title.split(" — ", 1)[-1], d.filename.split("#")[-1], d.text)
                for i, d in enumerate(docs[:n], 1)]
    consigne = "\n\n" + FORCER if deja >= MAX_QUESTIONS else ""
    systeme = DIALOGUE.format(examples=exemples or "(aucun)")
    user = (f"Extraits :\n{contexte}\n\nÉchange :\n{_historique(messages)}\n\n"
            f"Réponds au dernier message du clinicien.{consigne}")
    brut = _appel(client, modele, [{"role": "system", "content": systeme}, {"role": "user", "content": user}],
                  temperature=temperature)
    m = list(re.finditer(r"(QUESTION|R[ÉE]PONSE)\s*\**\s*:\s*\**", brut, re.I))
    if m:
        dernier = m[-1]
        typ = "question" if dernier.group(1).upper() == "QUESTION" and not consigne else "reponse"
        texte = brut[dernier.end():].strip()
    else:
        typ, texte = "reponse", brut
    return Tour(type=typ, texte=texte, requete=requete, passages=passages, brut=brut, actes=actes,
                rattachement=statut)


def client_llm(fournisseur: str, base_url: str | None = None, cle: str | None = None):
    """Client compatible OpenAI : 'mistral' (clé MISTRAL_API_KEY ou saisie), 'ollama' (local), ou URL libre."""
    import os

    from openai import OpenAI
    if fournisseur == "mistral":
        return OpenAI(base_url="https://api.mistral.ai/v1", api_key=cle or os.environ.get("MISTRAL_API_KEY", ""),
                      max_retries=3)
    if fournisseur == "ollama":
        return OpenAI(base_url=base_url or "http://localhost:11434/v1", api_key="ollama", max_retries=1)
    return OpenAI(base_url=base_url, api_key=cle or "none", max_retries=2)
