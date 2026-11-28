"""Rattacher une question à un acte du guide : catalogue des actes de la RFE, candidats, choix fermé par le LLM.

Le clinicien nomme l'acte avec ses mots (« rhizarthrose », « PTEI », « FOGD ») ; la RFE le range sous un libellé de
tableau. Plutôt que de faire réécrire la question librement par un LLM :
1. le catalogue liste toutes les lignes d'actes des tableaux de la RFE (spécialité, rubrique, acte), extrait
   automatiquement des pages de la RFE (data/rfe-3.1/pages_md) ;
2. les candidats sont les actes les plus proches de la question, par les mots, après développement des sigles et
   noms commerciaux par le lexique de C8 (474 sigles, 25 noms commerciaux) ;
3. le LLM choisit parmi ces candidats (liste fermée) : un acte, deux en cas d'hésitation, ou aucun. Il ne rédige rien,
   donc ne peut ni inventer un acte ni ajouter un élément clinique. Réponse illisible : repli sur le 1er candidat.
La recherche C8 se fait ensuite en mode ajout : passages de la question, puis ceux de l'acte choisi.

Le catalogue est une donnée tirée de la RFE : il reste en local (data/, non publié).
"""
from __future__ import annotations

import ast
import html
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
DATA = PROJECT / "data" / "rfe-3.1"
CATALOGUE = DATA / "catalogue_actes.jsonl"
N_CANDIDATS = 20

ENTETES = ("actes chirurgicaux", "acte chirurgical", "produit", "molécule", "posologie", "dose initiale")
MOLECULES = re.compile(r"^(c[ée]fazoline|c[ée]furoxime|c[ée]foxitine|clindamycine|vancomycine|teicoplanine|"
                       r"amoxicilline|gentamicine|m[ée]tronidazole|pas d.antibioprophylaxie|ciprofloxacine|"
                       r"ceftriaxone|aztr[ée]onam|tobramycine|fosfomycine|cotrimoxazole|\d+\s*(g|mg))", re.I)


# ----------------------------------------------------------------------------- catalogue

def plat(s: str) -> str:
    s = s.replace("’", "'").replace("œ", "oe").replace("Œ", "Oe").replace("æ", "ae")
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def texte_cellule(c: str) -> str:
    c = re.sub(r"<br\s*/?>", " ", c)
    c = html.unescape(re.sub(r"<[^>]+>", " ", c))
    c = re.sub(r"^[\s§o\-•]+", "", c)
    return re.sub(r"\s+", " ", c).strip()


def blocs_par_page(data: Path = DATA) -> dict[int, dict]:
    m = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    pages = {}
    for b in m["blocks"]:
        if b.get("role") != "work":
            continue
        try:
            orig = ast.literal_eval(b["original_pages"]) if isinstance(b["original_pages"], str) else b["original_pages"]
        except (ValueError, SyntaxError):
            continue
        ctx = str(b.get("context_ids") or "")
        pop = "pédiatrie" if "C_PED" in ctx else "adulte" if "C_ADULTE" in ctx else ""
        for p in orig:
            pages.setdefault(int(p), {"bloc": b["id"], "specialite": b["title"], "population": pop})
    return pages


def construire(data: Path = DATA, sortie: Path | None = CATALOGUE) -> list[dict]:
    """Une entrée par acte des tableaux de la RFE (et par encadré pleine largeur : allergie, note)."""
    pages = blocs_par_page(data)
    entrees = []
    for f in sorted((data / "pages_md").glob("page_*.md")):
        page = int(re.search(r"(\d+)", f.stem).group(1))
        bloc = pages.get(page)
        if not bloc:
            continue
        rubrique = ""
        for tr in re.findall(r"<tr>(.*?)</tr>", f.read_text(encoding="utf-8"), re.S):
            cellules = re.findall(r"<td([^>]*)>(.*?)</td>", tr, re.S)
            if not cellules:
                continue
            attrs, premiere = cellules[0]
            t = texte_cellule(premiere)
            span = re.search(r'colspan="(\d+)"', attrs)
            if len(cellules) == 1 and span and int(span.group(1)) >= 4:
                if len(t) <= 90:
                    rubrique = t                               # ligne de rubrique (sous-titre du tableau)
                else:                                          # encadré pleine largeur (allergie, note)
                    entrees.append({"id": f"p{page}-{len(entrees)}", "page": page, **bloc, "rubrique": rubrique,
                                    "acte": t, "type": "encadré"})
                continue
            if not t or len(t) < 4 or MOLECULES.match(t) or any(t.lower().startswith(e) for e in ENTETES):
                continue                                       # suite d'une ligne (molécule), ou en-tête
            for acte in (x.strip() for x in t.split("§")):    # une cellule peut lister plusieurs actes
                if len(acte) >= 4:
                    entrees.append({"id": f"p{page}-{len(entrees)}", "page": page, **bloc, "rubrique": rubrique,
                                    "acte": acte})
    if sortie:
        sortie.parent.mkdir(parents=True, exist_ok=True)
        sortie.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in entrees) + "\n", encoding="utf-8")
    return entrees


def texte_entree(e: dict) -> str:
    """Texte d'un acte pour la recherche : spécialité — rubrique — acte."""
    return " — ".join(x for x in (e["specialite"], e["rubrique"], e["acte"]) if x)


# Mots de la question qui ne désignent pas l'acte : retirés avant la recherche par mots des candidats.
GENERIQUES = set("""quelle quel quels quelles est sont pour une un des les le la de du d l en au aux chez avec sans
sous par sur dans patient patiente patients antibioprophylaxie antibioprophylaxique abp antibiotique antibiotiques
recommandation recommandations recommandee recommande recommandez faut il faire conduite tenir prise charge
droite droit gauche bilaterale programme programmee adulte quoi comment donner proposez
alr al ag anesthesie anesthesique locoregionale locale generale rachianesthesie peridurale sedation asa""".split())


def requete_actes(question: str) -> str:
    """Question développée par le lexique de C8, sans les mots génériques."""
    from rag_sfar.retrieval.medical_lexicon import expand_medical_query
    mots = plat(expand_medical_query(question)[0]).split()
    return " ".join(m for m in mots if m not in GENERIQUES and len(m) > 1)


class Catalogue:
    """Catalogue des actes, spécialités, et recherche des candidats par les mots (lexique de C8 inclus)."""

    def __init__(self, entrees: list[dict] | None = None):
        from rag_sfar.retrieval.bm25 import BM25Index
        if entrees is None:
            entrees = ([json.loads(l) for l in CATALOGUE.read_text(encoding="utf-8").splitlines() if l.strip()]
                       if CATALOGUE.exists() else construire())
        self.entrees = entrees
        self.textes = [texte_entree(e) for e in entrees]
        self.index = BM25Index().build(self.textes)
        self.specialites = list(dict.fromkeys((e["specialite"], e.get("population", "")) for e in entrees))

    def candidats(self, question: str, n: int = N_CANDIDATS) -> list[int]:
        q = requete_actes(question)
        return [i for i, _ in self.index.search(q, top_k=n)] if q else []

    def actes_de(self, specialites: list[tuple]) -> list[int]:
        return [i for i, e in enumerate(self.entrees) if (e["specialite"], e.get("population", "")) in specialites]


# ----------------------------------------------------------------------------- choix fermé par le LLM

SPECIALITE = """Tu aides à retrouver un acte dans la RFE SFAR Antibioprophylaxie V3.1, rangée par spécialité.
Lis la demande du clinicien. Décris en une phrase courte l'acte chirurgical ou interventionnel en jeu, avec des termes
chirurgicaux et anatomiques (par exemple « arthrose trapézo-métacarpienne : chirurgie de la main »), sans ajouter
d'élément clinique (âge, allergie, poids…). Puis choisis dans la liste la spécialité du guide qui contient cet acte
(deux au plus si tu hésites ; tiens compte de la population, adulte ou enfant). Si la demande ne décrit aucun acte,
liste vide. Réponds uniquement par un objet JSON :
{"acte": "phrase courte", "specialites": [numéros]}"""

CHOIX = """Tu aides à retrouver un acte dans la RFE SFAR Antibioprophylaxie V3.1.
Voici la demande d'un clinicien, puis une liste numérotée d'actes tirés des tableaux du guide (spécialité — rubrique —
acte). Indique quel acte de la liste correspond à l'acte chirurgical ou interventionnel décrit par le clinicien.
- Si un acte correspond clairement : statut "trouve" et son numéro.
- Si deux actes de la liste sont plausibles et que la demande ne permet pas de trancher : statut "ambigu" et les deux
  numéros.
- Si aucun acte de la liste ne correspond : statut "aucun".
Choisis uniquement dans la liste, n'invente rien. Réponds uniquement par un objet JSON :
{"statut": "trouve" | "ambigu" | "aucun", "choix": [numéros]}"""

MAX_LISTE = 130   # actes montrés au 2e appel (deux spécialités au plus + candidats par les mots)


@dataclass
class Rattachement:
    statut: str                                   # "trouve", "ambigu", "aucun" ou "repli" (1er candidat, sans LLM)
    actes: list[dict] = field(default_factory=list)
    candidats: list[dict] = field(default_factory=list)
    acte_decrit: str = ""                         # phrase du 1er appel (acte en termes chirurgicaux)
    specialites: list = field(default_factory=list)


def _json(texte: str) -> dict:
    m = re.search(r"\{.*\}", texte or "", re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except ValueError:
        return {}


_SANS_REFLEXION = {"chat_template_kwargs": {"enable_thinking": False}}
_REFLEXION_REFUSEE = False   # passé à True si le serveur refuse le paramètre (API Mistral : HTTP 422)


def _appeler(messages, client, modele, appel, max_tokens):
    """Appel court au LLM. Qwen 3 « réfléchit » d'abord en tokens cachés : on coupe cette réflexion quand le serveur
    l'accepte (passerelle LibreDataHub), sinon on réessaie sans le paramètre. Toute erreur rend une chaîne vide."""
    global _REFLEXION_REFUSEE
    try:
        if appel:
            return appel(messages)
        if client is None:
            return ""
        from sfar_rag.generation.rag import content_text
        kw = dict(model=modele, messages=messages, temperature=0.0, max_tokens=max_tokens)
        if not _REFLEXION_REFUSEE:
            try:
                r = client.chat.completions.create(**kw, extra_body=_SANS_REFLEXION)
                return content_text(r.choices[0].message)[0]
            except Exception as e:
                if not any(code in str(e) for code in ("400", "422")):
                    raise
                _REFLEXION_REFUSEE = True
        # réflexion non coupée : marge pour les tokens cachés de réflexion avant la réponse (comme la génération)
        r = client.chat.completions.create(**{**kw, "max_tokens": max(max_tokens, 4000)})
        return content_text(r.choices[0].message)[0]
    except Exception:
        return ""


def rattacher(catalogue: Catalogue, demande: str, client=None, modele: str = "", appel=None,
              echange: str | None = None) -> Rattachement:
    """Choix fermé en deux temps : (1) le LLM décrit l'acte en termes chirurgicaux et choisit la ou les spécialités du
    guide (liste fermée) ; (2) il choisit l'acte parmi ceux de ces spécialités, complétés par les candidats par les mots
    (question + phrase du 1er appel) sur tout le catalogue. Le LLM voit `echange` s'il est fourni (dialogue).
    `appel(messages) -> texte` permet d'injecter l'appel au LLM. Sans LLM ou réponses illisibles : repli sur le
    1er candidat par les mots."""
    texte_demande = echange or demande
    # 1. spécialité
    liste_s = "\n".join(f"{n}. {s}" + (f" ({p})" if p else "") for n, (s, p) in enumerate(catalogue.specialites, 1))
    d1 = _json(_appeler([{"role": "system", "content": SPECIALITE},
                         {"role": "user", "content": f"Demande du clinicien :\n{texte_demande}\n\n"
                                                     f"Spécialités du guide :\n{liste_s}"}], client, modele, appel, 1500))
    decrit = str(d1.get("acte") or "").strip()[:300]
    nums = [int(c) for c in d1.get("specialites") or [] if str(c).isdigit() and 1 <= int(c) <= len(catalogue.specialites)]
    specs = [catalogue.specialites[c - 1] for c in dict.fromkeys(nums)][:2]
    # 2. liste : actes des spécialités choisies + candidats par les mots (question, puis phrase du 1er appel)
    par_mots = list(dict.fromkeys(catalogue.candidats(demande, 10) + (catalogue.candidats(decrit, 10) if decrit else [])))
    idx = list(dict.fromkeys(catalogue.actes_de(specs) + par_mots))[:MAX_LISTE]
    cands = [catalogue.entrees[i] for i in idx]
    if not cands:
        return Rattachement("aucun", acte_decrit=decrit, specialites=specs)
    liste = "\n".join(f"{n}. {catalogue.textes[i]}" for n, i in enumerate(idx, 1))
    d2 = _json(_appeler([{"role": "system", "content": CHOIX},
                         {"role": "user", "content": f"Demande du clinicien :\n{texte_demande}\n\n"
                                                     f"Actes du guide :\n{liste}"}], client, modele, appel, 1500))
    statut = d2.get("statut")
    choix = [int(c) for c in d2.get("choix") or [] if str(c).isdigit() and 1 <= int(c) <= len(cands)]
    extra = {"acte_decrit": decrit, "specialites": specs}
    if statut == "aucun":
        return Rattachement("aucun", [], cands, **extra)
    if statut in ("trouve", "ambigu") and choix:
        retenus = [cands[c - 1] for c in dict.fromkeys(choix)][:2]
        if statut == "ambigu" and len(retenus) < 2:
            statut = "trouve"
        return Rattachement(statut, retenus, cands, **extra)
    repli = [catalogue.entrees[i] for i in par_mots[:1]]
    return Rattachement("repli", repli, cands, **extra)     # pas de LLM, ou réponses illisibles


class RechercheAvecActe:
    """Enveloppe d'un retriever pour les évaluations (option `recherche: {rattachement: true}`) : la question est
    rattachée à un acte du guide, puis la recherche porte sur la question et sur l'acte (mode ajout, sans doublon).
    Sur un jeu de questions en un seul message, une hésitation entre deux actes garde les deux. Chaque rattachement est
    enregistré dans `journal` (jsonl)."""

    def __init__(self, inner, client, modele: str, journal: Path | None = None):
        from threading import Lock
        self.inner, self.client, self.modele, self.journal = inner, client, modele, journal
        self.exp = getattr(inner, "exp", None)
        self.method = getattr(inner, "method", None)
        self.catalogue, self._lock, self._cache = Catalogue(), Lock(), {}

    def search(self, query, k: int = 8, **kw):
        if query not in self._cache:
            r = rattacher(self.catalogue, query, self.client, self.modele)
            self._cache[query] = r
            if self.journal:
                with self._lock, self.journal.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"question": query, "statut": r.statut, "acte_decrit": r.acte_decrit,
                                        "specialites": [s for s, _ in r.specialites],
                                        "actes": [texte_entree(a) for a in r.actes]}, ensure_ascii=False) + "\n")
        r = self._cache[query]
        vus, out = set(), []
        for q in [query] + [texte_entree(a) for a in r.actes]:
            for d in self.inner.search(q, k=k, **kw):
                cid = getattr(d, "chunk_id", id(d))
                if cid not in vus:
                    vus.add(cid)
                    out.append(d)
        return out
