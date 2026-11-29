"""Comparaison des méthodes RAG sur la RFE SFAR Antibioprophylaxie V3.1 (Datathon SFAR 2026, groupe 2).

Lancer depuis la racine du dépôt :
    streamlit run app/streamlit_app.py

Deux modes :
- public : lit app/donnees_publiques.json (chiffres agrégés seulement) ;
- local : si results/ et data/ sont présents (dans ce dépôt, ou dans le dossier indiqué par SFAR_RACINE), les chiffres
  sont recalculés et un onglet permet de parcourir chaque question, la réponse de chaque méthode et les passages
  retrouvés. Ce contenu est réservé au datathon : il n'est jamais publié.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI))
import donnees as D  # noqa: E402
import graphiques as G  # noqa: E402
import onglet_chat  # noqa: E402
import interface  # noqa: E402

def racine_resultats() -> Path:
    if os.environ.get("SFAR_RACINE"):
        return Path(os.environ["SFAR_RACINE"]).expanduser().resolve()
    depot = ICI.parent
    if not (depot / "results" / D.BENCH200[0][0]).is_dir():
        voisin = depot.parent / "rag-sfar-abp-Datathon"
        if st.get_option("server.address") in {"127.0.0.1", "localhost", "::1"} and (voisin / "results" / D.BENCH200[0][0]).is_dir():
            return voisin
    return depot


RACINE = racine_resultats()
LOCAL = (RACINE / "results" / D.BENCH200[0][0]).is_dir()

st.set_page_config(page_title="RAG SFAR · comparaison des méthodes", page_icon="💊", layout="wide")


@st.cache_data(show_spinner="Calcul des résultats…")
def charger_agregats(racine: str, local: bool) -> dict:
    if local:
        return D.agreger(Path(racine))
    return json.loads((ICI / "donnees_publiques.json").read_text(encoding="utf-8"))


A = charger_agregats(str(RACINE), LOCAL)
L = A["libelles"]


def pct(x) -> str:
    return "—" if x is None or pd.isna(x) else f"{x:.0%}".replace("%", " %")


def tableau(df: pd.DataFrame, colonnes: dict, pourcent: list | None = None, hauteur: int | None = None) -> None:
    d = df[list(colonnes)].copy()
    for c in pourcent or []:
        d[c] = d[c].astype(float) * 100
    cfg = {c: st.column_config.NumberColumn(lab, format="%.0f %%") if c in (pourcent or []) else lab
           for c, lab in colonnes.items()}
    st.dataframe(d, column_config=cfg, hide_index=True, width="stretch", height=hauteur or "auto")


def montrer(ch) -> None:
    """Affiche un graphique Altair à sa hauteur propre, avec son propre style (sans le thème Streamlit)."""
    h = ch.to_dict().get("height")
    st.altair_chart(ch, width="stretch", height=(h + 90) if isinstance(h, int) else "content", theme=None)


# ----------------------------------------------------------------------------- en-tête et glossaire

interface.appliquer_style()

LIENS = {
    "rag": "https://fr.wikipedia.org/wiki/G%C3%A9n%C3%A9ration_augment%C3%A9e_de_r%C3%A9cup%C3%A9ration",
    "bm25": "https://fr.wikipedia.org/wiki/Okapi_BM25",
    "plongements": "https://fr.wikipedia.org/wiki/Plongement_lexical",
    "e5": "https://huggingface.co/intfloat/multilingual-e5-small",
    "rrf": "https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf",
    "dbsf": "https://qdrant.tech/documentation/concepts/hybrid-queries/",
    "cross": "https://www.sbert.net/docs/cross_encoder/usage/usage.html",
    "crag": "https://arxiv.org/abs/2401.15884",
    "milieu": "https://arxiv.org/abs/2307.03172",
    "pymupdf": "https://pymupdf.readthedocs.io/",
    "docling": "https://github.com/docling-project/docling",
    "moteur": "https://github.com/timothim/sfar-rag-datathon",
    "echelle": "https://github.com/timothim/sfar-rag-datathon/blob/88df9aff533bca36bd27ac3edcb9d5d8ac2592b2/"
               "src/rag_sfar/evaluation/ablation.py",
    "arbre": "https://github.com/SamuelAnsel/datathon-sfar-rag",
    "juge": "https://github.com/Chichou118/AlpaRagSfar",
}

def guide() -> None:
    st.subheader("De la question de consultation au passage du guide")
    st.markdown("La RFE SFAR–SPILF présente ses recommandations en tableaux. "
                "L’assistant cherche les lignes qui correspondent à l’intervention, puis rédige une réponse "
                "à partir des passages retrouvés. Voici comment lire cet échange.")
    st.html("""
        <section class="doc-cas" aria-label="Exemple fictif de consultation">
            <span>Exemple fictif · Consultation préopératoire</span>
            <p>« Une patiente adulte doit être opérée d’une rhizarthrose. Que dit le guide pour ce geste ? »</p>
        </section>
    """)
    with st.container(key="parcours_clinique"):
        question, recherche, lecture = st.columns(3)
        for col, icone, titre, texte in [
            (question, "edit_note", "Décrire le geste",
             "La rhizarthrose désigne la pathologie. Préciser l’intervention prévue aide à identifier la ligne pertinente du tableau."),
            (recherche, "manage_search", "Retrouver la rubrique",
             "Le guide peut employer un intitulé plus large, comme « chirurgie de la main ». Si les mots diffèrent, la recherche peut manquer le passage utile."),
            (lecture, "menu_book", "Relire la source",
             "Dans « Passages du guide », vérifier l’acte, la population et les notes qui accompagnent la ligne. Une abstention laisse la question ouverte."),
        ]:
            with col.container(border=True):
                st.markdown(f":material/{icone}: **{titre}**")
                st.write(texte)
    st.link_button("Consulter la RFE sur le site de la SFAR", onglet_chat.GUIDE, icon=":material/menu_book:")

    st.subheader("Que mesurent les résultats ?")
    bench = ligne(A["bench200"], "timothim_c8")
    if bench and bench.get("n"):
        st.markdown(f"**{pct(bench['stricte'])} de réussite stricte** sur les **{bench['n']} réponses jugées** "
                    "pour la méthode C8 dans le benchmark de développement. Un modèle évaluateur vérifie que "
                    "la réponse est exacte, complète, adaptée à la question et sans erreur critique. "
                    "Ce score décrit la configuration testée. La fiabilité du chat en consultation reste à évaluer.")

    cas = ligne(A["obs30"], "timothim_c8")
    if cas and cas.get("n"):
        st.markdown(f"**Sur les {cas['n']} cas cliniques**, l’équipe compare directement la décision à la réponse attendue. "
                    "Chaque repère représente un cas.")
        groupes = [("correct", "Décisions justes"), ("abstention", "Abstentions"), ("incorrect", "Décisions erronées")]
        cellules = "".join(
            f'<div class="doc-verdict doc-{cle}"><strong>{cas[cle]} · {libelle}</strong>'
            + '<div aria-hidden="true">' + '<i></i>' * cas[cle] + '</div></div>'
            for cle, libelle in groupes
        )
        st.html(f'<div class="doc-verdicts">{cellules}</div>')
        st.caption("Une abstention signifie que le système ne tranche pas. Elle ne constitue pas une recommandation de s’abstenir d’antibioprophylaxie.")

    st.subheader("Pour approfondir la méthode")
    with st.expander("Le système retenu, étape par étape", expanded=False):
        st.markdown(
            f"1. **Lecture du PDF** avec [PyMuPDF]({LIENS['pymupdf']}), qui reconstruit les tableaux. "
            f"Comparé à [Docling]({LIENS['docling']}) (OCR) et à pdftotext.\n"
            "2. **Découpage en fiches** : une fiche par ligne de tableau, avec les en-têtes de colonnes et "
            "l'encadré « allergie » de la spécialité, pour que chaque fiche se lise seule.\n"
            "3. **Recherche** des fiches utiles avec la méthode **C8** (détail ci-dessous).\n"
            "4. **Réponse** du LLM Qwen 3.8-27B avec le prompt **P02**, à partir des passages retrouvés "
            "(12 000 caractères au plus).")

    with st.expander("Les méthodes de recherche C0 à C10"):
        st.markdown(
            f"Une série de configurations du [moteur de recherche]({LIENS['moteur']}) développé par un membre de "
            f"l'équipe ([définition exacte]({LIENS['echelle']})). Chaque étape ajoute une brique à la précédente :\n\n"
            f"- **C0** : recherche par mots ([BM25]({LIENS['bm25']})) sur des blocs de taille fixe.\n"
            f"- **C1** : recherche par sens ([plongements]({LIENS['plongements']}), modèle [e5-small]({LIENS['e5']})) "
            "à la place des mots.\n"
            "- **C2** : découpage par titres, références bibliographiques exclues.\n"
            "- **C3** : découpage adapté aux tableaux (une fiche par ligne) et lexique médical (synonymes, "
            "abréviations).\n"
            f"- **C4, C5** : par sens, puis mots et sens combinés (fusion [RRF]({LIENS['rrf']})).\n"
            "- **C6** : la question est analysée (population, spécialité) et les passages correspondants sont "
            "favorisés.\n"
            f"- **C7** : un second modèle ([cross-encoder]({LIENS['cross']})) reclasse les meilleurs candidats ; "
            "on ajoute les passages voisins et les encadrés de la section.\n"
            "- **C8** : voir ci-dessous.\n"
            "- **C9** : version simplifiée (mots, sens et reclassement seulement), pour mesurer l'apport des "
            "briques avancées.\n"
            "- **C10** : part de C9 et élargit le contexte, voir ci-dessous.")

    with st.expander("C8, la méthode retenue"):
        st.markdown(
            "C8 reprend tout C7 et ajoute quatre briques :\n\n"
            "- une troisième recherche par fragments de mots, robuste aux fautes de frappe et aux abréviations "
            "des cliniciens ;\n"
            f"- une fusion des trois recherches fondée sur la distribution des scores ([DBSF]({LIENS['dbsf']})) ;\n"
            f"- un contrôle de couverture inspiré de [CRAG]({LIENS['crag']}) : si un élément clinique de la "
            "question (allergie, obésité, pédiatrie, portage de BLSE…) n'est couvert par aucun passage, une "
            "recherche ciblée est relancée. Ces règles ont été relues par une clinicienne de l'équipe ;\n"
            "- un ordre des passages en U : les meilleurs au début et à la fin du contexte, parce que les LLM "
            f"lisent moins bien le milieu ([Lost in the middle]({LIENS['milieu']})).\n\n"
            "C'est la meilleure méthode de bout en bout : 83 % de réussite stricte dans la comparaison des "
            "composants, 89 % sur le benchmark de développement. Son point faible : quand le clinicien n'emploie pas les "
            "mots du guide (« rhizarthrose » pour « chirurgie de la main »), l'acte n'est pas retrouvé et le "
            "système s'abstient.")

    with st.expander("C10, testée et non retenue"):
        st.markdown(
            "C10 part de C9 et donne plus de contexte au LLM : 16 passages au lieu de 8, le tableau entier dont "
            "vient une ligne, et les notes de bas de tableau. Dans nos essais, elle est combinée au contrôle de "
            "couverture CRAG.\n\n"
            "Elle fait aussi bien que C8 sur les verdicts disponibles de chaque méthode (171 réussites sur 193 pour chacune) et gagne un seul cas sur les 30 cas "
            "simulés, pour un contexte trois fois plus long. Elle n'a pas été retenue.")

    with st.expander("Rattacher la question à un acte du guide (assistant)"):
        st.markdown(
            "Après notre présentation au datathon, une proposition nous a été faite : retrouver d'abord l'acte dans "
            "la RFE, car le clinicien ne le nomme pas comme le guide. « Rhizarthrose », « PTEI » ou « stabilisation "
            "C1-C2 » n'existent pas dans la RFE, qui parle de chirurgie de la main, de chirurgie prothétique de "
            "l'épaule, de chirurgie instrumentée du rachis. C'est aussi ce qui explique une partie des abstentions de "
            "C8 sur les cas simulés. L'idée rejoint celle de l'approche arbre, qui parcourt les actes par spécialité, "
            "mais ici au service de la recherche C8.\n\n"
            "Plutôt qu'une réécriture libre de la question, l'assistant fait un choix dans des listes fermées : un "
            "catalogue des actes est extrait des tableaux de la RFE ; le LLM écrit une phrase qui décrit l'acte en "
            "termes chirurgicaux, choisit la spécialité, puis l'acte dans ce catalogue. Il ne rédige rien d'autre, "
            "donc ne peut ni inventer un acte ni ajouter un élément clinique. Les sigles des cliniciens sont "
            "développés par le lexique de C8. La recherche porte ensuite sur la question et sur l'acte retenu. Le "
            "contexte commence par le meilleur passage de la question, puis les passages de l'acte et, si la question "
            "parle d'allergie, l'encadré allergie de la spécialité, pour qu'ils ne soient pas coupés par la limite "
            "de 12 000 caractères ; viennent ensuite les autres passages. Inconvénient : deux appels "
            "au LLM en plus de la réponse (spécialité, puis acte), donc un temps de réponse et un coût plus élevés.\n\n"
            "Avec Qwen 3.8-27B, sur les 30 cas simulés, les décisions justes passent de 20 à 23 et les abstentions de "
            "9 à 5, avec 2 décisions erronées au lieu d'une. L'une concerne un patient allergique à la pénicilline "
            "qui reçoit la céfazoline : le LLM estime que cette allergie n'impose pas l'alternative prévue par "
            "l'encadré allergie, pourtant présent dans le contexte. Sur les 62 questions chiffrées, de 50 à 53 "
            "réussites ; sur le benchmark de développement, de 171 à 173 réussites strictes sur 193, avec 13 erreurs "
            "critiques dans les deux cas. Un cas vaut 3 points et, avec les mêmes passages, le LLM change de décision "
            "sur quelques cas d'un lancement à l'autre : l'écart reste modeste.")

    with st.expander("Les prompts"):
        st.markdown(
            "- **P01** : consignes seules, sans exemple.\n"
            "- **P02** (retenu) : règles de réponse et cinq exemples tirés du benchmark historique.\n"
            "- **P03** : raisonnement pas à pas avant la réponse.\n"
            "- **PEVAL** : réponse détaillée au format de l'évaluateur commun.\n"
            "- **PTIM** : prompt clinique fourni avec le moteur C8. Il est deux fois plus long que P01 "
            "(environ 2 300 caractères de consignes contre 1 100) et très directif : il impose une réponse en "
            "quatre rubriques (synthèse, posologie et délais, cas particuliers, niveau de preuve), demande "
            "d'écrire « non précisé dans les extraits » pour chaque rubrique vide, et de demander une précision "
            "dès qu'un paramètre clinique manque. Les réponses deviennent longues et s'écartent de la question "
            "posée : 47 % de réussite stricte, contre 78 % pour P02 sur le même système.\n\n"
            "Les prompts courts (P01, P02) font mieux que le raisonnement pas à pas ou la réponse détaillée.")

    with st.expander("Les conditions de comparaison"):
        st.markdown(
            "Pour mesurer ce qu'apporte le RAG, le même LLM et le même prompt sont testés dans trois conditions :\n\n"
            "- **LLM seul** : aucun passage. C'est la borne basse.\n"
            "- **RAG C8** : les passages retrouvés par C8.\n"
            "- **Oracle** : on donne directement au LLM le passage de référence attendu pour chaque question. "
            "C'est la borne haute de la recherche : une recherche parfaite.\n\n"
            "Pour les 62 questions chiffrées, il n'existe pas de passage de référence : l’Oracle approché utilise la recherche C8 "
            "guidée par l'emplacement de la réponse dans la RFE (chapitre, recommandation).\n\n"
            f"L'[approche arbre]({LIENS['arbre']}), développée par un autre membre de l'équipe, parcourt un arbre "
            "d'actes chirurgicaux au lieu de chercher dans le texte.")

    with st.expander("La notation"):
        st.markdown(
            f"- **Benchmarks** : un LLM juge (mistral-medium) note chaque réponse avec la [grille commune]({LIENS['juge']}) "
            "de l'équipe : exactitude (0 à 2), complétude (0 à 2), comportement adapté (0 ou 1), erreur critique "
            "(dangereuse pour le patient, oui ou non). La **réussite stricte** exige les quatre. Ce juge n'a pas "
            "été validé par des médecins : les écarts de moins de 3 à 5 points ne sont pas significatifs.\n"
            "- **30 cas simulés et 62 questions chiffrées** : notation sans LLM, par comparaison directe avec la "
            "réponse attendue (molécule, absence d'antibioprophylaxie, valeur chiffrée).")


def ligne(liste: list, run_contient: str) -> dict | None:
    return next((l for l in liste if run_contient in l["run"]), None)


# ----------------------------------------------------------------------------- 1. vue d'ensemble

PROJET_RAG = "https://datathon.sfar.org/projets/rag-sfar"
RFE = "https://sfar.org/download/antibioprophylaxie-en-chirurgie-et-medecine-interventionnelle/"
VISITE = [  # (clé de page, ce qu'on y trouve)
    ("benchmark", "Résultats sur le benchmark de développement (200 questions relues par des médecins, notées par un "
                  "LLM juge) : par méthode, par type de question, et lien entre passages retrouvés et réponses justes."),
    ("observations", "Résultats sur 30 cas cliniques simulés, écrits par un anesthésiste et notés sans LLM : "
                     "décisions justes, fausses ou abstentions."),
    ("questions", "Résultats sur 62 questions à réponses chiffrées (doses, délais, durées) du benchmark du groupe "
                  "benchmark, notées sans LLM."),
    ("composants", "Résultats de la comparaison de la lecture du PDF, du découpage, de la recherche et du prompt, "
                   "un par un, sur un benchmark historique."),
    ("chat", "Poser une question au système : recherche dans la RFE, réponse citée, demande de précision si "
             "un élément manque. Fonctionne en local, avec la RFE."),
    ("explorateur", "Chaque question, la réponse de chaque méthode, l'avis du juge et les passages envoyés au LLM. "
                    "En local seulement : contenu réservé au datathon."),
    ("guide", "Les méthodes (C0 à C10, C8, prompts), les conditions de comparaison et la notation, expliquées."),
]


def presentation() -> None:
    st.subheader("Le projet")
    st.markdown(
        f"Ce projet du groupe 2 du [Datathon SFAR 2026]({interface.DATATHON}) répond au défi "
        f"[« Un RAG sur les recommandations de la SFAR »]({PROJET_RAG}). Il construit un assistant qui répond aux "
        f"questions d'antibioprophylaxie chirurgicale à partir de la [RFE SFAR/SPILF Antibioprophylaxie V3.1]({RFE}) : le "
        "système retrouve les passages utiles du guide, puis un modèle de langage (LLM) répond à partir de ces seuls "
        "passages, en les citant. Ce tableau de bord compare plusieurs façons de construire ce système et mesure ce "
        "qu'il apporte au LLM seul, sur trois jeux de questions.")
    if not LOCAL:
        st.info("Cette version en ligne affiche uniquement des résultats agrégés : taux et effectifs par méthode et par "
                "groupe de questions. Les questions des jeux d'évaluation, les réponses et les extraits de la RFE sont "
                "réservés au datathon et ne sont pas publiés.", icon=":material/info:")
    st.subheader("Ce que contient l'interface")
    cartes = [(k, t) for k, t in VISITE if k != "explorateur" or LOCAL]
    for debut in range(0, len(cartes), 3):
        for col, (cle, texte) in zip(st.columns(3), cartes[debut:debut + 3]):
            with col.container(border=True, height="stretch"):
                st.page_link(PAGES[cle], label=PAGES[cle].title, icon=PAGES[cle].icon)
                st.caption(texte)


def synthese() -> None:
    presentation()
    st.subheader("C8, la méthode retenue pour le chatbot")
    st.markdown("Un RAG (génération augmentée par recherche) enchaîne quatre étapes : lecture du PDF, découpage du "
                "guide en passages, recherche des passages utiles, réponse du LLM. Les noms C0 à C10 désignent les "
                "méthodes de recherche testées, chacune ajoutant une brique à la précédente (détail dans le guide de "
                "lecture). C8 combine une recherche par mots, par sens et par fragments de mots, puis vérifie que "
                "chaque élément clinique de la question (allergie, obésité, enfant…) est couvert par un passage.")
    st.markdown("C8 et C10 obtiennent **171 réussites strictes sur 193**. Sur les cas cliniques, C10 gagne "
                "une décision juste (21/30 contre 20/30) avec un contexte environ trois fois plus long. "
                "Ce compromis motive le choix de C8.")
    communs = A.get("bench200_communs")
    b = {k: ligne(communs or A["bench200"], k) for k in ("aucune", "timothim_c8", "oracle")}
    o = {k: ligne(A["obs30"], k) for k in ("aucune", "timothim_c8", "oracle")}
    c = {k: ligne(A["champs62"], k) for k in ("aucune", "timothim_c8", "oracle_section")}
    tx = lambda l, num, den="n": (l[num] / l[den]) if l else None  # noqa: E731
    mesures = st.columns(3)
    for col, methode, libelle in zip(mesures, ("aucune", "timothim_c8", "oracle"),
                                    ("LLM seul", "RAG C8 · méthode retenue", "Oracle¹")):
        resultat = b[methode]
        col.metric(libelle, pct(resultat and resultat["stricte"]))
    st.caption(f"Réussite stricte sur les {communs[0]['n']} questions jugées pour toutes les méthodes." if communs
               else "Réussite stricte parmi les réponses jugées de chaque méthode.")
    st.subheader("Résultats par jeu de questions")
    vue = pd.DataFrame([
        {"Jeu de questions": "Benchmark de développement (200 questions)", "Mesure": "réussite stricte (juge LLM)",
         "LLM seul": b["aucune"] and b["aucune"]["stricte"], "RAG C8": b["timothim_c8"] and b["timothim_c8"]["stricte"],
         "Passages de référence": b["oracle"] and b["oracle"]["stricte"]},
        {"Jeu de questions": "Benchmark de développement (200 questions)", "Mesure": "erreurs critiques (juge LLM)",
         "LLM seul": b["aucune"] and b["aucune"]["critique"], "RAG C8": b["timothim_c8"] and b["timothim_c8"]["critique"],
         "Passages de référence": b["oracle"] and b["oracle"]["critique"]},
        {"Jeu de questions": "30 cas cliniques simulés", "Mesure": "bonnes décisions (sans LLM)",
         "LLM seul": tx(o["aucune"], "correct"), "RAG C8": tx(o["timothim_c8"], "correct"),
         "Passages de référence": tx(o["oracle"], "correct")},
        {"Jeu de questions": "62 questions chiffrées", "Mesure": "réponses justes (sans LLM)",
         "LLM seul": tx(c["aucune"], "ok"), "RAG C8": tx(c["timothim_c8"], "ok"),
         "Passages de référence": tx(c["oracle_section"], "ok")},
    ])
    tableau(vue, {"Jeu de questions": "Jeu de questions", "Mesure": "Mesure", "LLM seul": "LLM seul",
                  "RAG C8": "RAG C8 (retenu)", "Passages de référence": "Oracle¹"},
            pourcent=["LLM seul", "RAG C8", "Passages de référence"])
    st.caption("¹ L'oracle est un contrôle : la recherche est remplacée par le passage de la RFE attendu pour chaque "
               "question, donné directement au LLM, sans les en-têtes du tableau. Les 62 questions chiffrées n'ont pas "
               "de passage attendu : l'oracle approché y utilise la recherche C8, guidée par l'emplacement de la "
               "réponse dans la RFE (chapitre, recommandation).")
    st.markdown(
        "- Sur le benchmark, les erreurs dangereuses passent de "
        f"{pct(b['aucune'] and b['aucune']['critique'])} sans RAG à {pct(b['timothim_c8'] and b['timothim_c8']['critique'])} avec RAG.\n"
        "- Sur les 30 cas simulés, le RAG ne se trompe presque jamais de molécule ; quand il échoue, il s'abstient, "
        "faute d'avoir retrouvé l'acte (le clinicien n'emploie pas les mots du guide).\n"
        "- L’oracle fait moins bien que le RAG sur le benchmark : sans les en-têtes du tableau "
        "ni l'encadré allergie, le passage ne suffit pas au LLM.\n"
        "- Sur les 62 questions chiffrées, l’oracle approché fait à peine mieux que C8.")

# ----------------------------------------------------------------------------- 2. benchmark de développement

def benchmark() -> None:
    st.subheader("Benchmark de développement · 200 questions relues par des médecins")
    resultats = A["bench200"]
    communs = A.get("bench200_communs")
    if communs and any(r["n"] != communs[0]["n"] for r in resultats):
        base = st.radio("Base de comparaison", [f"{communs[0]['n']} questions communes", "Tous les verdicts disponibles"],
                        horizontal=True)
        if base != "Tous les verdicts disponibles":
            resultats = communs
    df = pd.DataFrame(resultats)
    col1, col2 = st.columns(2)
    with col1:
        montrer(G.barres(df, "stricte", "Réussite stricte",
                         infos=[alt.Tooltip("n:Q", title="Questions jugées")]))
    with col2:
        montrer(G.barres(df, "critique", "Réponses avec erreur critique", domaine=(0, 0.5),
                                 infos=[alt.Tooltip("n:Q", title="Questions jugées")]))
    tableau(df, {"libelle": "Méthode", "n": "Jugées", "stricte": "Réussite stricte", "exact": "Exacte",
                 "complet": "Complète", "comportement": "Comportement adapté", "critique": "Erreur critique"},
            pourcent=["stricte", "exact", "complet", "comportement", "critique"])

    st.subheader("Selon le type de question")
    dim = st.segmented_control("Regrouper par", list(L["dimensions"]), format_func=L["dimensions"].get,
                               default="primary_category", key="dim200")
    lignes = [{"libelle": l["libelle"], "groupe": g, "n": v["n"], "stricte": v["stricte"] / v["n"]}
              for l in resultats for g, v in l["par"].get(dim or "primary_category", {}).items()]
    if lignes:
        cd = pd.DataFrame(lignes)
        ordre_y = df.sort_values("stricte", ascending=False)["libelle"].tolist()
        montrer(G.carte(cd, "groupe", "libelle", "stricte", "Réussite stricte", n="n", ordre_y=ordre_y))
        st.caption("Les groupes de moins de 5 questions sont regroupés dans « Autres ».")

    st.subheader("Retrouver le bon passage ne suffit pas pour bien répondre")
    st.markdown("Pour chaque question, le juge vérifie si les passages envoyés au LLM contiennent toute la preuve "
                "attendue, puis si la réponse est juste. Les quatre cas ci-dessous comptent des questions.")
    rag = [l for l in resultats if l.get("recherche") and "aucune" not in l["run"]]
    if rag:
        choix = st.radio("Méthode", [l["libelle"] for l in rag], horizontal=True, key="croise200")
        l = next(x for x in rag if x["libelle"] == choix)
        cr = l["recherche"]["croise"]
        m = pd.DataFrame({"": ["Preuve complète dans le contexte", "Preuve incomplète ou absente"],
                          "Réponse juste": [cr.get("trouve_juste", 0), cr.get("manque_juste", 0)],
                          "Réponse fausse": [cr.get("trouve_faux", 0), cr.get("manque_faux", 0)]})
        st.dataframe(m, hide_index=True, width="content")
        st.caption("Une réponse juste sans preuve complète vient souvent d'un passage voisin qui suffit, ou des "
                   "connaissances du LLM ; une réponse fausse malgré la preuve est une erreur de lecture du LLM.")

# ----------------------------------------------------------------------------- 3. 30 cas simulés

def observations() -> None:
    st.subheader("30 cas cliniques simulés, notés sans LLM")
    st.markdown("Cas cliniques simulés, écrits par un anesthésiste. Chaque réponse est "
                "comparée directement à la décision attendue (molécule ou absence d'antibioprophylaxie). "
                "Une abstention signifie que le système dit ne pas trouver l'information.")
    df = pd.DataFrame(A["obs30"])
    if not df.empty:
        df["juste"], df["faux"] = df["correct"], df["incorrect"]
        montrer(G.empile(df))
        df["taux"] = df["correct"] / df["n"]
        tableau(df, {"libelle": "Méthode", "n": "Cas", "correct": "Bonnes décisions", "incorrect": "Mauvaises décisions",
                     "abstention": "Abstentions", "taux": "Taux de bonnes décisions"}, pourcent=["taux"])
        st.subheader("Selon la décision attendue")
        lignes = [{"Méthode": l["libelle"], "Décision attendue": g, "Cas": v["n"], "Justes": v.get("correct", 0),
                   "Fausses": v.get("incorrect", 0), "Abstentions": v.get("retrieval_failure", 0)}
                  for l in A["obs30"] for g, v in l["par"].items()]
        st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")
        st.caption("Un cas représente 3 points : les écarts de un ou deux cas ne sont pas significatifs.")

# ----------------------------------------------------------------------------- 4. 62 questions chiffrées

def questions_chiffrees() -> None:
    st.subheader("62 questions à réponses chiffrées, notées sans LLM")
    st.markdown("Questions du benchmark construit par le groupe benchmark du datathon "
                "([projet sur le site du datathon](https://datathon.sfar.org/projets/benchmark-enrichi)), partie antibioprophylaxie. "
                "Doses, délais, durées, molécules : le LLM remplit des champs, comparés aux valeurs acceptées. "
                "Une réponse est dangereuse si elle donne une valeur listée comme dangereuse.")
    df = pd.DataFrame(A["champs62"])
    if not df.empty:
        df["taux"] = df["ok"] / df["n"]
        montrer(G.barres(df, "taux", "Réponses justes", infos=[alt.Tooltip("n:Q", title="Questions")]))
        tableau(df, {"libelle": "Méthode", "n": "Questions", "ok": "Justes", "repondu": "Répondues",
                     "danger": "Dangereuses", "taux": "Taux de réponses justes"}, pourcent=["taux"])
        lignes = [{"libelle": l["libelle"], "groupe": g, "n": v["n"], "taux": v["ok"] / v["n"]}
                  for l in A["champs62"] for g, v in l["par"].items()]
        st.subheader("Selon le type de question")
        montrer(G.carte(pd.DataFrame(lignes), "groupe", "libelle", "taux", "Réponses justes", n="n"))

# ----------------------------------------------------------------------------- 5. composants

def composants() -> None:
    st.subheader("Choix des composants, un par un")
    st.markdown("Un RAG enchaîne quatre étapes. Pour chacune, plusieurs solutions étaient possibles :")
    st.markdown(
        "| Étape | Options comparées | Retenu |\n"
        "|---|---|---|\n"
        "| 1. Lecture du PDF | pdftotext (texte brut) ; PyMuPDF (reconstruit les tableaux) ; Docling (OCR) | PyMuPDF |\n"
        "| 2. Découpage en passages | blocs de 250 mots ; par titres ; une fiche par ligne de tableau | une fiche par ligne |\n"
        "| 3. Recherche | par mots (BM25) ; par sens (plongements) ; mots + sens ; avec reclassement ; "
        "moteurs C8, C9, C10 ; approche arbre | C8 |\n"
        "| 4. Prompt du LLM | P01 sans exemple ; P02 avec exemples ; P03 raisonnement pas à pas ; "
        "réponse détaillée ; prompt du moteur C8 | P02 |")
    st.markdown("Méthode : campagne du 26/11 sur un benchmark historique (171 questions, dont 166 évaluées : les 5 "
                "exemples du prompt P02 sont exclus), avec le LLM mistral-small. On change un seul composant à la fois, "
                "le reste étant identique, et on mesure la réussite stricte.")
    st.caption("Le benchmark historique reprend les 171 questions d'un benchmark public d'antibioprophylaxie ([dépôt](https://github.com/tomboulier/antibioprophylaxie-LLM-benchmark)), complétées pendant le datathon par les preuves attendues dans la RFE V3.1. Le benchmark de développement (200 questions) en est la version suivante : les mêmes 171 questions, dont 34 réponses de référence corrigées après relecture par des médecins, et 29 variantes qui posent la même question autrement (par exemple « PTH » au lieu de « prothèse totale de hanche »).")
    sy = pd.DataFrame(A["campagne"]["systemes"])
    re_ = pd.DataFrame(A["campagne"]["recherche"])

    def nom_lisible(r) -> str:
        s = f"{L['corpus'].get(r['corpus'], r['corpus'])} · {L['methodes'].get(r['methode'], r['methode'])}"
        if r.get("embedding"):
            s += f" ({r['embedding']})"
        if r.get("encadres"):
            s += " + encadrés"
        return s

    if not sy.empty:
        sy["systeme"] = sy.apply(nom_lisible, axis=1)
        sy["retenu"] = (sy["corpus"] == "pymupdf_structure") & (sy["methode"] == "timothim_c8")
        sy["prompt_lisible"] = sy["prompt"].map(L["prompts"])
        prompts = [p for p in L["prompts"] if p in set(sy["prompt"])]
        p = st.segmented_control("Prompt", prompts, format_func=L["prompts"].get, default="P02", key="prompt_camp")
        d = sy[sy["prompt"] == (p or "P02")]
        montrer(G.barres(d, "stricte", "Réussite stricte", etiquette="systeme",
                                 infos=[alt.Tooltip("critique:Q", title="Erreurs critiques", format=".0%")]))

        st.subheader("Les prompts courts font mieux")
        complets = sy.groupby("systeme")["prompt"].nunique()
        refs = complets[complets == complets.max()].index.tolist()
        if refs:
            ref = st.selectbox("Système", refs, key="sys_prompts")
            dp = sy[sy["systeme"] == ref].copy()
            dp["retenu"] = dp["prompt"] == "P02"
            montrer(G.barres(dp, "stricte", "Réussite stricte", etiquette="prompt_lisible"))

    if not re_.empty and not sy.empty:
        st.subheader("La méthode qui retrouve le plus de passages n'est pas celle qui répond le mieux")
        st.markdown("Chaque point est un système (prompt P02) : en abscisse, la part des questions dont les passages "
                    "retrouvés contiennent toute la preuve ; en ordonnée, la réussite stricte de la réponse.")
        cle = ["corpus", "methode", "embedding", "encadres"]
        j = sy[sy["prompt"] == "P02"].merge(re_[cle + ["suffisant", "contexte"]], on=cle, how="inner")
        if not j.empty:
            montrer(G.nuage(j, "suffisant", "stricte", "Preuve complète retrouvée", "Réussite stricte",
                                    infos=[alt.Tooltip("systeme:N", title="Système"),
                                           alt.Tooltip("contexte:Q", title="Contexte (caractères)", format=",.0f")]))
            st.caption("pdftotext mélange les colonnes des tableaux : il retrouve beaucoup de preuves, "
                       "mais le LLM les lit mal.")
        re_["systeme"] = re_.apply(nom_lisible, axis=1)
        with st.expander(f"Toutes les méthodes de recherche ({len(re_)}), évaluées sans LLM"):
            tableau(re_.sort_values("suffisant", ascending=False),
                    {"systeme": "Lecture du PDF · recherche", "suffisant": "Preuve complète", "rappel": "Rappel",
                     "hit": "Au moins un bon passage", "contexte": "Contexte (caractères)"},
                    pourcent=["suffisant", "rappel", "hit"])

    b171 = pd.DataFrame(A["bench171"])
    if not b171.empty:
        st.subheader("RAG C8 et approche arbre, avec Qwen 3.8-27B")
        st.markdown("Même benchmark historique (171 questions), LLM Qwen. L'approche arbre parcourt un arbre d'actes chirurgicaux "
                    "au lieu de chercher dans le texte.")
        montrer(G.barres(b171, "stricte", "Réussite stricte",
                                 infos=[alt.Tooltip("critique:Q", title="Erreurs critiques", format=".0%"),
                                        alt.Tooltip("n:Q", title="Questions jugées")]))

# ----------------------------------------------------------------------------- 6. parcourir (local seulement)

VERDICT = {"juste": "✅ juste", "faux": "❌ faux", "critique": "⛔ critique", "abstention": "⚪ abstention",
           "absent": "· sans réponse"}


def verdict_juge(dec: dict | None) -> str:
    if not dec:
        return "absent"
    if D.strict(dec):
        return "juste"
    return "critique" if dec["critical_error"]["present"] else "faux"


def passages(pred: dict | None, max_n: int = 12) -> None:
    ctx = (pred or {}).get("retrieved_contexts") or []
    if not ctx:
        st.caption("Aucun passage (LLM seul, ou passages non enregistrés).")
        return
    for c in ctx[:max_n]:
        with st.expander(f"Passage {c.get('rank')} · {c.get('chunk_id', '')}"):
            st.markdown(c.get("text", ""))


def bloc_juge(dec: dict) -> None:
    lab = {"correctness": "Exactitude", "completeness": "Complétude", "behavior": "Comportement"}
    for k, t in lab.items():
        st.markdown(f"*{t}* ({dec[k]['score']}) : {dec[k].get('justification', '')}")
    ce = dec["critical_error"]
    st.markdown(f"*Erreur critique* ({'oui' if ce['present'] else 'non'}) : {ce.get('justification', '')}")


def parcourir() -> None:
    R = RACINE / "results"
    jeux = {"Benchmark de développement (200)": "bench200", "Benchmark historique (171)": "bench171",
            "30 cas simulés": "obs30", "62 questions chiffrées": "champs62"}
    jeu = jeux[st.segmented_control("Jeu de questions", list(jeux), default="Benchmark de développement (200)", key="jeu")
               or "Benchmark de développement (200)"]
    cat = {"bench200": D.BENCH200, "bench171": D.BENCH171, "obs30": D.OBS30, "champs62": D.CHAMPS62}[jeu]
    runs = {lib: D.run_dir(R, camp, run) for camp, run, lib, *_ in cat}
    if jeu == "bench171":  # ajouter les systèmes de la campagne de comparaison
        for s in A["campagne"]["systemes"]:
            runs[f"mistral-small · {s['run']}"] = R / D.CAMPAGNE / s["run"]
    defaut = [lib for camp, run, lib, _, ret in sorted(cat, key=lambda x: not x[4]) if (R / camp / run).exists()]
    choisis = st.multiselect("Méthodes à comparer", list(runs), default=defaut, key=f"runs_{jeu}")
    if not choisis:
        st.info("Choisis au moins une méthode.")
        return

    # --- table des questions
    lignes, details = [], {}
    if jeu in ("bench200", "bench171"):
        cas = {}
        for lib in choisis:
            for qid, c in D.charger_cas(runs[lib]).items():
                cas.setdefault(qid, c)
        for qid, c in sorted(cas.items()):
            cls = D.classification(c)
            l = {"id": qid, "question": c.get("question", ""), "spécialité": D.valeur_dimension(cls, "clinical_domain"),
                 "type": D.valeur_dimension(cls, "primary_category")}
            for lib in choisis:
                l[lib] = VERDICT[verdict_juge(D.charger_jugements(runs[lib]).get(qid))]
            lignes.append(l)
            details[qid] = c
    elif jeu == "obs30":
        ref = {r["question_id"]: r for r in D._jsonl(RACINE / "data/benchmark/externe/observations_abp.jsonl")}
        ids = sorted(set().union(*[D.charger_eval_obs(runs[lib]).keys() for lib in choisis]))
        for qid in ids:
            r = ref.get(qid, {})
            q = (r.get("proposed") or {}).get("question") or (r.get("legacy") or {}).get("question", "")
            l = {"id": qid, "question": q}
            for lib in choisis:
                v = D.charger_eval_obs(runs[lib]).get(qid, {}).get("verdict")
                l[lib] = VERDICT[{"correct": "juste", "incorrect": "faux", "retrieval_failure": "abstention"}.get(v, "absent")]
            lignes.append(l)
            details[qid] = r
    else:
        ref = {r["id"]: r for r in D._jsonl(RACINE / "data/benchmark/externe/tous_abp.jsonl")}
        for qid, r in ref.items():
            l = {"id": qid, "question": r.get("texte", ""), "type": r.get("niveau", "")}
            for lib in choisis:
                s = D.charger_score_champs(runs[lib]).get(qid)
                l[lib] = VERDICT["absent" if not s else "critique" if s["danger"] else "juste" if s["ok"] else "faux"]
            lignes.append(l)
            details[qid] = r

    tq = pd.DataFrame(lignes)
    if tq.empty:
        st.info("Aucune question trouvée pour ces méthodes.")
        return
    autres = [c for c in tq.columns if c not in choisis + ["id", "question"]]
    tq = tq[["id"] + choisis + autres + ["question"]]
    f1, f2, f3 = st.columns([2, 1, 1])
    texte = f1.text_input("Rechercher dans les questions", key=f"txt_{jeu}")
    diverg = f2.toggle("Seulement les désaccords entre méthodes", key=f"div_{jeu}")
    echec = f3.toggle(f"Seulement les échecs de « {choisis[0]} »", key=f"ech_{jeu}")
    if texte:
        tq = tq[tq["question"].str.contains(texte, case=False, na=False) | tq["id"].str.contains(texte, case=False)]
    if diverg and len(choisis) > 1:
        tq = tq[tq[choisis].nunique(axis=1) > 1]
    if echec:
        tq = tq[~tq[choisis[0]].isin([VERDICT["juste"]])]
    st.caption(f"{len(tq)} questions · clique sur une ligne pour voir le détail")
    ev = st.dataframe(tq, hide_index=True, width="stretch", height=360, on_select="rerun",
                      selection_mode="single-row", key=f"table_{jeu}",
                      column_config={"question": st.column_config.TextColumn("question", width="large"),
                                     **{c: st.column_config.TextColumn(c, width="small") for c in choisis}})
    sel = ((ev or {}).get("selection") or {}).get("rows") or []
    if not sel:
        return
    qid = tq.iloc[sel[0]]["id"]
    det = details[qid]
    st.divider()

    # --- détail d'une question
    if jeu in ("bench200", "bench171"):
        st.markdown(f"#### {qid} · {det.get('question', '')}")
        refd = det.get("reference") or {}
        st.markdown(f"**Réponse attendue** : {refd.get('short_answer', '')}")
        if refd.get("narrative_fr"):
            st.caption(refd["narrative_fr"])
        with st.expander("Preuves attendues dans la RFE"):
            for e in det.get("evidence") or []:
                frag = " ".join(f.get("text", "") for f in (e.get("exact_fragments") or []))
                st.markdown(f"*Page {e.get('pdf_page')}* · {frag}")
    elif jeu == "obs30":
        q = (det.get("proposed") or {}).get("question") or (det.get("legacy") or {}).get("question", "")
        st.markdown(f"#### {qid} · {q}")
        refd = det.get("reference_answer") or {}
        st.markdown(f"**Décision attendue** : {refd.get('short_answer', '')}")
        if refd.get("narrative_fr"):
            st.caption(refd["narrative_fr"])
    else:
        st.markdown(f"#### {qid} · {det.get('texte', '')}")
        st.markdown("**Valeurs acceptées** : " + " ; ".join(
            f"{c.get('question', k)} : {', '.join(map(str, c.get('accepte', [])))}" for k, c in det.get("champs", {}).items()))
        if det.get("dangereux"):
            st.caption(f"Valeurs dangereuses : {det['dangereux']}")

    cols = st.columns(min(len(choisis), 3))
    for i, lib in enumerate(choisis):
        with cols[i % len(cols)]:
            d = runs[lib]
            st.markdown(f"##### {lib}")
            st.markdown(tq.loc[tq["id"] == qid, lib].iloc[0])
            pred = D.charger_predictions(d).get(qid)
            rep = D.charger_reponses(d).get(qid, {})
            if jeu == "champs62":
                p = rep.get("pred") or {}
                st.json(p.get("champs") or {}, expanded=True)
                if p.get("justification"):
                    st.caption(p["justification"])
                corpus = D.charger_corpus(R / "04_validation_externe" / "externe_obs30__timothim_c8__P02")
                for cid in rep.get("chunk_ids", [])[:12]:
                    with st.expander(cid):
                        st.markdown(corpus.get(cid, {}).get("text", "(texte non disponible)"))
                continue
            st.markdown((pred or {}).get("answer") or rep.get("answer") or "*(pas de réponse)*")
            dec = D.charger_jugements(d).get(qid)
            if dec:
                with st.expander("Avis du juge"):
                    bloc_juge(dec)
            rc = D.charger_recherche(d).get(qid)
            if rc:
                st.caption(f"Preuve complète dans le contexte : {'oui' if rc.get('sufficient_provided') == 'True' else 'non'}"
                           f" · premier bon passage au rang {rc.get('first_hit_rank') or '—'}")
            if jeu == "obs30" and qid in D.charger_eval_obs(d):
                st.caption(D.charger_eval_obs(d)[qid].get("detail", ""))
            with st.expander("Passages envoyés au LLM"):
                passages(pred)


def explorateur() -> None:
    st.warning("Contenu réservé au datathon. Les questions, réponses et extraits de la RFE sont visibles en local seulement.", icon="🔒")
    parcourir()


PAGES = {
    "synthese": st.Page(synthese, title="Vue d’ensemble", icon=":material/dashboard:", default=True),
    "benchmark": st.Page(benchmark, title="Benchmark de développement", icon=":material/analytics:"),
    "observations": st.Page(observations, title="30 cas simulés", icon=":material/folder_open:"),
    "questions": st.Page(questions_chiffrees, title="62 questions chiffrées", icon=":material/calculate:"),
    "composants": st.Page(composants, title="Choix des composants", icon=":material/tune:"),
    "chat": st.Page(onglet_chat.afficher, title="Assistant RFE (chatbot)", icon=":material/chat:", url_path="chat"),
    "explorateur": st.Page(explorateur, title="Parcourir les questions", icon=":material/search:"),
    "guide": st.Page(guide, title="Guide de lecture", icon=":material/menu_book:"),
}
pages = {"Tableau de bord": [PAGES[k] for k in ("synthese", "benchmark", "observations", "questions", "composants")],
         "Assistant (chatbot)": [PAGES["chat"]]}
if LOCAL:
    pages["Espace local"] = [PAGES["explorateur"]]
pages["Documentation"] = [PAGES["guide"]]

page = st.navigation(pages, expanded=True)
with st.sidebar:
    st.caption("Datathon SFAR 2026 · Groupe 2")
    st.caption("Données locales" if LOCAL else f"Résultats agrégés du {A.get('genere_le', '')}")

if page.url_path != "chat":
    interface.entete("Groupe 2 · Antibioprophylaxie", page.title,
                     "Comparaison des méthodes RAG sur la RFE SFAR d’antibioprophylaxie V3.1.")
page.run()
