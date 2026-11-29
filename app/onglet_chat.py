"""Interface de dialogue avec la RFE locale ou hébergée dans un dataset privé."""
from __future__ import annotations

import html
import importlib.util
import os
import re
import sys
from pathlib import Path

import streamlit as st
from markdown_it import MarkdownIt

import interface

RACINE = Path(__file__).resolve().parents[1]
if str(RACINE / "src") not in sys.path:
    sys.path.insert(0, str(RACINE / "src"))

FOURNISSEURS = {"API Mistral": ("mistral", "mistral-small-latest"), "Ollama (local)": ("ollama", "mistral:latest"),
                "Autre serveur compatible OpenAI": ("autre", "")}


def llm_groupe() -> dict | None:
    """LLM partagé du groupe, configuré par l'administrateur dans les secrets Streamlit (variables d'environnement) :
    LLM_GROUPE_URL (…/v1), LLM_GROUPE_CLE, LLM_GROUPE_MODELE, LLM_GROUPE_NOM (facultatif). None s'il n'est pas configuré.
    LLM_GROUPE_MODELE accepte un modèle ou une liste séparée par des virgules (« gemma4:12b, gemma4:26b ») : le
    premier est choisi par défaut, les autres sont proposés dans un menu. La clé n'est jamais affichée."""
    url = os.environ.get("LLM_GROUPE_URL", "").strip()
    modeles = [m.strip() for m in os.environ.get("LLM_GROUPE_MODELE", "").split(",") if m.strip()]
    if not (url and modeles):
        return None
    return {"url": url.rstrip("/"), "cle": os.environ.get("LLM_GROUPE_CLE", "").strip() or "none",
            "modele": modeles[0], "modeles": modeles,
            "nom": os.environ.get("LLM_GROUPE_NOM", "").strip() or "LLM du groupe",
            # réflexion cachée coupée par défaut : sinon un modèle « thinking » (gemma4, qwen3…) dépense les tokens
            # du tri (200) ou de la réponse (1200) à réfléchir et renvoie un texte vide. "" = ne rien envoyer.
            "reflexion": os.environ.get("LLM_GROUPE_REFLEXION", "none").strip()}


def client_groupe(groupe: dict):
    """Client du LLM du groupe : chaque appel envoie reasoning_effort (« none » par défaut, compris par Ollama)."""
    from sfar_rag import chat as C
    client = C.client_llm("autre", groupe["url"], groupe["cle"])
    if groupe.get("reflexion"):
        creer = client.chat.completions.create

        def creer_sans_reflexion(*args, **kwargs):
            kwargs.setdefault("reasoning_effort", groupe["reflexion"])
            return creer(*args, **kwargs)

        client.chat.completions.create = creer_sans_reflexion
    return client


def fournisseurs() -> dict:
    """Fournisseurs proposés : le LLM du groupe en premier (choix par défaut) s'il est configuré."""
    groupe = llm_groupe()
    return ({groupe["nom"]: ("groupe", groupe["modele"]), **FOURNISSEURS} if groupe else dict(FOURNISSEURS))
EXEMPLES = [
    ("Chirurgie de la main", "Quelle antibioprophylaxie pour une rhizarthrose ?"),
    ("Poids et posologie", "Prothèse totale de hanche chez un patient de 120 kg, quelle dose ?"),
    ("Chirurgie digestive", "Cholécystectomie par cœlioscopie : faut-il une antibioprophylaxie ?"),
]
# Logo SFAR non publié (droits de la SFAR) : avatar de l'assistant seulement s'il est présent sur la machine.
_FICHIER_LOGO = Path(__file__).with_name("logo_sfar.png")
LOGO_SFAR = str(_FICHIER_LOGO) if _FICHIER_LOGO.exists() else ":material/medical_services:"
GUIDE = "https://sfar.org/download/antibioprophylaxie-en-chirurgie-et-medecine-interventionnelle/"
ETIQUETTES = {"question": "Demande de précision", "reponse": "Réponse", "conversation": "Message automatique"}


def _corpus_local() -> Path | None:
    data = RACINE / "data" / "rfe-3.1"
    if (data / "manifest.json").is_file() and (data / "pages_md" / "page_001.md").is_file():
        return data
    return None


def disponible() -> bool:
    corpus = _corpus_local() or os.environ.get("SFAR_DATASET")
    return bool(corpus) and all(importlib.util.find_spec(m) for m in ("sentence_transformers", "rag_sfar", "openai"))


@st.cache_resource(show_spinner=False)
def _recherche():
    suivi = st.empty()

    def progression(libelle, fraction=None):
        if fraction is None:
            suivi.info(libelle)
        else:
            suivi.progress(fraction, text=libelle)

    try:
        progression("L’assistant prépare le guide SFAR pour la recherche. Le premier chargement peut prendre quelques minutes.")
        return _charger_recherche(progression)
    finally:
        suivi.empty()


@st.cache_resource(show_spinner=False)
def _corpus() -> Path:
    """Dossier du corpus de la RFE (manifest.json, pages_md/) : local s'il existe, sinon téléchargé depuis le dataset
    privé indiqué par SFAR_DATASET. La recherche C8 et le catalogue des actes lisent le même dossier."""
    data = _corpus_local()
    if data is None:
        from huggingface_hub import snapshot_download

        try:
            data = Path(snapshot_download(
                repo_id=os.environ["SFAR_DATASET"], repo_type="dataset",
                token=os.environ["SFAR_DATASET_TOKEN"],
                # le PDF est facultatif : s'il est dans le dataset, les citations montrent la page du guide
                allow_patterns=["manifest.json", "pages_md/page_*.md", "guide_integral.pdf",
                                "source_integrale/guide_integral.pdf",
                                # vecteurs des fiches précalculés (scripts/precalculer_vecteurs.py) : évite ~100 s
                                # d'indexation à chaque redémarrage de l'app
                                "cache/c8_vecteurs_*.npy"],
            ))
        except Exception as exc:
            raise RuntimeError("Accès au corpus impossible. Vérifiez le dataset privé et son jeton de lecture dans Streamlit.") from exc
        if not (data / "manifest.json").is_file() or not (data / "pages_md" / "page_001.md").is_file():
            raise RuntimeError("Le dataset doit contenir manifest.json et le dossier pages_md à sa racine.")
        installer_vecteurs(data)
        from sfar_rag import guide_pdf
        for pdf in (data / "guide_integral.pdf", data / "source_integrale" / "guide_integral.pdf"):
            if pdf.is_file():
                guide_pdf.utiliser(pdf)
                break
    return data


def installer_vecteurs(data: Path, cache: Path | None = None) -> int:
    """Copie les vecteurs précalculés du dataset (data/cache/c8_vecteurs_*.npy) dans le cache de la recherche C8.
    Le nom du fichier contient l'empreinte des fiches et du modèle : si le corpus ou le modèle ont changé, il ne
    correspond plus et C8 recalcule lui-même les vecteurs. Renvoie le nombre de fichiers copiés."""
    import shutil
    if cache is None:
        from sfar_rag import chat as C
        cache = C.CACHE
    n = 0
    for f in sorted((data / "cache").glob("c8_vecteurs_*.npy")):
        cible = cache / f.name
        if not cible.exists() or cible.stat().st_size != f.stat().st_size:
            cache.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, cible)
            n += 1
    return n


def _charger_recherche(progression):
    from sfar_rag import chat as C
    return C.construire_c8(data=_corpus(), progression=progression)


@st.cache_resource(show_spinner=False)
def _catalogue():
    """Catalogue des actes de la RFE (retrieval/actes.py), construit à partir du même corpus que la recherche C8."""
    from sfar_rag.retrieval.actes import Catalogue, construire
    return Catalogue(construire(data=_corpus(), sortie=None))


@st.cache_data(show_spinner=False)
def _exemples_p02():
    from sfar_rag import chat as C
    return C.exemples_p02()


def _pdf_statique() -> str | None:
    """Copie du PDF de la RFE dans app/static/ (servie par Streamlit, ignorée par git), ou None sans PDF."""
    from sfar_rag import guide_pdf
    if not guide_pdf.disponible():
        return None
    cible = Path(__file__).with_name("static") / "guide_integral.pdf"
    if not cible.exists() or cible.stat().st_size != guide_pdf.PDF.stat().st_size:
        cible.parent.mkdir(exist_ok=True)
        import shutil
        shutil.copyfile(guide_pdf.PDF, cible)
    return "app/static/guide_integral.pdf"


def _page_du_guide(texte: str, source: str) -> tuple[int | None, str]:
    """(page du PDF, HTML : extrait de la page avec le passage surligné et lien vers le PDF à cette page)."""
    import base64
    from sfar_rag import guide_pdf
    if not guide_pdf.disponible():
        return None, ""
    page, png = guide_pdf.extrait_png(texte, source)
    if page is None:
        return None, ""
    lien = _pdf_statique()
    if lien:       # copie du guide avec le passage surligné, servie par Streamlit
        surligne = guide_pdf.pdf_surligne(texte, source, Path(__file__).with_name("static") / "surligne")[1]
        if surligne:
            lien = f"app/static/surligne/{surligne.name}"
    morceaux = []
    if png:
        morceaux.append(f'<img class="page-guide" alt="Extrait de la page {page} du guide, passage surligné" '
                        f'src="data:image/png;base64,{base64.b64encode(png).decode("ascii")}">')
    if lien:
        morceaux.append(f'<a class="lien-guide" href="{lien}#page={page}" target="_blank" rel="noopener">'
                        f'Ouvrir le guide à la page {page}</a>')
    return page, "".join(morceaux)


def _details(m: dict) -> None:
    if not m.get("passages"):
        return
    with st.expander(f"Passages du guide ({len(m['passages'])})", icon=":material/menu_book:"):
        st.caption(f"Recherche effectuée · {m['requete']}")
        if m.get("actes"):
            st.caption("Acte du guide retenu · " + " ; ".join(m["actes"]))
        lien = _pdf_statique()
        for etiquette, titre, page, texte in m["passages"]:
            from sfar_rag import guide_pdf
            exacte, copie = (guide_pdf.pdf_surligne(texte, page, Path(__file__).with_name("static") / "surligne")
                             if lien else (guide_pdf.localiser(texte, page)[0] if guide_pdf.disponible() else None, None))
            if exacte and lien:
                cible = f"app/static/surligne/{copie.name}" if copie else lien
                st.markdown(f"**[{etiquette}]** {titre} · [page {exacte} du guide, passage surligné]({cible}#page={exacte})")
            else:
                st.markdown(f"**[{etiquette}]** {titre} · {page}")
            st.caption(texte[:1500] + ("…" if len(texte) > 1500 else ""))


def _passage_html(texte: str) -> str:
    """Texte d'un passage en HTML lisible : les tableaux Markdown des fiches deviennent de vrais tableaux. Le HTML
    éventuellement présent dans le texte est échappé (html=False)."""
    if "| --- |" in texte:
        return MarkdownIt("commonmark", {"html": False}).enable("table").render(texte)
    return html.escape(texte)


def _reponse_avec_sources(m: dict, index: int) -> None:
    passages = {p[0]: p for p in m.get("passages", [])}
    cites = {}

    def un_bouton(ref):
        if ref not in passages:
            return ref
        cible = f"source-{index}-{ref}"
        cites[ref] = cible
        return (f'<button class="citation-rfe" type="button" popovertarget="{cible}" '
                f'aria-label="Lire le passage {ref}">{ref}</button>')

    def bouton(match):
        # [S2], mais aussi les citations groupées du LLM : [S2, S3], [S2; S3], [S2 et S3]
        refs = re.split(r"\s*(?:,|;|\bet\b)\s*", match.group(1))
        return "[" + ", ".join(un_bouton(r) for r in refs) + "]"

    def rendre_texte(renderer, tokens, idx, options, env):
        return re.sub(r"\[(S[0-9]+(?:\s*(?:,|;|\bet\b)\s*S[0-9]+)*)\]", bouton, html.escape(tokens[idx].content))

    md = MarkdownIt("commonmark", {"html": False})
    md.add_render_rule("text", rendre_texte)
    reponse = md.render(m["content"])
    if not cites:
        st.markdown(m["content"])
        return

    panneaux = []
    for ref, cible in cites.items():
        _, rubrique, page, extrait = passages[ref]
        pagination = re.fullmatch(r"p(\d+)(?:-(\d+))?", page or "")
        if pagination:
            debut, fin = pagination.groups()
            page = f"pages {debut} à {fin}" if fin and fin != debut else f"page {debut}"
        source = passages[ref][2]
        page_exacte, guide = _page_du_guide(extrait, source)
        if page_exacte:
            page = f"page {page_exacte}"
        position = " · ".join(html.escape(v) for v in (rubrique, page) if v)
        panneaux.append(
            f'<div popover="auto" id="{cible}" class="extrait-rfe" role="dialog" aria-labelledby="{cible}-titre">'
            f'<strong id="{cible}-titre">Passage [{ref}]</strong>'
            f'<button type="button" popovertarget="{cible}" popovertargetaction="hide">Fermer</button>'
            f'<p>{position}</p>{guide}<div class="texte-rfe">{_passage_html(extrait)}</div></div>'
        )
    st.html('<div class="reponse-rfe">' + reponse + '</div>' + "".join(panneaux))


def _message(m: dict, index: int) -> None:
    assistant = m["role"] == "assistant"
    with st.container(key=f"tour_{m['role']}_{index}"):
        with st.chat_message(m["role"], avatar=LOGO_SFAR if assistant else ":material/person:"):
            if assistant:
                st.caption("Assistant RFE · " + ETIQUETTES.get(m.get("type"), "Réponse"))
            else:
                st.caption("Vous")
            if assistant:
                _reponse_avec_sources(m, index)
                _details(m)
            else:
                st.markdown(m["content"])


def message_erreur(e: Exception, fournisseur: str) -> str:
    """Message affiché quand le LLM échoue. Pour le LLM du groupe, pas de détail technique (l'adresse du serveur reste
    privée) mais la cause probable."""
    if fournisseur != "groupe":
        return f"Assistant indisponible : {e}"
    nom = type(e).__name__
    statut = getattr(e, "status_code", None)
    if nom in ("APIConnectionError", "APITimeoutError", "ConnectError", "ConnectTimeout"):
        cause = "le serveur du groupe ne répond pas (machine éteinte ou hors ligne)"
    elif statut in (401, 403):
        cause = "la clé du serveur du groupe est refusée (configuration à vérifier par l'administrateur)"
    elif statut in (429, 503):
        cause = "le serveur du groupe est occupé, réessayer dans un instant"
    elif statut == 404:
        cause = "le modèle configuré est introuvable sur le serveur du groupe"
    else:
        cause = f"erreur {statut or nom}"
    return f"Assistant indisponible : {cause}. Un autre LLM peut être choisi dans « Réglages du LLM »."


def afficher() -> None:
    interface.entete("RFE SFAR · Antibioprophylaxie V3.1", "Assistant RFE (chatbot)",
                     "Décrivez l’intervention et le contexte du patient pour interroger le guide d’antibioprophylaxie.")
    if not disponible():
        st.info("Le chat C8 nécessite le corpus de la RFE et le moteur de recherche. "
                "Cette installation affiche uniquement les résultats agrégés.")
        st.link_button("Consulter le guide SFAR", GUIDE, icon=":material/menu_book:")
        st.markdown(f"[Ouvrir les instructions du chat local]({interface.DEPOT}#chat-clinique)")
        return

    from sfar_rag import chat as C

    st.caption("Prototype de recherche, non destiné à la décision clinique. Relisez toujours les passages cités.")
    with st.container(horizontal=True, horizontal_alignment="left"):
        reglages = st.empty()
        infos = st.empty()
        st.link_button("Lire la RFE", GUIDE, icon=":material/menu_book:")
    with infos.popover("À propos du prototype", icon=":material/info:"):
        st.markdown("Le chat reprend la recherche C8 du système évalué, avec un prompt dérivé de P02. Avant la "
            "recherche, la demande est rattachée à un acte du guide : le LLM décrit l'acte en termes chirurgicaux, "
            "choisit la spécialité puis l'acte dans les listes de la RFE (« rhizarthrose » : chirurgie de la main), "
            "et la recherche porte sur la question puis sur cet acte. Le rattachement, les demandes de "
            "précision et le dialogue sur plusieurs messages n'ont pas été évalués sur les "
            "benchmarks : les chiffres du tableau de bord ne s'appliquent pas directement à ses réponses. "
            "Le LLM choisi ici n'est pas non plus forcément celui des résultats (Qwen 3.8-27B).")

    with reglages.popover("Réglages du LLM", icon=":material/tune:"):
        c1, c2 = st.columns(2)
        options = fournisseurs()
        choix = c1.selectbox("LLM", list(options), key="chat_llm")
        fournisseur, defaut = options[choix]
        groupe = llm_groupe() if fournisseur == "groupe" else None
        if groupe:
            # modèles listés dans les secrets : menu fermé (un seul modèle : menu grisé)
            modele = c2.selectbox("Modèle", groupe["modeles"], key="chat_modele_groupe",
                                  disabled=len(groupe["modeles"]) == 1)
        else:
            modele = c2.text_input("Modèle", value=defaut, key=f"chat_modele_{fournisseur}")
        base_url, cle = None, None
        if groupe:
            # adresse et clé lues dans les secrets, jamais affichées ni modifiables
            base_url, cle = groupe["url"], groupe["cle"]
            st.caption("Serveur partagé du groupe, configuré par l'administrateur : rien à saisir. "
                       "Une seule réponse est rédigée à la fois ; s'il ne répond pas, choisir un autre LLM.")
        elif fournisseur == "mistral":
            terminal = bool(os.environ.get("MISTRAL_API_KEY"))
            if terminal:
                st.caption("Une clé API Mistral est lue dans le terminal. Une clé saisie ci-dessous la remplace "
                           "pour cette session.")
            cle = st.text_input("Remplacer la clé API Mistral (facultatif)" if terminal else "Clé API Mistral",
                                type="password", key="chat_cle",
                                help="Gardée en mémoire le temps de la session, jamais écrite dans un fichier. "
                                     "Ou, avant de lancer : read -s MISTRAL_API_KEY && export MISTRAL_API_KEY")
            cle = cle.strip() or None
        elif fournisseur == "ollama":
            base_url = st.text_input("Adresse Ollama", value="http://localhost:11434/v1", key="chat_ollama")
        else:
            base_url = st.text_input("Adresse du serveur (…/v1)", value="http://localhost:8000/v1", key="chat_url")
            cle = st.text_input("Clé (si besoin)", type="password", key="chat_cle_autre")
        temperature = st.slider("Température", 0.0, 1.0, 0.2, 0.1, key="chat_temp")
        st.markdown(
            "À chaque message, le chat trie d'abord l'intention. Une salutation, un remerciement, un message hors "
            "sujet ou inapproprié reçoit une réponse automatique, sans recherche. Pour une question "
            "d'antibioprophylaxie, la recherche C8 retrouve les passages de la RFE, puis le LLM répond en les citant. "
            "Si la conduite dépend d'un élément non donné (allergie, âge, poids, geste "
            f"exact, colonisation…), il le demande d'abord ; après {C.MAX_QUESTIONS} questions, il répond par cas.")

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []
    msgs = st.session_state.chat_messages

    if msgs and st.button("Nouvelle conversation", key="chat_reset", icon=":material/add_comment:"):
        st.session_state.chat_messages = []
        st.rerun()

    for index, m in enumerate(msgs):
        _message(m, index)

    if not msgs:
        with st.container(key="questions_guide"):
            st.subheader("Explorer le guide par thème")
            for col, (theme, exemple) in zip(st.columns(len(EXEMPLES)), EXEMPLES):
                if col.button(f"**{theme}**\n\n{exemple}", key=f"chat_ex_{theme}", width="stretch"):
                    st.session_state.chat_a_envoyer = exemple
                    st.rerun()

    question = st.chat_input("Votre question sur l’antibioprophylaxie…", key="chat_input") or st.session_state.pop("chat_a_envoyer", None)
    if not question:
        return
    msgs.append({"role": "user", "content": question})
    rapide = C.tri_rapide([{"role": m["role"], "content": m["content"], "type": m.get("type")} for m in msgs])
    if rapide:  # réponse automatique, sans LLM ni recherche
        msgs.append({"role": "assistant", "content": rapide["reponse"], "type": "conversation"})
        st.rerun()
    if fournisseur == "mistral" and not (cle or os.environ.get("MISTRAL_API_KEY")):
        msgs.pop()
        st.warning("Clé API Mistral manquante : l'indiquer dans « Réglages du LLM ».")
        return
    _message(msgs[-1], len(msgs) - 1)
    with st.chat_message("assistant", avatar=LOGO_SFAR):
        try:
            c8 = _recherche()
        except Exception as e:
            msgs.pop()
            st.error(f"Assistant indisponible : {e}")
            return

        with st.spinner("Recherche dans la RFE et rédaction de la réponse…"):
            try:
                echange = [{"role": m["role"], "content": m["content"], "type": m.get("type")} for m in msgs]
                client = client_groupe(groupe) if groupe else C.client_llm(fournisseur, base_url, cle)
                tour = C.repondre(c8, client, modele, echange,
                                  temperature=temperature, exemples=_exemples_p02(), catalogue=_catalogue())
            except Exception as e:  # erreur du LLM (clé, réseau, modèle inconnu…)
                msgs.pop()
                st.error(message_erreur(e, fournisseur))
                return
        m = {"role": "assistant", "content": tour.texte, "type": tour.type, "requete": tour.requete,
             "passages": tour.passages, "actes": tour.actes}
        msgs.append(m)
        st.rerun()
