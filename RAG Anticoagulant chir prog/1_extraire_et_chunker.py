"""
Étape 1 : extraction + découpage (chunking) d'une RFE SFAR en unités de sens.

Entrée  : le PDF de la RFE, ou le texte déjà extrait (.txt)
Sorties (dossier sortie/) :
  - texte_brut.txt          texte nettoyé (en-têtes de page retirés)
  - chunks.jsonl            une unité de sens par ligne, avec ses métadonnées
  - chunks_lisible.md       la même chose en version lisible, pour relecture
  - dependances_auto.csv    les liens détectés automatiquement, pour relecture

Les liens de dépendance validés à la main sont dans corrections_manuelles.csv (lignes « dependance ») :
c'est le fichier à corriger / compléter. Relancer ce script après modification.

Usage :
    python 1_extraire_et_chunker.py donnees/RFE_anticoagulants_2026.txt
    python 1_extraire_et_chunker.py ma_rfe.pdf          (nécessite : pip install pymupdf)
"""

import csv
import json
import re
import sys
from pathlib import Path

DOSSIER = Path(__file__).resolve().parent
SORTIE = DOSSIER / "sortie"
CORRECTIONS = DOSSIER / "corrections_manuelles.csv"   # dépendances et fiches validées à la main

SOURCE = "RFE GIHP/SFAR 2026 - Gestion des anticoagulants pour une procédure invasive programmée"
TAILLE_CIBLE = 1500   # caractères visés pour un morceau d'argumentaire ou d'annexe
TAILLE_MAX = 2500     # au-delà, un paragraphe est coupé entre deux phrases

SPECIALITES_ANNEXE = {     # intitulé dans le document -> code court utilisé dans les identifiants
    "Anesthésie loco-régionale": "ALR",
    "Radiologie Interventionnelle": "RADIO",
    "Rhumatologie": "RHUMATO",
    "Procédures invasives cardiologiques": "CARDIO",
    "Chirurgie thoracique et cardio-vasculaire": "THORACIQUE",
    "Procédures invasives en Chirurgie Orale": "ORALE",
    "Chirurgie ORL": "ORL",
    "Procédures endoscopiques": "ENDOSCOPIE",
    "Chirurgie viscérale": "VISCERALE",
    "Chirurgie proctologique": "PROCTO",
    "Procédures gynécologiques": "GYNECO",
    "Procédures urologiques": "URO",
    "Chirurgie plastique, reconstructrice et esthétique": "PLASTIQUE",
    "Chirurgie orthopédique": "ORTHO",
    "Neurochirurgie": "NEUROCHIR",
}

RE_GRADE = re.compile(r"^(1\+|1-|2\+|2-)\s+(Fort|Faible|Modéré|Relativement fort)\s*$")
RE_ACCORD = re.compile(r"^(Fort|Faible|Modéré|Relativement fort)\s*$")
RE_RECO = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,2})\s+(?=[A-ZÀ-Ý\-])")


# ---------------------------------------------------------------------------
# 1. Extraction et nettoyage
# ---------------------------------------------------------------------------

def lire_source(chemin: Path) -> str:
    if chemin.suffix.lower() == ".pdf":
        import pymupdf  # pip install pymupdf
        with pymupdf.open(chemin) as doc:
            return "\n\n".join(page.get_text() for page in doc)
    return chemin.read_text(encoding="utf-8")


def nettoyer(texte: str):
    """Retire les en-têtes / numéros de page. Renvoie [(page, ligne), ...]."""
    lignes = texte.splitlines()
    sortie = []
    page = 1
    for i, ligne in enumerate(lignes):
        # \x02 = trait d'union de coupure mal converti par l'extraction PDF
        l = ligne.replace("\x02", "-").replace("\u00ad", "-").rstrip()
        m = re.match(r"^Version du \d+ \w+ \d{4} (\d+)$", l)
        if m:
            page = int(m.group(1))
            continue
        # numéro de page seul, juste après un saut de page (ligne vide)
        if re.fullmatch(r"\d{1,3}", l) and i > 0 and not lignes[i - 1].strip():
            page = int(l)
            continue
        if not l.strip():
            continue
        sortie.append((page, l.strip()))
    return sortie


# ---------------------------------------------------------------------------
# 2. Repérage des grandes parties du document
# ---------------------------------------------------------------------------

def index_ligne(lignes, motif, debut=0, exact=False):
    for i in range(debut, len(lignes)):
        t = lignes[i][1]
        if (t == motif) if exact else t.startswith(motif):
            return i
    raise ValueError(f"Repère introuvable : {motif!r}")


def decouper_parties(lignes):
    i_intro = index_ligne(lignes, "Introduction", exact=True)
    i_def = index_ligne(lignes, "Définitions", i_intro, exact=True)
    i_q1 = index_ligne(lignes, "Question 1 :", i_def)
    i_synth = index_ligne(lignes, "Tableaux de synthèse", i_q1)
    i_annexe = index_ligne(lignes, "Classification du risque hémorragique des procédures invasives", i_synth)

    # Questions : du "Question N :" au suivant
    debuts = [i for i in range(i_q1, i_synth) if re.match(r"^Question \d+ :", lignes[i][1])]
    questions = []
    for k, d in enumerate(debuts):
        f = debuts[k + 1] if k + 1 < len(debuts) else i_synth
        questions.append(lignes[d:f])

    return {
        "introduction": lignes[i_intro + 1:i_def - 1],      # -1 : ligne "Argumentaire" avant "Définitions"
        "definitions": lignes[i_def + 1:i_q1],
        "questions": questions,
        "annexe": lignes[i_annexe:],
        # La partie "Tableaux / Figures / Synthèse" (pages 62-78) reprend des recommandations
        # déjà présentes : elle est volontairement ignorée pour éviter les doublons.
    }


# ---------------------------------------------------------------------------
# 3. Outils de découpage du texte courant
# ---------------------------------------------------------------------------

def joindre(lignes_txt):
    return re.sub(r"\s+", " ", " ".join(lignes_txt)).strip()


def separer_references(bloc):
    """Coupe un bloc au mot 'Références'. Renvoie (corps, {numéro: référence})."""
    for i, (_, t) in enumerate(bloc):
        if t.startswith("Références") and len(t) < 15:
            corps, refs_lignes = bloc[:i], bloc[i + 1:]
            break
    else:
        return bloc, {}
    refs, courant = {}, None
    for _, t in refs_lignes:
        m = re.match(r"^\[(\d+)\]\s*(.*)", t)
        if m:
            courant = int(m.group(1))
            refs[courant] = m.group(2)
        elif courant is not None:
            refs[courant] += " " + t
    return corps, refs


def paragraphes(bloc):
    """Regroupe des lignes en paragraphes (heuristique sur la ponctuation de fin de ligne)."""
    paras, courant = [], []
    for page, t in bloc:
        debut_para = (
            not courant
            or re.match(r"^(Tableau|Figure) \d+", t)
            or (courant[-1][1].endswith((".", ":", "?")) and re.match(r"^[A-ZÀ-Ý\-•]", t))
        )
        if debut_para and courant:
            paras.append(courant)
            courant = []
        courant.append((page, t))
    if courant:
        paras.append(courant)
    return paras


def couper_phrases(texte, taille):
    phrases = re.split(r"(?<=[.;])\s+(?=[A-ZÀ-Ý])", texte)
    morceaux, cur = [], ""
    for p in phrases:
        if cur and len(cur) + len(p) > taille:
            morceaux.append(cur.strip())
            cur = ""
        cur += " " + p
    if cur.strip():
        morceaux.append(cur.strip())
    return morceaux


def empaqueter(paras):
    """Assemble des paragraphes entiers en morceaux de ~TAILLE_CIBLE caractères."""
    morceaux, cur, pages = [], "", set()
    for para in paras:
        txt = joindre(t for _, t in para)
        pg = {p for p, _ in para}
        # un tableau ou une figure démarre toujours un nouveau morceau
        if re.match(r"^(Tableau|Figure) \d+", txt) and cur:
            morceaux.append((cur.strip(), pages))
            cur, pages = "", set()
        if len(txt) > TAILLE_MAX:
            if cur:
                morceaux.append((cur.strip(), pages))
                cur, pages = "", set()
            for m in couper_phrases(txt, TAILLE_CIBLE):
                morceaux.append((m, pg))
            continue
        if cur and len(cur) + len(txt) > TAILLE_CIBLE:
            morceaux.append((cur.strip(), pages))
            cur, pages = "", set()
        cur += ("\n" if len(txt) > 80 or len(cur) > 0 and len(cur.splitlines()[-1]) > 80 else " ") + txt
        pages |= pg
    if cur.strip():
        morceaux.append((cur.strip(), pages))
    return morceaux


def refs_citees(texte, refs):
    nums = set()
    for groupe in re.findall(r"\[([\d,\s\-–]+)\]", texte):
        for part in re.split(r",", groupe):
            part = part.strip()
            m = re.match(r"(\d+)\s*[-–]\s*(\d+)", part)
            if m:
                nums.update(range(int(m.group(1)), int(m.group(2)) + 1))
            elif part.isdigit():
                nums.add(int(part))
    return [f"[{n}] {refs[n]}" for n in sorted(nums) if n in refs]


# ---------------------------------------------------------------------------
# 4. Découpage d'une question : recommandations + argumentaire
# ---------------------------------------------------------------------------

def niveau_sous_titre(t):
    if t.startswith("Patients"):
        return 1
    if t.startswith("Procédures"):
        return 2
    return 0


def analyser_question(bloc):
    num_q = int(re.match(r"^Question (\d+)", bloc[0][1]).group(1))

    # titre : jusqu'au point d'interrogation
    i = 0
    titre = []
    while i < len(bloc):
        titre.append(bloc[i][1])
        i += 1
        if titre[-1].endswith("?"):
            break
    titre = re.sub(r"^Question \d+ :\s*", "", joindre(titre))
    # lignes "Coordonnée par ..." (peuvent tenir sur 2 lignes)
    if i < len(bloc) and bloc[i][1].startswith("Coordonnée"):
        i += 1
        while i < len(bloc) and not re.match(r"^(Grade|Patients|Procédures|Argumentaire|Déterminants|AOD|AVK|Gestion|Prise en charge)", bloc[i][1]) and not RE_RECO.match(bloc[i][1]):
            i += 1
    reste = bloc[i:]

    corps, refs = separer_references(reste)

    # zone des recommandations : du premier "Grade Accord" au "Argumentaire" suivant
    i_grade = next((k for k, (_, t) in enumerate(corps) if t.startswith("Grade Accord") or t.endswith("Grade Accord")), None)
    if i_grade is None:  # cas d'un sous-titre directement avant le tableau
        i_grade = 0
    # le sous-titre peut précéder "Grade Accord" (Q11) ou être sur la même ligne (Q5)
    debut_zone = i_grade
    while debut_zone > 0 and not corps[debut_zone - 1][1].startswith("Argumentaire") and not corps[debut_zone - 1][1].endswith((".", "?")):
        debut_zone -= 1
    fin_zone = next((k for k in range(i_grade + 1, len(corps)) if corps[k][1].startswith("Argumentaire")), len(corps))
    zone = corps[debut_zone:fin_zone]
    argumentaire = corps[:debut_zone] + corps[fin_zone:]
    argumentaire = [(p, t) for p, t in argumentaire if not t.startswith("Argumentaire")]

    recos, notes, figure = [], [], []
    chemin = []                 # sous-titres courants
    cur = None                  # recommandation en cours
    ferme = True                # la reco en cours a-t-elle reçu son grade ?
    dernier_etait_sous_titre = False
    attente_avis = 0            # 'Avis' -> 'd’experts' -> accord
    derniere_etait_note = False

    for page, t in zone:
        t = re.sub(r"\s*Grade Accord( Grade)?\s*$", "", t).strip()
        if not t or t in ("Grade", "Grade Accord"):
            continue
        if figure:                                   # une figure termine la zone des recos
            figure.append((page, t))
            continue
        if re.match(r"^(Figure|Tableau) \d+", t):
            figure.append((page, t))
            continue
        if t.startswith(("*", "#")):
            notes.extend(n.strip() for n in re.split(r"\s(?=# )", t))
            derniere_etait_note = True
            continue
        if derniere_etait_note and re.match(r"^[a-zà-ÿ0-9]", t):
            # suite d'une note de bas de tableau sur plusieurs lignes
            morceaux = re.split(r"\s(?=# )", t)
            notes[-1] += " " + morceaux[0]
            notes.extend(m.strip() for m in morceaux[1:])
            continue
        derniere_etait_note = False
        m_grade = RE_GRADE.match(t)
        if m_grade and cur:
            cur["grade"], cur["accord"] = m_grade.group(1), m_grade.group(2)
            ferme = True
            continue
        if t.startswith("Avis") and cur:
            attente_avis = 1
            reste_avis = t[len("Avis"):].strip()
            if reste_avis.startswith("d’experts"):
                attente_avis = 2
                reste_avis = reste_avis[len("d’experts"):].strip()
            if reste_avis and RE_ACCORD.match(reste_avis):
                cur["grade"], cur["accord"] = "Avis d’experts", reste_avis
                ferme, attente_avis = True, 0
            continue
        if attente_avis == 1 and t.startswith("d’experts"):
            attente_avis = 2
            continue
        if attente_avis == 2 and RE_ACCORD.match(t):
            cur["grade"], cur["accord"] = "Avis d’experts", t
            ferme, attente_avis = True, 0
            continue

        m_reco = RE_RECO.match(t)
        if m_reco and m_reco.group(1).split(".")[0] == str(num_q):
            cur = {
                "num": m_reco.group(1),
                "lignes": [t[m_reco.end():]],
                "pages": {page},
                "sous_titres": list(chemin),
                "grade": None,
                "accord": None,
            }
            recos.append(cur)
            ferme = False
            dernier_etait_sous_titre = False
            continue

        # suite d'un sous-titre coupé en deux lignes (« ... (hors cas » / « complexes) »)
        if dernier_etait_sous_titre and re.match(r"^[a-zà-ÿ]", t):
            chemin[-1] = chemin[-1] + " " + t
            continue

        # ligne qui commence en minuscule, par un tiret ou une puce : suite de la reco
        if cur and (not ferme or re.match(r"^[a-zà-ÿ\-•(]", t)):
            cur["lignes"].append(t)
            cur["pages"].add(page)
            continue

        # sinon : sous-titre
        if dernier_etait_sous_titre and niveau_sous_titre(t) != 2:
            chemin[-1] = chemin[-1] + " " + t
        else:
            niv = niveau_sous_titre(t)
            if niv == 1:
                chemin = [t]
            elif niv == 2:
                chemin = chemin[:1] + [t] if chemin and niveau_sous_titre(chemin[0]) == 1 else [t]
            else:
                chemin = [t]
        dernier_etait_sous_titre = True

    for r in recos:
        r["texte"] = joindre(r.pop("lignes"))
        # notes de bas de tableau : rattachées aux recos portant le même symbole
        symboles_reco = set(re.findall(r"[*#]", r["texte"] + " ".join(r["sous_titres"])))
        r["notes"] = [n for n in notes if n[0] in symboles_reco]
        r["sous_titres"] = [s.rstrip(" :*#").strip() for s in r["sous_titres"]]

    return {
        "num": num_q,
        "titre": titre,
        "recos": recos,
        "figure": figure,
        "argumentaire": argumentaire,
        "refs": refs,
    }


# ---------------------------------------------------------------------------
# 5. Annexes : classification du risque hémorragique par spécialité
# ---------------------------------------------------------------------------

def analyser_annexe(bloc):
    positions = []
    debut = 0
    for spec in SPECIALITES_ANNEXE:
        for k in range(debut, len(bloc)):
            if bloc[k][1] == spec or bloc[k][1].startswith(spec + " ") and len(bloc[k][1]) < len(spec) + 5:
                positions.append((k, spec))
                debut = k + 1
                break
    sections = [("Généralités", bloc[1:positions[0][0]])]
    for n, (k, spec) in enumerate(positions):
        f = positions[n + 1][0] if n + 1 < len(positions) else len(bloc)
        sections.append((spec, bloc[k + 1:f]))
    return sections


# ---------------------------------------------------------------------------
# 6. Dépendances
# ---------------------------------------------------------------------------

def dependances_auto(questions):
    """Règles simples, à relire : elles ne remplacent pas l'œil du clinicien."""
    deps = []
    for q in questions:
        nums = [r["num"] for r in q["recos"]]
        for k, r in enumerate(q["recos"]):
            rid = f"R{r['num']}"
            t = r["texte"]
            parties = r["num"].split(".")
            # 10.6.1 -> 10.6 (phrase d'introduction "selon les modalités suivantes :")
            if len(parties) == 3:
                parent = ".".join(parties[:2])
                if parent in nums:
                    deps.append((rid, f"R{parent}", "condition", "auto", "sous-recommandation d'une recommandation-chapeau"))
                elif t.startswith("-") and k > 0:
                    deps.append((rid, f"R{nums[k - 1]}", "condition", "auto", "suite de la phrase de la recommandation précédente"))
            # "Si ...", "Dans les autres cas", "Dans les situations où" -> reco précédente
            if k > 0 and re.match(r"^(Si |S’il|Dans les autres cas|Dans les situations où)", t) and len(parties) < 3:
                deps.append((rid, f"R{nums[k - 1]}", "condition", "auto", f"commence par « {t.split(',')[0][:40]} »"))
            # renvoi au chapitre insuffisance rénale
            if "*" in t and any("insuffisance rénale" in n for n in r["notes"]):
                deps.append((rid, "Q10", "renvoi", "auto", "note : en cas d'insuffisance rénale, se référer à la question 10"))
            for m in re.findall(r"question (\d+)", t, flags=re.I):
                if int(m) != q["num"]:
                    deps.append((rid, f"Q{m}", "renvoi", "auto", "renvoi explicite dans le texte"))
    return deps


def lire_corrections(chemin, categorie):
    """Lignes de corrections_manuelles.csv pour une catégorie (dependance, fiche ou inclusion)."""
    if not chemin.exists():
        return []
    # utf-8-sig : accepte le fichier tel qu'Excel l'enregistre en « CSV UTF-8 »
    with chemin.open(encoding="utf-8-sig") as f:
        return [{k: (v or "").strip() for k, v in row.items() if k}
                for row in csv.DictReader(f, delimiter=";")
                if (row.get("categorie") or "").strip() == categorie and (row.get("source") or "").strip()]


def lire_dependances_manuelles(chemin):
    ajouts, suppressions = [], set()
    for row in lire_corrections(chemin, "dependance"):
        cle = (row["source"], row["cible"])
        if row.get("action", "").lower() == "supprimer":
            suppressions.add(cle)
        else:
            ajouts.append((cle[0], cle[1], row["type"], "manuel", row.get("justification", "")))
    return ajouts, suppressions
    # utf-8-sig : accepte le fichier tel qu'Excel l'enregistre en « CSV UTF-8 »
    with chemin.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, delimiter=";"):
            if not row.get("source") or row["source"].startswith("#"):
                continue
            cle = (row["source"].strip(), row["cible"].strip())
            if row.get("action", "").strip().lower() == "supprimer":
                suppressions.add(cle)
            else:
                ajouts.append((cle[0], cle[1], row["type"].strip(), "manuel", row.get("justification", "").strip()))
    return ajouts, suppressions


# ---------------------------------------------------------------------------
# 7. Assemblage des chunks
# ---------------------------------------------------------------------------

def construire_chunks(parties):
    chunks = []

    def ajouter(id_, type_, titre, texte, pages, **meta):
        chunks.append({
            "id": id_,
            "type": type_,
            "source": SOURCE,
            "titre": titre,
            "texte": texte,
            "pages": sorted(pages),
            **meta,
        })

    intro, _ = separer_references(parties["introduction"])
    for n, (txt, pg) in enumerate(empaqueter(paragraphes(intro)), 1):
        ajouter(f"INTRO-{n}", "introduction", "Introduction et méthodologie", txt, pg)

    corps, refs = separer_references(parties["definitions"])
    ajouter("DEF-1", "definition", "Définitions : risque hémorragique des procédures et procédures neuraxiales",
            joindre(t for _, t in corps), {p for p, _ in corps})

    questions = [analyser_question(b) for b in parties["questions"]]
    for q in questions:
        for r in q["recos"]:
            ajouter(
                f"R{r['num']}", "recommandation", f"Question {q['num']} : {q['titre']}", r["texte"], r["pages"],
                question=q["num"], numero=r["num"], sous_titres=r["sous_titres"],
                grade=r["grade"], accord=r["accord"], notes=r["notes"],
            )
        if q["figure"]:
            ajouter(f"Q{q['num']}-FIG", "figure", f"Question {q['num']} : {q['titre']}",
                    joindre(t for _, t in q["figure"]), {p for p, _ in q["figure"]}, question=q["num"])
        for n, (txt, pg) in enumerate(empaqueter(paragraphes(q["argumentaire"])), 1):
            ajouter(f"Q{q['num']}-ARG-{n}", "argumentaire", f"Question {q['num']} : {q['titre']}", txt, pg,
                    question=q["num"], references=refs_citees(txt, q["refs"]))

    for spec, bloc in analyser_annexe(parties["annexe"]):
        corps, refs = separer_references(bloc)
        corps = retirer_auteurs(corps)
        slug = SPECIALITES_ANNEXE.get(spec, "GENERAL")
        for n, (txt, pg) in enumerate(empaqueter([[l] for l in corps]), 1):
            ajouter(f"ANX-{slug}-{n}", "annexe",
                    f"Annexe - Classification du risque hémorragique des procédures - {spec}", txt, pg,
                    specialite=spec, references=refs_citees(txt, refs))

    for f in lire_fiches(CORRECTIONS):
        ajouter(f"FICHE-{f['id']}", "fiche",
                f"Annexe - Classification du risque hémorragique des procédures - {f['specialite']}",
                f["texte"], f["pages"], specialite=f["specialite"], rubrique=f["rubrique"], risque=f["risque"],
                synonymes=f["synonymes"], statut=f["statut"])

    return chunks, questions


def retirer_auteurs(corps):
    """Correction 3 : retire la liste des auteurs (« Pour la Société ... : nom, service, ville ») placée
    avant le tableau d'une annexe. Elle n'apporte rien à la recherche et brouille l'embedding du chunk."""
    k = next((i for i, (_, t) in enumerate(corps) if "Classement" in t), None)
    if k is None or not any(t.lstrip().startswith("Pour ") for _, t in corps[:k + 1]):
        return corps
    page, ligne = corps[k]
    return [(page, ligne[ligne.index("Classement"):])] + corps[k + 1:]


def lire_fiches(chemin):
    """Correction 3 : fiches de classification restructurées à la main (une ligne de tableau = une fiche,
    colonne de risque écrite en clair). Lignes « fiche » de corrections_manuelles.csv."""
    fiches = []
    for row in lire_corrections(chemin, "fiche"):
        r = {"id": row["source"], "note": row["justification"],
             **{k: row[k] for k in ("specialite", "rubrique", "risque", "procedures", "synonymes", "pages", "statut")}}
        bornes = [int(x) for x in r["pages"].split("-") if x.strip().isdigit()]
        pages = set(range(bornes[0], bornes[-1] + 1)) if bornes else set()
        texte = (f"{r['rubrique']} : procédures à risque hémorragique {r['risque']}. "
                 f"Procédures concernées : {r['procedures']}.")
        if r["note"]:
            texte += f" {r['note']}"
        fiches.append({**r, "texte": texte, "pages": pages,
                       "synonymes": [x.strip() for x in r["synonymes"].split(",") if x.strip()]})
    return fiches


def texte_a_embedder(c):
    """Texte réellement vectorisé : en-tête de contexte + contenu.
    Le grade et l'accord n'y figurent PAS, pour qu'ils ne pèsent pas sur la recherche."""
    entete = [c["source"], c["titre"]] + c.get("sous_titres", [])
    prefixe = {"recommandation": f"Recommandation {c.get('numero', '')}", "argumentaire": "Argumentaire",
               "figure": "Figure", "annexe": "", "definition": "", "introduction": "",
               "fiche": "Classification du risque hémorragique"}[c["type"]]
    texte = " > ".join(e for e in entete if e) + "\n" + (prefixe + " : " if prefixe else "") + c["texte"]
    if c.get("synonymes"):   # fiches : termes courants ajoutés au texte vectorisé seulement
        texte += "\nTermes associés : " + ", ".join(c["synonymes"])
    return texte


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    SORTIE.mkdir(exist_ok=True)

    lignes = nettoyer(lire_source(Path(sys.argv[1])))
    (SORTIE / "texte_brut.txt").write_text("\n".join(t for _, t in lignes), encoding="utf-8")

    chunks, questions = construire_chunks(decouper_parties(lignes))
    ids = {c["id"] for c in chunks}

    auto = dependances_auto(questions)
    ajouts, suppressions = lire_dependances_manuelles(CORRECTIONS)
    deps = [d for d in auto if (d[0], d[1]) not in suppressions]
    deja = {(d[0], d[1]) for d in deps}
    deps += [d for d in ajouts if (d[0], d[1]) not in deja]

    with (SORTIE / "dependances_auto.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["source", "cible", "type", "origine", "justification"])
        w.writerows(auto)

    inconnues = [d for d in deps if d[0] not in ids or (not d[1].startswith("Q") and d[1] not in ids)]
    for d in inconnues:
        print(f"ATTENTION : lien vers un identifiant inconnu ignoré : {d}")
    deps = [d for d in deps if d not in inconnues]

    par_source = {}
    for src, cible, typ, origine, justif in deps:
        par_source.setdefault(src, []).append({"cible": cible, "type": typ, "origine": origine, "justification": justif})
    for c in chunks:
        c["dependances"] = par_source.get(c["id"], [])
        c["texte_embedding"] = texte_a_embedder(c)

    with (SORTIE / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    with (SORTIE / "chunks_lisible.md").open("w", encoding="utf-8") as f:
        f.write(f"# Chunks - {SOURCE}\n\n{len(chunks)} unités\n\n")
        for c in chunks:
            f.write(f"## {c['id']} ({c['type']}, p. {', '.join(map(str, c['pages']))})\n\n")
            f.write(f"*{c['titre']}*")
            if c.get("sous_titres"):
                f.write(" > " + " > ".join(c["sous_titres"]))
            f.write("\n\n")
            if c["type"] == "fiche":
                f.write(f"Fiche restructurée (statut : {c['statut']}) | termes associés : {', '.join(c['synonymes'])}\n\n")
            if c["type"] == "recommandation":
                if c["grade"]:
                    f.write(f"Grade : {c['grade']} | Accord : {c['accord']} (informatif)\n\n")
                else:
                    f.write("Non gradée (phrase d'introduction des sous-recommandations)\n\n")
            f.write(c["texte"] + "\n\n")
            for n in c.get("notes", []):
                f.write(f"> Note : {n}\n\n")
            for d in c["dependances"]:
                f.write(f"- Lien **{d['type']}** -> {d['cible']} ({d['origine']} : {d['justification']})\n")
            f.write("\n")

    from collections import Counter
    print(f"{len(chunks)} chunks écrits dans {SORTIE}")
    for typ, n in Counter(c["type"] for c in chunks).items():
        print(f"  {typ:15} {n}")
    print(f"  liens de dépendance : {len(deps)} ({len(auto)} auto, {len(ajouts)} manuels, {len(suppressions)} supprimés)")
    sans_grade = [c["id"] for c in chunks if c["type"] == "recommandation" and not c["grade"]]
    if sans_grade:
        print(f"  recommandations sans grade détecté (à vérifier) : {', '.join(sans_grade)}")


if __name__ == "__main__":
    main()
