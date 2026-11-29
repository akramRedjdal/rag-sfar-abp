# rag-sfar-abp

Assistant de réponse aux questions d'antibioprophylaxie chirurgicale, fondé sur les recommandations de la Société
française d'anesthésie et de réanimation (SFAR). Projet du groupe 2 du Datathon SFAR 2026.

Ce dépôt compare, dans les mêmes conditions, plusieurs façons de construire un RAG sur cette recommandation, et mesure
ce que le RAG apporte au LLM sur trois jeux de questions.

## Le problème

La SFAR publie des recommandations formalisées d'experts (RFE) sur l'antibioprophylaxie : quel antibiotique donner
avant une chirurgie, à quelle dose, quand le réinjecter, que faire en cas d'allergie. La version utilisée ici est la
V3.1 (PDF de 122 pages, essentiellement des tableaux : une ligne par type de chirurgie).

Un modèle de langage (LLM) interrogé seul répond mal à ces questions : il ne connaît pas le texte exact de la RFE.
Ce projet construit un système de type RAG (retrieval-augmented generation) : pour chaque question, il retrouve les
passages pertinents de la RFE, puis demande au LLM de répondre uniquement à partir de ces passages, en les citant.

## Ce que fait le système retenu

1. Lecture du PDF avec PyMuPDF, qui reconstruit les tableaux.
2. Découpage du guide en fiches : une fiche par ligne de tableau, avec les en-têtes de colonnes et l'encadré
   « allergie » de la spécialité.
3. Recherche des fiches utiles pour la question. La méthode retenue, appelée C8, combine une recherche par mots,
   une recherche par sens et un modèle qui reclasse les meilleurs candidats. Elle vérifie aussi que chaque élément
   clinique de la question (allergie, obésité, pédiatrie…) est couvert par au moins un passage.
4. Génération de la réponse par le LLM avec un prompt court (appelé P02) : des règles de réponse et cinq exemples.

Le nom C8 vient d'une série de configurations de recherche numérotées de C0 à C10, de la plus simple à la plus
complète.

## Ce qui vient d'autres dépôts

Ce projet s'appuie sur le travail d'autres membres de l'équipe. Trois briques ne sont pas développées ici et leur code
n'est pas recopié dans ce dépôt : elles sont liées comme sous-modules git dans `external/` et s'installent depuis leur
propre dépôt, à une version fixée (un commit précis).
Les résultats restent ainsi reproductibles même si ces dépôts évoluent.

| Brique | Rôle dans ce projet | Dépôt d'origine | Version utilisée |
|---|---|---|---|
| Moteur de recherche C8 (paquet `rag_sfar`) | recherche du système retenu, découpage « structure SFAR », recherche par mots (BM25) | [timothim/sfar-rag-datathon](https://github.com/timothim/sfar-rag-datathon) | `88df9af` |
| Approche arbre (paquet `sfar_arbre`) | fiches d'actes issues d'un arbre de décision, comparées au système retenu | [SamuelAnsel/datathon-sfar-rag](https://github.com/SamuelAnsel/datathon-sfar-rag) | `7d46b77` |
| Évaluateur commun et juge (paquet `sfar_evaluator`) | format commun des réponses et notation par un LLM, utilisés par toute l'équipe | [Chichou118/AlpaRagSfar](https://github.com/Chichou118/AlpaRagSfar), dossier `benchmark_evaluator` | `eabcefc` |

Les exemples du prompt P02 sont tirés du benchmark historique
[tomboulier/antibioprophylaxie-LLM-benchmark](https://github.com/tomboulier/antibioprophylaxie-LLM-benchmark).

Ce dépôt apporte la lecture du PDF avec PyMuPDF et la reconstruction des tableaux, le découpage en une fiche par ligne
de tableau, le branchement de la recherche C8 sur ces fiches, les prompts, les conditions de comparaison (LLM seul,
passages de référence), la comparaison des composants un par un, la notation sans LLM des cas simulés et des questions
chiffrées, et l'analyse des erreurs. Le détail et les licences de chaque brique sont dans `ATTRIBUTION.md`.

## Résultats

Trois jeux de questions ont servi à l'évaluation :

- un benchmark de développement de 200 questions relues par des médecins, dont 29 variantes (193 évaluées) ;
- 30 cas cliniques simulés, écrits par un anesthésiste ;
- 62 questions à réponses chiffrées (doses, délais, molécules) : la partie antibioprophylaxie du benchmark construit
  par le groupe benchmark du datathon ([projet « Un benchmark ouvert sur trois recommandations de la SFAR »](https://datathon.sfar.org/projets/benchmark-enrichi)).

Comparaison sur ces trois jeux, avec le même LLM (Qwen 3.8-27B) et le même prompt :

| Jeu de questions | LLM seul | Système RAG | Oracle¹ |
|---|---|---|---|
| Benchmark de 200 questions | 47 % | 89 % | 79 % |
| 30 cas cliniques simulés | 53 % | 67 % | 90 % |
| 62 questions chiffrées | 45 % | 81 % | 82 % |

Sur le benchmark de 200 questions, la part de réponses comportant une erreur dangereuse pour le patient passe de 43 %
sans RAG à 7 % avec RAG. Sur les 30 cas simulés, le LLM seul prend 9 mauvaises décisions, le système RAG une seule.

Quand le système RAG échoue, c'est presque toujours parce qu'il ne retrouve pas l'acte chirurgical dans la RFE : le
clinicien écrit « rhizarthrose » ou « FOGD » là où le guide parle de « chirurgie de la main » ou d'« endoscopie
digestive haute ». Le système répond alors qu'il ne trouve pas l'information. Il n'a donné aucune mauvaise molécule
sur les cas simulés.

¹ **Oracle (passages de référence)** pour le benchmark et les cas cliniques. Le LLM reçoit les extraits attendus. Pour les 62 questions à champs, **Oracle approché (C8 guidé par la rubrique)** désigne une recherche guidée par la localisation de la réponse dans la RFE. Sur le benchmark,
elle fait moins bien que le système RAG : le passage seul, sans les en-têtes du tableau ni l'encadré allergie, ne
suffit pas au LLM.

Choix des composants, comparés un par un sur un benchmark historique de 171 questions (166 évaluées, les 5 exemples du
prompt P02 étant exclus) avec le LLM mistral-small. Le benchmark historique reprend les 171 questions d'un benchmark
public d'antibioprophylaxie ([dépôt](https://github.com/tomboulier/antibioprophylaxie-LLM-benchmark)), complétées
pendant le datathon par les preuves attendues dans la RFE V3.1. Le benchmark de développement (200 questions) en est
la version suivante : les mêmes 171 questions, dont 34 réponses de référence corrigées après relecture par des
médecins, et 29 variantes qui posent la même question autrement (par exemple « PTH » au lieu de « prothèse totale de
hanche »).

Résultats :

- lecture du PDF : PyMuPDF (78 % de réussite) devant Docling (75 %) et pdftotext (67 %) ;
- recherche : C8 est la meilleure de bout en bout (83 %). La méthode qui retrouve le plus de passages utiles
  (pdftotext + recherche par mots, 88 %) donne les moins bonnes réponses (67 %), car son texte mélange les colonnes
  des tableaux ;
- prompt : les prompts courts (78 %) font mieux qu'un raisonnement pas à pas (70 %) ou qu'une réponse détaillée (47 %).

Les réponses sont notées par un second LLM (mistral-medium) selon une grille commune au datathon : exactitude,
complétude, comportement adapté, erreur critique. Une réponse est comptée réussie si elle remplit les quatre critères.
Ce juge n'a pas été validé par des médecins. Pour les cas simulés et les questions chiffrées, la notation est faite sans
LLM, par comparaison directe avec la réponse attendue.

Tous les chiffres, run par run : `results/RESULTATS.md`. Seul ce résumé est publié : les dossiers de résultats
contiennent les questions et les réponses, qui ne sont pas distribuables.

## Configurations

Chaque résultat du tableau ci-dessus correspond à un fichier de `configs/`. Les noms suivent le schéma
`<jeu de questions>__<méthode de recherche>__<prompt>`.

| Jeu de questions | LLM seul | Système RAG (C8) | Oracle¹ |
|---|---|---|---|
| Benchmark de 200 questions | `serveur/5_bench200__aucune__P02.yaml` | `serveur/3_bench200__timothim_c8__P02.yaml` | `serveur/5_bench200__oracle__P02.yaml` |
| 30 cas cliniques simulés | `externe/obs30__aucune__P02.yaml` | `externe/obs30__timothim_c8__P02.yaml` | `externe/obs30__oracle__P02.yaml` |
| 62 questions chiffrées | `externe/tous_abp__aucune.yaml` | `externe/tous_abp__timothim_c8.yaml` | `externe/tous_abp__oracle_section.yaml` |

Pour les 62 questions chiffrées, il n'existe pas de passage de référence : la colonne de droite utilise la recherche C8
guidée par la localisation de la réponse dans la RFE (chapitre, recommandation).

Autres configurations :

| Fichier | Rôle |
|---|---|
| `serveur/1_meilleure__timothim_c8__P02.yaml` | système RAG avec Qwen sur le benchmark de 171 questions |
| `serveur/4_bench200__timothim_c10_crag__P02.yaml`, `externe/obs30__timothim_c10__P02.yaml`, `externe/obs30__c10__production.yaml` | variante C10, testée et non retenue |
| `systemes/*.yaml` | campagne de comparaison des composants (lecture du PDF × découpage × recherche × prompt), mistral-small |
| `recherche/*.yaml` | évaluation de la recherche seule, sans LLM |
| `crag_facettes.yaml` | règles de vérification des éléments cliniques (allergie, obésité, pédiatrie…), relues par une clinicienne |

Dans `systemes/` et `recherche/`, le nom indique la lecture du PDF et le découpage (`pymupdf_structure`,
`pymupdf_mots`, `pdftotext_mots`, `docling_mots`…), la méthode de recherche (`bm25`, `dense`, `hybrid`, `rerank`,
`timothim_c8`) et le prompt (`P01` à `P03`, `PEVAL`, `PTIM`).

## Organisation du dépôt

| Dossier | Contenu |
|---|---|
| `src/sfar_rag/` | code du projet : lecture du PDF, recherche, génération, export vers l'outil de notation, ligne de commande |
| (pas de dossier) | le moteur de recherche C8 s'installe avec le projet, depuis son dépôt d'origine (voir « Ce qui vient d'autres dépôts ») |
| `configs/` | une configuration par expérience, au format YAML |
| `data/` | non publié : PDF de la RFE, fichiers dérivés et jeux de questions (voir « Données ») |
| `results/` | `RESULTATS.md` (résumé publié) ; chaque expérience y écrit son dossier : configuration utilisée (`config.yaml`), réponses (`reponses.jsonl`), verdicts du juge |
| `scripts/` | notation sans LLM, rangement des résultats, génération du résumé |
| `notebooks/` | démarrage sur le serveur LibreDataHub, étapes de la lecture du PDF |
| `app/` | application Streamlit de comparaison des méthodes et chat clinique (voir « Application de comparaison » et « Chat clinique ») |
| `anticoagulants/` | prototype séparé : RAG local sur une autre RFE, la gestion des anticoagulants pour une procédure invasive programmée (GIHP/SFAR 2026), développé par un membre de l'équipe ; non branché au chat (voir « RAG anticoagulants ») |
| `external/` | sous-modules git vers les dépôts du moteur C8, de l'approche arbre et de l'évaluateur commun, fixés sur les commits utilisés (`external/README.md`) |

## Données

Le PDF de la RFE et les jeux de questions sont réservés au datathon et ne sont pas dans ce dépôt. Pour rejouer les
expériences, il faut les placer ainsi :

| Fichier | Contenu |
|---|---|
| `data/rfe-3.1/source_integrale/guide_integral.pdf` | RFE SFAR Antibioprophylaxie V3.1 |
| `data/rfe-3.1/manifest.json` | découpage du guide en blocs (pages, spécialité, population) |
| `data/benchmark/questions_validated.jsonl` | benchmark de développement de 200 questions relues |
| `data/benchmark/questions_enriched_draft.jsonl` | benchmark historique enrichi (171 questions), source des exemples du prompt P02 |
| `data/benchmark/externe/observations_abp.jsonl` et `observations_abp_regles.json` | 30 cas simulés et leur grille de correction |
| `data/benchmark/externe/tous_abp.jsonl` | 62 questions chiffrées |

Les fichiers tirés du PDF (pages en texte, guide complet en texte, index de recherche) se recréent ensuite avec
`sfar-rag donnees`.

## Installation et utilisation

Python 3.10 ou plus récent. Un processeur suffit, pas besoin de carte graphique.

```bash
git clone --recursive https://github.com/akramRedjdal/rag-sfar-abp.git && cd rag-sfar-abp
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dense,dev]"     # installe aussi le moteur C8, à la version fixée
```

`--recursive` récupère aussi les dépôts des autres membres de l'équipe, rangés dans `external/` comme sous-modules git.
L'évaluateur commun (pour noter les réponses) et l'approche arbre sont facultatifs : leur installation est décrite
dans `external/README.md`.

Sur le serveur LibreDataHub, suivre `notebooks/00_demarrage_ldh.ipynb`.

Une expérience se décrit dans un fichier de configuration :

```yaml
nom: serveur_bench200__timothim_c8__P02
corpus: pymupdf_structure
recherche: {methode: timothim_c8, k: 8}
generation: {fournisseur: ldh, modele: "load-balanced/qwen3.8-27b", prompt: P02, temperature: 0.5}
```

`recherche.methode` accepte notamment `bm25`, `dense`, `hybrid`, `timothim_c8` (le système retenu), `aucune` (LLM seul)
et `oracle` (passages de référence).

Commandes principales :

```bash
export SFAR_BENCH=data/benchmark/questions_validated.jsonl     # jeu de questions à utiliser

sfar-rag recherche configs/recherche/<fichier>.yaml   # évalue la recherche seule, sans LLM
sfar-rag lancer    configs/serveur/<fichier>.yaml     # génère les réponses
sfar-rag juger     results/<expérience> --juge mistral:mistral-medium-latest   # note les réponses

python3 scripts/eval_observations.py data/benchmark/externe/observations_abp.jsonl results/<expérience>/reponses.jsonl
python3 scripts/resume_resultats.py                   # met à jour results/RESULTATS.md
```

Le juge et les LLM distants demandent une clé d'accès. Elle se saisit dans le terminal et n'est jamais écrite dans un
fichier :

```bash
read -s MISTRAL_API_KEY && export MISTRAL_API_KEY
```

## Application de comparaison

`app/` contient une application Streamlit qui compare les méthodes : une page par jeu de questions (benchmark de développement,
30 cas simulés, 62 questions chiffrées), une page pour le choix des composants, avec des tableaux et des graphiques
par méthode, par type de question et par spécialité.

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

Elle fonctionne en deux modes :

- public : elle lit `app/donnees_publiques.json`, qui ne contient que des chiffres agrégés (taux et effectifs par
  méthode et par groupe de questions ; les groupes de moins de 5 questions sont regroupés). C'est la version publiée ;
- local : si `results/` et `data/` sont présents, dans ce dépôt ou dans le dossier indiqué par `SFAR_RACINE`, les
  chiffres sont recalculés et une page supplémentaire permet de parcourir chaque question, la réponse de chaque méthode,
  l'avis du juge et les passages envoyés au LLM. Ce contenu reste sur la machine.

Lorsque le serveur écoute sur localhost, il détecte aussi le dossier voisin `rag-sfar-abp-Datathon`. Dans **Espace local → Parcourir les questions**, sélectionner **30 cas simulés**, puis une ligne pour relire les réponses.

Après de nouvelles expériences, `python3 app/construire_donnees.py` (ou `--racine <dossier>` si les résultats sont
ailleurs) met à jour le fichier des chiffres agrégés.

Pour la publier sur Streamlit Community Cloud : nouveau déploiement depuis ce dépôt, branche `main`, fichier
`app/streamlit_app.py`. Les dépendances sont lues dans `app/requirements.txt`.

## Chat clinique

La page « Assistant RFE » de l'application (ou `app/chat.py` en plein écran) répond aux questions d'antibioprophylaxie à partir
de la RFE. La page est visible dans le menu de toutes les installations. Le dialogue nécessite la RFE (voir « Données ») et les dépendances C8.

À chaque message :

1. le message est trié. Salutation, remerciement, message hors sujet ou inapproprié (intention de nuire) reçoivent une
   réponse automatique fixe, sans recherche ni antibioprophylaxie. Les cas évidents sont reconnus sans LLM, les autres
   par le LLM. Un message d'idées suicidaires renvoie vers le 3114 ;
2. pour une question d'antibioprophylaxie, la demande est rattachée à un acte du guide (`src/sfar_rag/retrieval/actes.py`).
   Le clinicien nomme l'acte avec ses mots (« rhizarthrose », « PTEI ») là où la RFE le range sous un libellé de
   tableau. Un catalogue des actes est extrait des tableaux de la RFE ; le LLM décrit l'acte en termes chirurgicaux et
   choisit la spécialité, puis l'acte, dans ces listes fermées (il ne rédige rien d'autre). S'il hésite entre deux
   actes, l'assistant demande lequel ;
3. la recherche C8 porte sur les messages du clinicien puis sur l'acte retenu (les passages trouvés par la question
   sont toujours gardés) ; si la question parle d'allergie, l'encadré allergie de la spécialité de l'acte est placé en
   tête du contexte. Le LLM répond en citant les passages. Si la conduite dépend d'un élément non donné (allergie,
   âge, poids, geste exact, colonisation…), il le demande d'abord ; après deux questions, il répond par cas.

Chaque citation [S1], [S2]… de la réponse est cliquable : elle ouvre le passage, l'extrait de la page du guide où il se
trouve, avec le passage surligné, et un lien vers le PDF ouvert à cette page, le passage surligné dans le document
(`src/sfar_rag/guide_pdf.py`). Le PDF reste local (`data/` et `app/static/`, non publiés).

```bash
pip install -e ".[dense]"
read -s MISTRAL_API_KEY && export MISTRAL_API_KEY      # pour l'API Mistral ; ou saisie dans l'application
streamlit run app/streamlit_app.py --server.address localhost
```

Le LLM se choisit dans les réglages de l’assistant : API Mistral, Ollama en local, ou tout serveur compatible OpenAI. Le premier
message calcule les vecteurs des fiches (environ 100 s sur processeur), gardés ensuite dans `data/rfe-3.1/cache/`.
Un petit modèle local (Mistral 7B sur processeur) est lent (plusieurs minutes par message) et suit mal les consignes :
l'API Mistral ou un modèle de la taille de Qwen 3.8-27B donnent de meilleurs résultats.

### LLM partagé du groupe (chat en ligne)

Le chat en ligne peut utiliser un LLM hébergé par un membre de l'équipe (serveur compatible OpenAI, par exemple Ollama
derrière un proxy à clé). Il apparaît alors en premier dans les réglages, choisi par défaut : les utilisateurs n'ont
rien à saisir et l'adresse et la clé ne sont jamais affichées. À configurer dans les secrets de l'app Streamlit :

```toml
LLM_GROUPE_URL = "https://<machine>.<tailnet>.ts.net/v1"
LLM_GROUPE_CLE = "<clé du proxy>"
LLM_GROUPE_MODELE = "<modèle>"              # ou une liste : "gemma4:12b, gemma4:26b" (le premier par défaut)
LLM_GROUPE_NOM = "LLM du groupe"        # facultatif, libellé dans les réglages
LLM_GROUPE_REFLEXION = "none"           # facultatif : réflexion cachée coupée par défaut ("" pour la laisser)
```

Sans ces secrets, le chat fonctionne comme avant. La recherche C8 reste dans l'app : le serveur ne reçoit que les
prompts (question, extraits de la RFE, échange) et ne rédige que le texte.

Vecteurs précalculés : `python3 scripts/precalculer_vecteurs.py --depot <org/dataset>` calcule les vecteurs des
fiches à partir de `data/rfe-3.1` et les dépose dans `cache/` du dataset privé. L'app en ligne les recharge alors au
démarrage au lieu de les recalculer (~100 s après chaque mise en veille). Si le corpus ou le moteur C8 changent,
l'empreinte du fichier ne correspond plus et l'app recalcule d'elle-même.

Le chat reprend la recherche C8 du système évalué, avec un prompt dérivé de P02. Le rattachement à un acte, les demandes
de précision et le dialogue sur plusieurs messages n'ont pas été évalués sur les benchmarks. Prototype de recherche, non destiné
à la décision clinique.

## RAG anticoagulants (prototype séparé)

Le dossier `anticoagulants/` contient un second RAG, indépendant du reste du dépôt, sur la RFE GIHP/SFAR 2026 « Gestion
des anticoagulants pour une procédure invasive programmée ». Il tourne entièrement en local (Ollama, DuckDB) et a son
propre découpage, sa recherche et son évaluation sur 65 questions cliniques (non publiées). Il n'est pas branché au chat
de l'application. Installation, fonctionnement et résultats : `anticoagulants/LISEZMOI.md`.

## Limites

- Prototype de recherche, non destiné à la décision clinique. Le passage cité doit toujours être relu.
- Le juge automatique n'est pas validé médicalement ; les écarts de moins de 3 à 5 points ne sont pas significatifs.
- Les 30 cas simulés sont peu nombreux : un cas représente 3 points.
- Notation des 30 cas : depuis le 28/11, `scripts/eval_observations.py` reconnaît aussi l'abréviation « pas d'ABP ».
  Avec cette version, le LLM seul passe de 16 à 17 bonnes décisions ; les autres méthodes ne changent pas. Les
  chiffres affichés restent ceux de la notation d'origine.
- Le PDF de la RFE et les jeux de questions sont réservés à l'usage du datathon.

## Licence

Code sous licence MIT (`LICENSE`). La licence ne couvre ni la RFE ni les jeux de questions, qui ne sont pas distribués.
Les briques installées depuis d'autres dépôts gardent leur propre licence (`ATTRIBUTION.md`).

Groupe 2 · RAG sur les guidelines de la SFAR, Datathon SFAR 2026.
