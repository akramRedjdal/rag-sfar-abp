# RAG local sur la RFE « Gestion des anticoagulants pour une procédure invasive programmée » (GIHP/SFAR 2026)

Tout tourne en local : Ollama pour les modèles (bge-m3 pour l'embedding, gemma4 pour la génération), DuckDB pour la base vectorielle, Python pour le reste.

## Contenu

| Fichier | Rôle |
|---|---|
| `donnees/` | Le texte de la RFE (`RFE_anticoagulants_2026.txt`) ou le PDF. **Non versionné** (droits de la SFAR). |
| `1_extraire_et_chunker.py` | Nettoyage, découpage en unités de sens, fiches de classification, liens de dépendance. Écrit `sortie/`. |
| `2_construire_base.py` | Embedding bge-m3 et base vectorielle DuckDB (`sortie/base_vectorielle.duckdb`). |
| `3_rag.py` | Le RAG : recherche, extraits liés, prompt, réponse du LLM. |
| `4_benchmark.py` | Fait passer le benchmark (LLM local avec `--ollama`, ou LLM OpenRouter avec une clé). |
| `5_evaluer.py` | Évaluation automatique : preuves retrouvées, localisation, mots-clés attendus. |
| `corrections_manuelles.csv` | Toutes les corrections faites à la main, une par ligne, à ouvrir dans Excel. La colonne `categorie` dit de quel type il s'agit : `dependance` (liens entre recommandations : condition, exclusion, définition, renvoi, voir aussi), `fiche` (lignes des tableaux d'annexe restructurées, risque écrit en clair, synonymes, vérifiées sur le PDF du 20 avril 2026), `inclusion` (extraits ajoutés d'office selon les mots de la question : rachianesthésie, PTH/PTG, valve mécanique, FA, MTEV, AVK, AOD, IRC...). |
| `benchmark/` | Description du système et résultats de l'évaluation (`RAG_anticoagulants_description_evaluation.docx`). Le jeu de questions et les réponses ne sont pas publiés. |

## Installation et utilisation

```
pip install duckdb
ollama pull bge-m3
ollama pull gemma4:12b

python 1_extraire_et_chunker.py donnees/RFE_anticoagulants_2026.txt
python 2_construire_base.py
python 3_rag.py                            # mode interactif
python 3_rag.py "Apixaban, colectomie, DFGe 80 : dernière prise ?"
python 3_rag.py --recherche "..."          # extraits retrouvés seulement, sans LLM
python 3_rag.py --prompt "..."             # affiche aussi le prompt envoyé au LLM
```

Relancer les étapes 1 et 2 après toute modification de `corrections_manuelles.csv`. `3_rag.py` demande un contexte de 16 384 tokens à Ollama (les prompts font environ 7 500 tokens).

## Comment la recherche fonctionne

1. **Découpage** : une recommandation = un chunk (64), argumentaires par paragraphes (64), annexes nettoyées des listes d'auteurs (49), 10 fiches de classification, définitions, introduction, figure. 194 chunks, 69 liens.
2. **Recherche principale** : similarité cosinus entre la question et les chunks (6 extraits). Le grade et l'accord n'interviennent jamais dans le classement : ils sont seulement affichés, comme donnée informative.
3. **Inclusion forcée** (lignes `inclusion` de `corrections_manuelles.csv`) : certains mots de la question ajoutent toujours les mêmes extraits (par exemple « rachianesthésie » ajoute la fiche neuraxiale, R3.2 et R3.4). La justification des règles n'est pas envoyée au LLM.
4. **Sous-requêtes** : chaque phrase qui décrit l'acte ou l'anesthésie déclenche une recherche courte limitée aux fiches et annexes.
5. **Liens de dépendance** sur deux niveaux, depuis les extraits retrouvés et forcés.

## Évaluation

Le système a été évalué sur 65 questions cliniques (13 cas × 5 questions : risque hémorragique, relais pré-opératoire, dernière prise, contrôle biologique, reprise et relais post-opératoire). Le jeu de questions et les réponses de référence ne sont pas publiés. `4_benchmark.py` et `5_evaluer.py` permettent de faire passer un jeu de questions au même format (`--ollama` pour un LLM local).

| | gemma4:12b | gemma4:26b |
|---|---|---|
| Score (2 juste, 1 partielle, 0 fausse) | 75 % | 95 % |
| Justes / partielles / fausses | 43 / 12 / 10 | 58 / 7 / 0 |
| Erreurs critiques | 10 | 0 |
| Preuve présente dans le contexte | 49/49 | 49/49 |
| Rappel / précision de localisation | 73 % / 77 % | 92 % / 97 % |
| Temps par question (GPU 16 Go) | 10,7 s | 38 s |

À RAG identique, l'écart vient du raisonnement du modèle (application des conditions des recommandations, prise en compte de la rachianesthésie), pas de la recherche. Détail dans `benchmark/RAG_anticoagulants_description_evaluation.docx`.
