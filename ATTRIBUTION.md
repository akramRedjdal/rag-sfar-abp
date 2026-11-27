# Attribution

Ce projet rassemble le travail de plusieurs membres de l'équipe RAG du Datathon SFAR 2026. Les briques développées
dans d'autres dépôts ne sont pas recopiées ici : elles s'installent depuis leur dépôt d'origine, à une version fixée.

| Partie | Origine | Licence | Utilisation ici |
|---|---|---|---|
| Moteur de recherche C8 (paquet `rag_sfar`) : schémas, chargement, découpage « structure SFAR », parseur de tableaux HTML, BM25+ et tokenizer médical, CRAG | [timothim/sfar-rag-datathon](https://github.com/timothim/sfar-rag-datathon), commit `88df9af` | MIT | dépendance déclarée dans `pyproject.toml` |
| Approche arbre (`sfar-arbre`) : fiches d'actes de l'arbre de décision | [SamuelAnsel/datathon-sfar-rag](https://github.com/SamuelAnsel/datathon-sfar-rag), commit `7d46b77` | MIT | installée à part, facultative (`external/README.md`) |
| Évaluateur commun et juge v3 (`sfar_evaluator`), benchmark enrichi | [Chichou118/AlpaRagSfar](https://github.com/Chichou118/AlpaRagSfar), commit `eabcefc` | aucune licence déclarée | installé à part, facultatif ; non recopié |
| Questions historiques (exemples du prompt P02) | [tomboulier/antibioprophylaxie-LLM-benchmark](https://github.com/tomboulier/antibioprophylaxie-LLM-benchmark) | MIT (code), CC BY-NC-SA 4.0 (données) | lues à l'exécution ; non recopiées |
| `src/sfar_rag/`, `scripts/`, `configs/`, `notebooks/` : lecture du PDF avec PyMuPDF, fiches par ligne de tableau, branchement de la recherche, prompts, conditions de comparaison, notation sans LLM, analyse des résultats | ce dépôt | MIT (`LICENSE`) | |
| Source clinique : RFE SFAR/SPILF Antibioprophylaxie V3.1 (10/07/2026) | SFAR | droits SFAR | non distribuée |

## Données non distribuées

Le PDF de la RFE, les fichiers qui en sont tirés (tableaux, blocs, index) et les jeux de questions utilisés pour
l'évaluation sont réservés au datathon. Ils ne sont pas dans ce dépôt.
