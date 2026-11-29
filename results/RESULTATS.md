# Résultats

Généré par `python3 scripts/resume_resultats.py` ; ne pas éditer à la main.
Juge : mistral-medium. Réussite stricte = exact + complet + comportement adapté + aucune erreur critique.

## Benchmark validé (200 questions, 193 évaluées) · Qwen 3.8-27b

Dossier : `results/03_benchmark_valide_qwen/`

| Configuration | Run | Réponses | Jugés | Réussite stricte | Erreurs critiques | Sans LLM |
|---|---|---|---|---|---|---|
| LLM seul (sans RAG) | `serveur_bench200__aucune__P02` | 193 | 193/193 | 47 % | 43 % | — |
| Oracle (passages de référence) | `serveur_bench200__oracle__P02` | 193 | 193/193 | 79 % | 18 % | — |
| C10 + CRAG (contexte coupé à 12 000 car.) | `serveur_bench200__timothim_c10_crag__P02` | 193 | 193/193 | 89 % | 7 % | — |
| RAG C8 + lexique cliniciens (retenu) | `serveur_bench200__timothim_c8__P02` | 193 | 193/193 | 89 % | 7 % | — |
| RAG C8 + acte du guide (chat) | `serveur_bench200__timothim_c8_acte__P02` | 193 | 193/193 | 90 % | 7 % | — |

## Validation externe · 30 cas simulés et 62 questions à champs · Qwen 3.8-27b

Dossier : `results/04_validation_externe/`

| Configuration | Run | Réponses | Jugés | Réussite stricte | Erreurs critiques | Sans LLM |
|---|---|---|---|---|---|---|
| 30 cas · LLM seul (sans RAG) | `externe_obs30__aucune__P02` | 30 | 0/30 | — | — | 16 correctes · 9 fausses · 5 abstentions |
| C10 + P02 (contexte 30 000 car.) | `externe_obs30__c10__P02` | 30 | — | — | — | 21 correctes · 1 fausses · 8 abstentions |
| C10, protocole production (sans raisonnement) | `externe_obs30__c10__production` | 30 | 30/30 | 0 % | 70 % | 8 correctes · 3 fausses · 19 abstentions |
| MD-RAG (run externe) | `externe_obs30__mdrag` | 30 | — | — | — | 18 correctes · 12 fausses · 0 abstentions |
| 30 cas · Oracle (passages de référence) | `externe_obs30__oracle__P02` | 30 | 0/30 | — | — | 27 correctes · 2 fausses · 1 abstentions |
| 30 cas · RAG C8 (retenu) | `externe_obs30__timothim_c8__P02` | 30 | 30/30 | 37 % | 37 % | 20 correctes · 1 fausses · 9 abstentions |
| 30 cas · RAG C8 + acte du guide (chat) | `externe_obs30__timothim_c8_acte__P02` | 30 | — | — | — | 23 correctes · 2 fausses · 5 abstentions |
| 62 questions · LLM seul (sans RAG) | `externe_tous_abp__aucune` | 62 | — | — | — | 28/62 justes · 0 dangereuses |
| 62 questions · Oracle approché (C8 guidé par la rubrique) | `externe_tous_abp__oracle_section` | 62 | — | — | — | 51/62 justes · 0 dangereuses |
| RAG C8 · 62 questions à champs | `externe_tous_abp__timothim_c8` | 63 | — | — | — | 50/62 justes · 0 dangereuses |
| 62 questions · RAG C8 + acte du guide (chat) | `externe_tous_abp__timothim_c8_acte` | 62 | — | — | — | 53/62 justes · 0 dangereuses |

## Benchmark historique (171 questions) · Qwen 3.8-27b

Dossier : `results/02_benchmark_171_qwen/`

| Configuration | Run | Réponses | Jugés | Réussite stricte | Erreurs critiques | Sans LLM |
|---|---|---|---|---|---|---|
| Approche arbre | `serveur__samuel_sfar_arbre` | 0 | 160/160 | 73 % | 4 % | — |
| RAG C8 + lexique cliniciens (retenu) | `serveur__timothim_c8__P02` | 166 | 165/165 | 87 % | 10 % | — |

## Rapports HTML

- `results/rapports/_rapport/report.html`
- `results/rapports/_rapport_apport_rag/report.html`
- `results/rapports/_rapport_bench200/report.html`
- `results/rapports/_rapport_bench200_c8_c10/report.html`
- `results/rapports/_rapport_c10/report.html`
- `results/rapports/_rapport_externe_obs30/report.html`
- `results/rapports/_rapport_qwen/report.html`

## Campagne du 26/11 (mistral-small, benchmark historique)

`results/01_campagne_26-11_mistral/` : synthèse d'origine `RESULTATS.md`, matrices `_matrice/`.
