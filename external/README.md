# Dépôts des autres membres de l'équipe

Les trois dossiers de `external/` sont des sous-modules git : des liens vers les dépôts d'origine, fixés sur le commit
avec lequel les résultats ont été obtenus. Leur code n'est pas recopié dans ce dépôt. Sur GitHub, chaque dossier
renvoie au dépôt de son auteur.

| Dossier | Brique | Dépôt | Commit utilisé |
|---|---|---|---|
| `sfar-rag-datathon/` | moteur de recherche C8 (paquet `rag_sfar`) | [timothim/sfar-rag-datathon](https://github.com/timothim/sfar-rag-datathon) | `88df9aff533bca36bd27ac3edcb9d5d8ac2592b2` |
| `datathon-sfar-rag/` | approche arbre (`sfar-arbre`) | [SamuelAnsel/datathon-sfar-rag](https://github.com/SamuelAnsel/datathon-sfar-rag) | `7d46b77700327553d067d8a8ed2aa4db475bf55c` |
| `AlpaRagSfar/` | évaluateur commun et juge (`sfar_evaluator`) | [Chichou118/AlpaRagSfar](https://github.com/Chichou118/AlpaRagSfar) | `eabcefca27ece9de5b85ea4f9e7a0492484df4ee` |

L'évaluateur commun (vérification du format des réponses, juge v3, diagnostic de la recherche, rapports) et
l'approche arbre (arbre d'actes chirurgicaux, formalisation de la question par le LLM, décision) sont facultatifs.

Le moteur de recherche C8 s'installe automatiquement avec le projet (`pip install -e .`, voir `pyproject.toml`), à
la même version que son sous-module.

## Installation

Récupérer les sous-modules, si le dépôt n'a pas été cloné avec `--recursive` :

```bash
git submodule update --init
```

Puis installer les outils facultatifs :

```bash
cd external
git -C datathon-sfar-rag apply ../sfar-arbre-mistral-422.patch      # seulement pour l'API Mistral (voir ci-dessous)

python -m pip install -e AlpaRagSfar/benchmark_evaluator             # sur LibreDataHub : pip install --user -e ...
python -m pip install -e datathon-sfar-rag
```

L'évaluateur demande Python 3.12 ou plus récent (testé en 3.13).

## Correctif `sfar-arbre-mistral-422.patch`

`sfar-arbre` envoie le paramètre `chat_template_kwargs` (pour couper la réflexion de Qwen3) et le retire
automatiquement si le serveur le refuse avec une erreur HTTP 400. L'API Mistral le refuse avec une erreur HTTP 422 :
le correctif traite 422 comme 400. Il est inutile sur la passerelle LibreDataHub.
