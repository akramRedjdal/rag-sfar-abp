# Outils installés depuis d'autres dépôts

Ces deux outils sont développés par d'autres membres de l'équipe. Leur code n'est pas recopié ici : on les clone
depuis leur dépôt, à la version (commit) avec laquelle les résultats ont été obtenus. Les deux sont facultatifs.

| Outil | Rôle | Dépôt | Commit utilisé |
|---|---|---|---|
| `benchmark_evaluator` (paquet `sfar_evaluator`) | évaluateur commun : vérification du format des réponses, juge v3 (exactitude, complétude, comportement, erreur critique), diagnostic de la recherche, rapports | [Chichou118/AlpaRagSfar](https://github.com/Chichou118/AlpaRagSfar) | `eabcefca27ece9de5b85ea4f9e7a0492484df4ee` |
| `sfar-arbre` | approche arbre : arbre d'actes chirurgicaux, formalisation de la question par le LLM, décision | [SamuelAnsel/datathon-sfar-rag](https://github.com/SamuelAnsel/datathon-sfar-rag) | `7d46b77700327553d067d8a8ed2aa4db475bf55c` |

Le moteur de recherche C8 n'est pas dans cette liste : il s'installe automatiquement avec le projet
(`pip install -e .`, voir `pyproject.toml`).

## Installation

```bash
cd external
git clone https://github.com/Chichou118/AlpaRagSfar.git && git -C AlpaRagSfar checkout eabcefca27ece9de5b85ea4f9e7a0492484df4ee
git clone https://github.com/SamuelAnsel/datathon-sfar-rag.git && git -C datathon-sfar-rag checkout 7d46b77700327553d067d8a8ed2aa4db475bf55c
git -C datathon-sfar-rag apply ../sfar-arbre-mistral-422.patch      # seulement pour l'API Mistral (voir ci-dessous)

python -m pip install -e AlpaRagSfar/benchmark_evaluator             # sur LibreDataHub : pip install --user -e ...
python -m pip install -e datathon-sfar-rag
```

L'évaluateur demande Python 3.12 ou plus récent (testé en 3.13).

## Correctif `sfar-arbre-mistral-422.patch`

`sfar-arbre` envoie le paramètre `chat_template_kwargs` (pour couper la réflexion de Qwen3) et le retire
automatiquement si le serveur le refuse avec une erreur HTTP 400. L'API Mistral le refuse avec une erreur HTTP 422 :
le correctif traite 422 comme 400. Il est inutile sur la passerelle LibreDataHub.
