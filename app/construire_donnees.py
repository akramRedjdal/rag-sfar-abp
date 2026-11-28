"""Calcule les chiffres agrégés affichés par l'application publique et les écrit dans app/donnees_publiques.json.

Le fichier produit ne contient aucune question, réponse ni passage de la RFE : seulement des taux et des effectifs par
méthode et par groupe de questions (les groupes de moins de 5 questions sont regroupés dans « Autres »).

Usage, depuis la racine du dépôt :
    python3 app/construire_donnees.py                       # résultats dans ./results
    python3 app/construire_donnees.py --racine ../autre-copie   # résultats dans ../autre-copie/results
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import donnees as D  # noqa: E402

INTERDIT = ("question", "answer", "reference", "text", "texte", "justification", "narrative")


def verifier(obj, chemin="") -> None:
    """Refuse d'écrire si une clé de contenu textuel s'est glissée dans les agrégats."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in INTERDIT:
                sys.exit(f"Clé interdite dans les données publiques : {chemin}/{k}")
            verifier(v, f"{chemin}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            verifier(v, f"{chemin}[{i}]")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--racine", type=Path, default=Path(__file__).resolve().parents[1])
    a = ap.parse_args()
    data = D.agreger(a.racine.resolve())
    if not data["bench200"]:
        sys.exit(f"Aucun résultat trouvé dans {a.racine / 'results'}")
    data["genere_le"] = dt.date.today().isoformat()
    verifier(data)
    out = Path(__file__).resolve().parent / "donnees_publiques.json"
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"-> {out} ({out.stat().st_size // 1024} Ko) : "
          f"{len(data['bench200'])} runs benchmark de développement, {len(data['bench171'])} benchmark historique, "
          f"{len(data['obs30'])} cas simulés, {len(data['champs62'])} questions chiffrées, "
          f"{len(data['campagne']['systemes'])} systèmes et {len(data['campagne']['recherche'])} recherches comparés")


if __name__ == "__main__":
    main()
