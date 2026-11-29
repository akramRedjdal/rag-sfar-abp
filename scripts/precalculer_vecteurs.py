"""Précalcule les vecteurs des fiches de la recherche C8, à déposer dans le dataset privé du chat en ligne.

Sans ce fichier, l'app en ligne recalcule les vecteurs (~100 s sur processeur) à chaque redémarrage (mise en veille,
redéploiement). Avec lui, elle les recharge en une seconde. Le nom du fichier contient l'empreinte des fiches et du
modèle : si le corpus ou le moteur C8 changent, il ne correspond plus et l'app recalcule d'elle-même.

    python3 scripts/precalculer_vecteurs.py                       # corpus de data/rfe-3.1
    python3 scripts/precalculer_vecteurs.py --data <dossier>      # autre dossier (manifest.json, pages_md/)
    python3 scripts/precalculer_vecteurs.py --depot <org/dataset> # dépose aussi le fichier dans le dataset (cache/)

Le dépôt utilise le jeton Hugging Face de la session (`hf auth login`) ; il n'est jamais écrit par ce script.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--data", type=Path, default=RACINE / "data" / "rfe-3.1",
                   help="dossier du corpus (manifest.json et pages_md/)")
    p.add_argument("--depot", help="dataset Hugging Face où déposer le fichier, dans cache/ (facultatif)")
    a = p.parse_args()

    if not (a.data / "manifest.json").is_file() or not (a.data / "pages_md" / "page_001.md").is_file():
        raise SystemExit(f"{a.data} doit contenir manifest.json et pages_md/ (lancer d'abord : sfar-rag donnees)")

    from sfar_rag import chat as C

    avant = set(C.CACHE.glob("c8_vecteurs_*.npy")) if C.CACHE.exists() else set()
    t0 = time.time()
    C.construire_c8(data=a.data, progression=lambda libelle, fraction=None: print(f"  {libelle}", flush=True))
    fichiers = sorted(C.CACHE.glob("c8_vecteurs_*.npy"), key=lambda f: f.stat().st_mtime)
    if not fichiers:
        raise SystemExit("Aucun fichier de vecteurs produit : vérifier l'installation de sentence-transformers.")
    f = next((x for x in reversed(fichiers) if x not in avant), fichiers[-1])
    print(f"\nVecteurs : {f} ({f.stat().st_size / 1e6:.1f} Mo, {time.time() - t0:.0f} s)")

    if a.depot:
        from huggingface_hub import HfApi
        HfApi().upload_file(path_or_fileobj=str(f), path_in_repo=f"cache/{f.name}", repo_id=a.depot,
                            repo_type="dataset", commit_message="Vecteurs précalculés de la recherche C8")
        print(f"Déposé dans {a.depot} : cache/{f.name}")
    else:
        print("À déposer dans le dataset privé du chat, dossier cache/ :\n"
              f"  hf upload <org/dataset> {f} cache/{f.name} --repo-type dataset")


if __name__ == "__main__":
    main()
