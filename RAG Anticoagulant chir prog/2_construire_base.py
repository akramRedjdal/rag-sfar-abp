"""
Étape 2 : embedding des chunks et construction de la base vectorielle (DuckDB).

Prérequis :
    pip install duckdb
    ollama pull bge-m3          (modèle d'embedding multilingue, ~1,2 Go)
    Ollama doit tourner (l'application ou « ollama serve »)

Usage :
    python 2_construire_base.py

Entrée  : sortie/chunks.jsonl (produit par l'étape 1)
Sortie  : sortie/base_vectorielle.duckdb
          - table chunks : texte, métadonnées et vecteur de chaque unité
          - table liens  : dépendances entre unités
          - table infos  : modèle d'embedding utilisé (la recherche doit utiliser le même)

À relancer à chaque modification des chunks ou des dépendances (1 à 3 minutes).
"""

import json
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import duckdb

DOSSIER = Path(__file__).resolve().parent
CHUNKS = DOSSIER / "sortie" / "chunks.jsonl"
BASE = DOSSIER / "sortie" / "base_vectorielle.duckdb"

OLLAMA = "http://localhost:11434"
MODELE_EMBEDDING = "bge-m3"
LOT = 16


def embedder(textes):
    requete = urllib.request.Request(
        f"{OLLAMA}/api/embed",
        data=json.dumps({"model": MODELE_EMBEDDING, "input": textes}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(requete, timeout=600) as rep:
        return json.loads(rep.read())["embeddings"]


def main():
    chunks = [json.loads(l) for l in CHUNKS.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"{len(chunks)} chunks à vectoriser avec {MODELE_EMBEDDING}...")

    debut = time.time()
    vecteurs = []
    for i in range(0, len(chunks), LOT):
        lot = chunks[i:i + LOT]
        vecteurs += embedder([c["texte_embedding"] for c in lot])
        print(f"  {min(i + LOT, len(chunks))}/{len(chunks)}", end="\r")
    dim = len(vecteurs[0])
    print(f"\nVecteurs de dimension {dim} calculés en {time.time() - debut:.0f} s")

    BASE.unlink(missing_ok=True)
    con = duckdb.connect(str(BASE))
    con.execute(f"""
        CREATE TABLE chunks (
            id VARCHAR PRIMARY KEY,
            type VARCHAR,
            question INTEGER,
            titre VARCHAR,
            texte VARCHAR,
            texte_embedding VARCHAR,
            meta JSON,
            embedding FLOAT[{dim}]
        )""")
    con.execute("CREATE TABLE liens (source VARCHAR, cible VARCHAR, type VARCHAR, origine VARCHAR, justification VARCHAR)")
    con.execute("CREATE TABLE infos (cle VARCHAR, valeur VARCHAR)")

    lignes, liens = [], []
    for c, v in zip(chunks, vecteurs):
        meta = {k: c[k] for k in c if k not in ("id", "type", "question", "titre", "texte", "texte_embedding", "dependances")}
        lignes.append((c["id"], c["type"], c.get("question"), c["titre"], c["texte"], c["texte_embedding"],
                       json.dumps(meta, ensure_ascii=False), v))
        liens += [(c["id"], d["cible"], d["type"], d["origine"], d["justification"]) for d in c["dependances"]]
    con.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?)", lignes)
    con.executemany("INSERT INTO liens VALUES (?, ?, ?, ?, ?)", liens)
    con.executemany("INSERT INTO infos VALUES (?, ?)", [
        ("modele_embedding", MODELE_EMBEDDING),
        ("dimension", str(dim)),
        ("date", datetime.now().isoformat(timespec="seconds")),
    ])
    con.close()
    print(f"Base écrite : {BASE} ({len(lignes)} chunks, {len(liens)} liens)")


if __name__ == "__main__":
    main()
