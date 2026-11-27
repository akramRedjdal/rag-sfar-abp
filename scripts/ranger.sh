#!/bin/bash
# ./scripts/ranger.sh : affiche seulement · ./scripts/ranger.sh go : déplace (mv -n, n'écrase rien)
set -u; cd "$(dirname "$0")/.."; GO=${1:-}; n=0
bouge() { local dest=$1; shift; for src in "$@"; do [ -e "$src" ] || continue; n=$((n+1))
  if [ "$GO" = go ]; then mkdir -p "$dest" && mv -n "$src" "$dest/"; else echo "  $src  ->  $dest/"; fi; done; }
R=results
bouge $R/01_campagne_26-11_mistral $R/pymupdf_* $R/pdftotext_* $R/docling_* $R/arbre_actes_* $R/samuel_sfar_arbre $R/_matrice $R/_calibration_juge $R/_*.log $R/RESULTATS.md $R/RESULTATS.html
bouge $R/02_benchmark_171_qwen $R/serveur__*
bouge $R/03_benchmark_valide_qwen $R/serveur_bench200__*
bouge $R/04_validation_externe $R/externe_* $R/obs30_immediat_*
bouge $R/rapports $R/_rapport* $R/_revue $R/resume_resultats.txt
bouge logs/serveur ./*.log
bouge scripts/serveur ./lancer_*.sh ./installer_externe.sh ./apport_rag.sh ./oracle.sh ./c9_c10.sh ./obs30.sh ./etat.sh
bouge _archives ./*.tgz ./presentation.zip
if [ "$GO" = go ]; then echo "$n éléments déplacés."; python3 scripts/resume_resultats.py
else echo "$n éléments à déplacer. Relancer avec « go » pour appliquer."; fi
