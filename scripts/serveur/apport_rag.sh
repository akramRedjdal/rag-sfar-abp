#!/bin/bash
cd ~/datathon_ldh_rag-sfar/public/rag-sfar-abp
export SFAR_BENCH=data/benchmark/questions_validated.jsonl
S='from sfar_rag.cli import main; main()'
for m in aucune oracle; do
  ( python3 -c "$S" lancer configs/serveur/5_bench200__${m}__P02.yaml
    python3 -c "$S" lancer configs/serveur/5_bench200__${m}__P02.yaml
    python3 -c "$S" juger results/serveur_bench200__${m}__P02 --juge mistral:mistral-medium-latest
    echo "FINI $m" ) > apport_${m}.log 2>&1 &
done
wait
python3 -m sfar_evaluator report --runs results/serveur_bench200__{aucune,timothim_c8,oracle}__P02/jugement_mistral_mistral-medium-latest \
  --output-dir results/_rapport_apport_rag
echo FINI
