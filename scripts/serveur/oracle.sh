#!/bin/bash
cd ~/datathon_ldh_rag-sfar/public/rag-sfar-abp
export SFAR_BENCH=data/benchmark/questions_validated.jsonl
S='from sfar_rag.cli import main; main()'
rm -rf results/serveur_bench200__oracle__P02/jugement_mistral_mistral-medium-latest
python3 -c "$S" lancer configs/serveur/5_bench200__oracle__P02.yaml
python3 -c "$S" lancer configs/serveur/5_bench200__oracle__P02.yaml
python3 -c "$S" juger results/serveur_bench200__oracle__P02 --juge mistral:mistral-medium-latest
python3 -m sfar_evaluator report --runs results/serveur_bench200__{aucune,timothim_c8,oracle}__P02/jugement_mistral_mistral-medium-latest \
  --output-dir results/_rapport_apport_rag > /dev/null
echo FINI
