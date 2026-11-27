#!/bin/bash
cd ~/datathon_ldh_rag-sfar/public/rag-sfar-abp
S='from sfar_rag.cli import main; main()'
for m in aucune oracle; do
  ( export SFAR_BENCH=data/benchmark/externe/observations_abp.jsonl
    python3 -c "$S" lancer configs/externe/obs30__${m}__P02.yaml
    python3 -c "$S" lancer configs/externe/obs30__${m}__P02.yaml
    python3 -c "$S" juger results/externe_obs30__${m}__P02 --juge mistral:mistral-medium-latest
    echo "FINI obs30 $m" ) > apport_obs30_${m}.log 2>&1 &
done
for m in aucune oracle_section; do
  ( for i in 1 2; do python3 scripts/eval_champs.py generer configs/externe/tous_abp__${m}.yaml --questions data/benchmark/externe/tous_abp.jsonl; done
    echo "FINI tous_abp $m" ) > apport_tous_${m}.log 2>&1 &
done
wait
python3 scripts/eval_champs.py scorer results/externe_tous_abp__aucune results/04_validation_externe/externe_tous_abp__timothim_c8 results/externe_tous_abp__oracle_section
./scripts/ranger.sh go
echo FINI
