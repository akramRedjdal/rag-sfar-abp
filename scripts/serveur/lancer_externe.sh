#!/bin/bash
# Les deux validations externes en parallèle. Avant : read -s MISTRAL_API_KEY && export MISTRAL_API_KEY
cd "$(dirname "$0")"
S='from sfar_rag.cli import main; main()'
(   # 1. 30 cas cliniques : génération + juge commun + rapport
  export SFAR_BENCH=data/benchmark/externe/observations_abp.jsonl
  python3 -c "$S" lancer configs/externe/obs30__timothim_c8__P02.yaml
  python3 -c "$S" lancer configs/externe/obs30__timothim_c8__P02.yaml      # reprise des erreurs 429/403
  python3 -c "$S" juger results/externe_obs30__timothim_c8__P02 --juge mistral:mistral-medium-latest
  python3 -m sfar_evaluator report --runs results/externe_obs30__timothim_c8__P02/jugement_mistral_mistral-medium-latest \
      --output-dir results/_rapport_externe_obs30
  echo "FINI obs30"
) > externe_obs30.log 2>&1 &
(   # 2. 62 questions ABP à champs structurés : génération + score exact
  python3 scripts/eval_champs.py generer configs/externe/tous_abp__timothim_c8.yaml --questions data/benchmark/externe/tous_abp.jsonl
  python3 scripts/eval_champs.py generer configs/externe/tous_abp__timothim_c8.yaml --questions data/benchmark/externe/tous_abp.jsonl
  python3 scripts/eval_champs.py scorer results/externe_tous_abp__timothim_c8
  echo "FINI tous_abp"
) > externe_tous_abp.log 2>&1 &
wait
