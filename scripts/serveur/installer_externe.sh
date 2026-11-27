#!/bin/bash
# À lancer une fois depuis la racine du dépôt, après avoir placé les jeux de questions externes dans data/benchmark/externe/
set -e
ln -sfn ../manifests data/benchmark/externe/manifests          # manifest des versions pour l'évaluateur
python3 -c "
from sfar_evaluator.dataset import load_dataset
print('observations_abp :', len(load_dataset('data/benchmark/externe/observations_abp.jsonl', tolerate_evidence_errors=True).cases), 'cas (attendu 30)')"
python3 -c "import json; print('tous_abp :', sum(1 for l in open('data/benchmark/externe/tous_abp.jsonl')), 'questions (attendu 62)')"
python3 scripts/eval_champs.py --help > /dev/null && echo "eval_champs.py OK"
