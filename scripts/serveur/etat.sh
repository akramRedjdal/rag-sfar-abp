#!/bin/bash
cd ~/datathon_ldh_rag-sfar/public/rag-sfar-abp
etat() {  # $1 nom  $2 log  $3 dossier  $4 total
  local rep=$(cat $3/reponses.jsonl 2>/dev/null | wc -l)
  local jug=$(cat $3/jugement_*/evaluations.jsonl 2>/dev/null | wc -l)
  local emb=$(tr '\r' '\n' < $2 2>/dev/null | grep -o "Batches: *[0-9]*%" | tail -1)
  if grep -q "FINI" $2 2>/dev/null; then e="TERMINÉ"
  elif [ $jug -gt 0 ]; then e="juge : $jug/$4"
  elif [ $rep -gt 0 ]; then e="génération : $rep/$4"
  elif [ -n "$emb" ]; then e="embeddings : ${emb#Batches: }"
  elif [ -f $2 ]; then e="démarrage"
  else e="pas lancé"; fi
  printf "%-28s %s\n" "$1" "$e"
}
etat "30 cas · C10 + P02"        c10_obs30.log results/externe_obs30__c10__P02        30
etat "30 cas · C10 production"   c10_prod.log  results/externe_obs30__c10__production 30
etat "62 questions · C10"        c10_tous.log  results/externe_tous_abp__c10          62
echo; echo "processus actifs : $(pgrep -f 'sfar_rag|eval_champs|sfar_evaluator' | wc -l)"
grep -h "Error\|ÉCHEC\|Traceback" c10_obs30.log c10_prod.log c10_tous.log 2>/dev/null | tail -3
