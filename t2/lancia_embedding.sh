#!/bin/bash
# Conversion to embedding model and STS-B evaluation for each full training run as soon as it finishes.
# Runs alongside lancia_addestramenti.sh; stops when all 12 have stsb.json. Restartable.
# Usage: nohup caffeinate -i bash t2/lancia_embedding.sh >> t2/log/embedding.log 2>&1 &
cd "$(dirname "$0")/.."
ATTESI=$(( ($(wc -l < t2/dati/corpus_mmarco.jsonl) + 199) / 200 ))
while pgrep -f "analizza_corpus.py --parte (mmarco|stsb)" > /dev/null; do sleep 60; done
n=$(ls t2/dati/analisi/mmarco-*.jsonl.gz | wc -l | tr -d ' ')
[ "$n" = "$ATTESI" ] || { echo "Analisi di mMARCO incompleta: $n su $ATTESI"; exit 1; }
while :; do
  fatti=0
  for seme in 0 1 2; do
    for v in bpe unigram bpe_morf fatt; do
      d=t2/esecuzioni/$v-s$seme-lr0.0006
      if [ -f $d/stsb.json ]; then fatti=$((fatti + 1)); continue; fi
      [ -f $d/finale.pt ] || continue
      echo "$(date) $v seme $seme"
      fase0/.venv/bin/python t2/embedding.py --esecuzione $d || exit 1
    done
  done
  [ $fatti = 12 ] && { echo "$(date) tutti fatti"; exit 0; }
  sleep 600
done
