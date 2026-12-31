#!/bin/bash
# Waits for the analysis to finish, then prepares the data and launches the 8 learning-rate trials.
# Usage: nohup caffeinate -i bash t2/dopo_analisi.sh > t2/log/dopo_analisi.log 2>&1 &
set -e
cd "$(dirname "$0")/.."
PY=fase0/.venv/bin/python
while pgrep -f "python t2/analizza_corpus.py --parte train" > /dev/null; do sleep 60; done
n=$(ls t2/dati/analisi/train-*.jsonl.gz | wc -l | tr -d ' ')
if [ "$n" != 629 ]; then echo "Analisi incompleta: $n blocchi su 629. Mi fermo."; exit 1; fi
if [ ! -f t2/dati/enc/fatt_val.npz ]; then
  echo "$(date) analisi completa, preparo i dati"
  $PY t2/prepara.py
fi
for lr in 3e-4 6e-4; do
  for v in bpe unigram bpe_morf fatt; do
    echo "$(date) prova $v lr=$lr"
    $PY t2/addestra.py --variante $v --seme 0 --lr $lr --passi 2000
  done
done
echo "$(date) fatto"
