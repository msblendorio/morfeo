#!/bin/bash
# Shows the progress of the T2 corpus analysis.
cd "$(dirname "$0")/.."
TOT=$(( ($(wc -l < t2/dati/corpus_train.jsonl) + 199) / 200 ))
FATTI=$(ls t2/dati/analisi/train-*.jsonl.gz 2>/dev/null | wc -l | tr -d ' ')
ATTIVI=$(pgrep -f "python t2/analizza_corpus.py --parte train" | wc -l | tr -d ' ')
echo "Blocchi fatti: $FATTI su $TOT ($(( 100 * FATTI / TOT ))%). Processi attivi: $ATTIVI"
for f in t2/log/train-*.log; do tail -1 "$f" 2>/dev/null; done | grep blocco | sort | head -20
grep -l -i "traceback" t2/log/train-*.log 2>/dev/null | sed 's/^/ERRORE in /'
