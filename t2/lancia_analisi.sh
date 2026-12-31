#!/bin/bash
# T2: analysis of the training corpus with the v2 analyser, in parallel, under caffeinate.
# Can be relaunched at any time: resumes from the missing blocks.
# Usage, from research/:  bash t2/lancia_analisi.sh [processes] [threads_per_process] [part: train, mmarco, stsb]
set -euo pipefail
cd "$(dirname "$0")/.."
N=${1:-6}
T=${2:-3}
P=${3:-train}
mkdir -p t2/log
for ((i = 0; i < N; i++)); do
  nohup caffeinate -i fase0/.venv/bin/python t2/analizza_corpus.py --parte "$P" \
    --lavoratore "$i" --lavoratori "$N" --thread "$T" >> "t2/log/$P-$i.log" 2>&1 &
done
echo "Avviati $N processi. Avanzamento: bash t2/avanzamento.sh"
