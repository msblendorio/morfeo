#!/bin/bash
# The 12 full training runs (4 variants x 3 seeds), learning rate chosen from the trials: 6e-4 for all.
# Ordered by seed: after each round of 4 there is one model per variant.
# Can be stopped at any time (kill) and relaunched: skips finished runs, resumes from the last checkpoint.
# Usage: nohup caffeinate -i bash t2/lancia_addestramenti.sh >> t2/log/addestramenti.log 2>&1 &
cd "$(dirname "$0")/.."
for seme in 0 1 2; do
  for v in bpe unigram bpe_morf fatt; do
    d=t2/esecuzioni/$v-s$seme-lr0.0006
    [ -f $d/finale.pt ] && continue
    echo "$(date) $v seme $seme"
    fase0/.venv/bin/python t2/addestra.py --variante $v --seme $seme --lr 6e-4 || exit 1
  done
done
echo "$(date) tutti fatti"
