#!/bin/bash
# T3a, step 1: 2,000-step trials at 1e-3, seed 0, for the four T2 variants.
# Usage: nohup caffeinate -i bash t3/prove_tasso.sh >> t2/log/t3_tasso.log 2>&1 &
cd "$(dirname "$0")/.."
for v in bpe unigram bpe_morf fatt; do
  echo "$(date) prova $v lr=1e-3"
  fase0/.venv/bin/python t2/addestra.py --variante $v --seme 0 --lr 1e-3 --passi 2000 || exit 1
done
echo "$(date) fatto"
