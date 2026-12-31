#!/bin/bash
# Sets up the Python environment and runs phase 0. Results go to risultati/.
set -euo pipefail
cd "$(dirname "$0")"

# Default models, or those passed as arguments.
if [ $# -gt 0 ]; then
  MODELLI=("$@")
else
  MODELLI=(
    BAAI/bge-m3
    intfloat/multilingual-e5-base
    intfloat/multilingual-e5-large
    nickprock/Italian-ModernBERT-base-embed-mmarco-mnrl
  )
fi

PY="${PYTHON:-python3}"
"$PY" -c 'import sys; sys.exit(sys.version_info < (3, 10))' || {
  echo "Serve Python 3.10 o superiore. Esempio: PYTHON=python3.12 bash avvia.sh"; exit 1; }

[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/python -m pip install -q sentence-transformers scikit-learn

mkdir -p risultati
ORA=$(date +%Y%m%d-%H%M%S)
.venv/bin/python -m pip freeze > "risultati/$ORA-versioni.txt"
.venv/bin/python valuta.py --modelli "${MODELLI[@]}" \
  --uscita "risultati/$ORA-dettaglio.csv" 2>&1 | tee "risultati/$ORA-riepilogo.txt"
