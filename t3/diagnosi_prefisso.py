"""Exploratory diagnosis (31 Dec 2026, decided after the results): MRR@10 of E-orig on mMARCO dev with the prefix
"query: " on passages too, the way E-fatt, distilled only with "query: ", sees the texts. Writes t3/esecuzioni/eorig/diagnosi_prefisso.json.
Usage, from research/: fase0/.venv/bin/python t3/diagnosi_prefisso.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import t3c

vero = t3c.vettori
t3c.vettori = lambda m, ids, ruolo, enc=None: vero(m, ids, "query", enc)  # ponytail: everything in "query" mode
m = t3c.EToken(t3c.ORIG).to(t3c.DEV)
r = t3c.mmarcodev(m, False)
print(r, flush=True)
(t3c.USCITA / "eorig" / "diagnosi_prefisso.json").write_text(json.dumps(r, indent=2))
