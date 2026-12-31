"""Measure of compiled MORFEO v2 (t3/morfeo_v2.py) on the same models and with the same code as T3d.
Writes v2.json (STS-B, MRR@10) and wic_v2.json in each model's folder. Exploratory, decided after T3d.
Usage, from research/: fase0/.venv/bin/python t3/misura_v2.py <cartelle MORFEO>"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import morfeo_v2
import t3d

t3d.misura(sys.argv[1:], cod=morfeo_v2.codifica, nome="v2")
