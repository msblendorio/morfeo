"""Measure of compiled MORFEO v3 (t3/morfeo_v3.py) on the same models and with the same code as T3d.
Writes v3.json (STS-B, MRR@10) in each model's folder; WiC is measured by t3/wic_v3.py. Exploratory, decided after T3d and
after the measure of v2.
Usage, from research/: fase0/.venv/bin/python t3/misura_v3.py <cartelle MORFEO>"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import morfeo_v3
import t3d

t3d.misura(sys.argv[1:], cod=morfeo_v3.codifica, nome="v3", con_wic=False)
