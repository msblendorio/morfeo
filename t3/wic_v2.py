"""WiC only with compiled MORFEO v2 (the full measure is t3/misura_v2.py). The target word is counted on the repaired
text, because the repair can merge two words separated by a mis-encoded character.
Usage, from research/: fase0/.venv/bin/python t3/wic_v2.py <cartelle MORFEO>"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent / "t2"))
import embedding
import morfeo_v2
import wic

embedding.codifica = morfeo_v2.codifica
wic.misura(sys.argv[1:], "wic_v2.json", parola_di=lambda s, a: len(morfeo_v2.ripara(s[:a]).split()))
