"""Speed of the v1 table, the v2 table and v2 in Rust (morfeo package) on the T2 validation set, same conditions (one process, full encoding
from the file to the dict of arrays). Writes t3/risultati-velocita-v2.json.  fase0/.venv/bin/python t3/velocita_v2.py"""
import json, sys, time
from pathlib import Path

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "t3"))
import t3d, morfeo_v2, morfeo


def rust(m):  # same output as morfeo_v2.codifica: id -> numpy arrays, plus the n-gram table
    import numpy as np
    out = {}
    for x in open(R / "t2/dati/corpus_val.jsonl", encoding="utf-8"):
        x = json.loads(x)
        out[x["id"]] = {k: np.array(v) for k, v in m.codifica(x["text"]).items()}
    return out, np.array(m.tabella_oov(), np.int16)

parole = sum(len(json.loads(x)["text"].split()) for x in open(R / "t2/dati/corpus_val.jsonl", encoding="utf-8"))
c = morfeo_v2.Compilatore(2)  # table loading excluded from the timing
m = morfeo.Morfeo(str(R / "t2/dati/enc/morfeo-v2.json"))
r = {"parole": parole}
for nome, f in (("v1", lambda: t3d.codifica("fatt", ["val"])), ("v2", lambda: morfeo_v2.codifica("fatt", ["val"], c)), ("v2_rust", lambda: rust(m))):
    t0 = time.perf_counter(); f(); r[nome] = round(parole / (time.perf_counter() - t0))
print(r)
(R / "t3/risultati-velocita-v2.json").write_text(json.dumps(r, indent=2))
