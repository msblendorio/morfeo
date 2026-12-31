"""Exports the compiled MORFEO v2 table and the vocabulary to JSON, for the Rust encoder (morfeo-rs).
Usage, from research/: fase0/.venv/bin/python t3/esporta_tabella.py  -> t2/dati/enc/morfeo-v2.json
Format: "voci" is the list of distinct analyses [forms, [[lemma, upos, tratti], ...]]; the maps give the index."""
import json
import pickle
from pathlib import Path

R = Path(__file__).resolve().parent.parent
T = pickle.load(open(R / "t2/dati/enc/tabella_morfeo_v2.pkl", "rb"))
V = pickle.load(open(R / "t2/dati/enc/fatt_vocabolario.pkl", "rb"))
idx = {}


def i(v):
    if v not in idx:
        idx[v] = len(idx)
    return idx[v]


out = {
    "tabella": {k: i(v) for k, v in T["tabella"].items()},
    "minuscole": {k: i(v) for k, v in T["minuscole"].items()},
    "ambigue": sorted(T["ambigue"]),
    "prima": [[a, b, i(v)] for (a, b), v in T["prima"].items()],
    "dopo": [[a, b, i(v)] for (a, b), v in T["dopo"].items()],
    "lemmi": V["lemmi"], "tratti": V["tratti"], "upos": V["upos"],
}
out["voci"] = [[list(f), [list(a) for a in an]] for (f, an) in idx]
p = R / "t2/dati/enc/morfeo-v2.json"
p.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
print(p, f"{p.stat().st_size / 1e6:.0f} MB, voci {len(idx):,}")
