"""T3a, second measure: MRR@10 on Italian mMARCO dev small, reranking the BM25 top 100 with the embedding
models (emb.pt). Queries with no relevant passage among the candidates count as 0 (still dividing by all 6,980).
Writes mmarcodev.json in each run's folder.
Usage, from research/: fase0/.venv/bin/python t3/misura_mmarcodev.py t2/esecuzioni/fatt-s0-lr0.0006 [...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

R = Path(__file__).parent.parent
sys.path.insert(0, str(R / "t2"))
from addestra import BASE, al_dispositivo, prepara_variante  # noqa: E402
from embedding import CODIFICA, codifica, lotto, vettori  # noqa: E402

DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def codifica_tutti(m, enc, ids, variante):
    out = []
    with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16):
        for i in range(0, len(ids), CODIFICA):
            out.append(vettori(m, al_dispositivo(lotto([enc[k] for k in ids[i:i + CODIFICA]], variante), DEV), variante).cpu())
    return torch.cat(out)


def mrr10(punteggi, candidati, rilevanti):
    tot = 0.0
    for q, ps in candidati.items():
        ordine = [ps[j] for j in np.argsort(-np.asarray(punteggi[q]), kind="stable")[:10]]
        tot += next((1 / (k + 1) for k, p in enumerate(ordine) if p in rilevanti.get(q, [])), 0.0)
    return 100 * tot / len(candidati)


def main():
    d = json.loads((R / "t2" / "dati" / "emb" / "mmarcodev.json").read_text())
    cand, ril = d["candidati"], d["rilevanti"]
    per_variante = {}
    for cartella in map(Path, sys.argv[1:]):
        v = json.loads((cartella / "info.json").read_text())["variante"]
        per_variante.setdefault(v, []).append(cartella)
    for v, cartelle in per_variante.items():
        enc, tab = codifica(v, ["mmarcodev"])
        dom = sorted(cand, key=int); pas = sorted({p for ps in cand.values() for p in ps}, key=int)
        assert all(f"d{q}" in enc for q in dom) and all(f"p{p}" in enc for p in pas), "analisi incompleta"
        for cartella in cartelle:
            m, _, _ = prepara_variante(v)
            m.load_state_dict(torch.load(cartella / "emb.pt", map_location="cpu", weights_only=True))
            if BASE.get(v, v) == "fatt":
                m.ingresso.oov_ngrammi = torch.as_tensor(tab, dtype=torch.long)
            m.to(DEV).eval()
            vq = dict(zip(dom, codifica_tutti(m, enc, [f"d{q}" for q in dom], v)))
            vp = dict(zip(pas, codifica_tutti(m, enc, [f"p{p}" for p in pas], v)))
            punt = {q: [float(vq[q] @ vp[p]) for p in ps] for q, ps in cand.items()}
            r = {"mrr10": mrr10(punt, cand, ril), "bm25_mrr10": mrr10({q: [-k for k in range(len(ps))] for q, ps in cand.items()}, cand, ril)}
            (cartella / "mmarcodev.json").write_text(json.dumps(r, indent=2))
            print(cartella.name, r, flush=True)


if __name__ == "__main__":
    assert mrr10({"1": [0.1, 0.9]}, {"1": ["a", "b"]}, {"1": ["a"]}) == 50.0
    main()
