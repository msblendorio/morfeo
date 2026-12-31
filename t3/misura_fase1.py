"""Exploratory measure of 30 Dec 2026, decided AFTER seeing criterion C: MRR@10 on mMARCO dev of the E-fatt
models after phase 1 only (aligned input, e5 body unchanged). Not part of the T3c protocol.
For each phase 1 folder writes emb.pt (whole model, so wic.py and t3d.py read it like the other E-fatt)
and misure_f1.json (STS-B rechecked, MRR@10).
Usage, from research/: fase0/.venv/bin/python t3/misura_fase1.py t3/esecuzioni/efatt-f1-s0-lr0.003 [...]"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import t3c

for cartella in map(Path, sys.argv[1:]):
    info = json.loads((cartella / "info.json").read_text())
    m = t3c.EFatt(info.get("solo_lemma", False))
    m.ingresso.load_state_dict(torch.load(cartella / "ingresso.pt", map_location="cpu", weights_only=True))
    torch.save(m.state_dict(), cartella / "emb.pt")
    m.to(t3c.DEV).eval()
    r = {"stsb": t3c.stsb(m, t3c.prepara_stsb(m))}
    atteso = json.loads((cartella / "stsb_f1.json").read_text())["test"]
    assert abs(r["stsb"]["test"] - atteso) < 0.05, (r, atteso)  # same model as phase 1
    r.update(t3c.mmarcodev(m, True))
    print(cartella.name, r, flush=True)
    (cartella / "misure_f1.json").write_text(json.dumps(r, indent=2, default=float))
