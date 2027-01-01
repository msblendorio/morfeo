"""Checks that the Rust encoder (morfeo package, morfeo-rs) gives exactly the outputs of t3/morfeo_v3.codifica:
same ids for every position of every text and same n-gram table, split by split.
Usage, from research/: fase0/.venv/bin/python t3/verifica_rust_v3.py stsb wic val terzine ud mmarcodev"""
import json
import sys
import time
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "t2")); sys.path.insert(0, str(R / "t3"))
import morfeo
import morfeo_v2
import morfeo_v3
import pickle
import prepara as P

voc = pickle.load(open(P.ENC / "fatt_vocabolario.pkl", "rb"))
idl = {l: i for i, l in enumerate(voc["lemmi"])}; idt = {f: i + 1 for i, f in enumerate(voc["tratti"])}
idu = {u: i for i, u in enumerate(voc["upos"])}
c = morfeo_v3.Compilatore()
m = morfeo.Morfeo(str(P.ENC / "morfeo-v3.json"))
esito = {}
for parte in sys.argv[1:]:
    m.azzera_oov()
    oov, ido = [], {}
    n = pos = diversi = 0; tpy = trs = 0.0; esempi = []
    for r in open(P.DATI / f"corpus_{parte}.jsonl", encoding="utf-8"):
        testo = json.loads(r)["text"]
        t0 = time.perf_counter()
        t = morfeo_v2.ripara(testo)  # as morfeo_v2.codifica
        col = {k: [] for k in ("lemma", "oov", "upos", "tratti", "maiuscole", "parola")}
        P.codifica_fatt([(x.start(), x.end(), x.group()) for x in P.PAROLA.finditer(t)], c.token(t), idl, idt, idu, oov, ido, col)
        t1 = time.perf_counter()
        rs = m.codifica(testo)
        trs += time.perf_counter() - t1; tpy += t1 - t0
        n += 1; pos += len(col["lemma"])
        if col != rs:
            diversi += 1
            if len(esempi) < 5:
                esempi.append(testo[:200])
    uguale_oov = np.array_equal(P.tabella_oov(oov), np.array(m.tabella_oov()))
    esito[parte] = {"testi": n, "posizioni": pos, "testi_diversi": diversi, "tabella_oov_uguale": bool(uguale_oov),
                    "secondi_python": round(tpy, 1), "secondi_rust": round(trs, 1), "esempi_diversi": esempi}
    print(parte, json.dumps(esito[parte], ensure_ascii=False), flush=True)
p = R / "t3/risultati-verifica-rust-v3.json"
vecchio = json.loads(p.read_text()) if p.exists() else {}
p.write_text(json.dumps({**vecchio, **esito}, indent=2, ensure_ascii=False))
