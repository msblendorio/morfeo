"""T2: from encoder to embedding model, and evaluation on Italian STS-B (protocollo.md).

Identical for all variants: 200,000 mMARCO pairs, 1 epoch, contrastive loss with in-batch negatives,
mean of the position vectors (attention mask, as in sentence-transformers). Hyperparameters fixed before
seeing any results: batch 128, AdamW lr 5e-5, weight decay 0.01, 10% warmup and linear decay, scale 20
(temperature 0.05), bf16, texts already truncated to 96 words and 254 positions.
Metric: Spearman between cosine and score on STS-B test (and dev), before and after the conversion.

Usage, from research/: caffeinate -i fase0/.venv/bin/python t2/embedding.py --esecuzione t2/esecuzioni/bpe-s0-lr0.0006
Writes emb.pt and stsb.json into the run folder.
"""
import argparse
import gzip
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

QUI = Path(__file__).parent
sys.path.insert(0, str(QUI))
import prepara as P  # noqa: E402
from addestra import BASE, CLS, MAX_POS, MULTIPLO, PAD, SEP_ID, al_dispositivo, prepara_variante  # noqa: E402
from modello import ModelloFattorizzato  # noqa: E402

LOTTO, LR, RISCALDAMENTO, SCALA, CODIFICA = 128, 5e-5, 0.10, 20.0, 256


def testi_analizzati(parte):
    testi = {}
    for r in open(P.DATI / f"corpus_{parte}.jsonl", encoding="utf-8"):
        x = json.loads(r); testi[x["id"]] = x["text"]
    for f in sorted((P.DATI / "analisi").glob(f"{parte}-*.jsonl.gz")):
        for r in gzip.open(f, "rt", encoding="utf-8"):
            x = json.loads(r)
            t = testi[x["id"]]
            yield x["id"], [(m.start(), m.end(), m.group()) for m in P.PAROLA.finditer(t)], \
                [tok for fr in x["frasi"] for tok in fr]


def codifica(variante, parti):
    """text id -> dict of arrays (as in Dati.esempio), plus the n-gram table for the factored variant."""
    voci = [(i, g, t) for p in parti for i, g, t in testi_analizzati(p)]
    out, tab = {}, None
    variante = BASE.get(variante, variante)  # T3a: unigram_teste and fatt_lemma use the parent variant's encoding
    if variante != "fatt":
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(P.ENC / f"{variante}.json"))
        es = [P.pezzi(g, t, variante == "bpe_morf") for _, g, t in voci]
        d = P.codifica_subword(tok, es)
        for k, (i, _, _) in enumerate(voci):
            a, b = d["offs"][k], d["offs"][k + 1]
            out[i] = {"ids": d["ids"][a:b], "parola": d["parola"][a:b]}
    else:
        voc = pickle.load(open(P.ENC / "fatt_vocabolario.pkl", "rb"))
        idl = {l: i for i, l in enumerate(voc["lemmi"])}
        idt = {f: i + 1 for i, f in enumerate(voc["tratti"])}
        idu = {u: i for i, u in enumerate(voc["upos"])}
        oov, ido = [], {}
        for i, g, t in voci:
            col = {k: [] for k in ("lemma", "oov", "upos", "tratti", "maiuscole", "parola")}
            P.codifica_fatt(g, t, idl, idt, idu, oov, ido, col)
            out[i] = {"lemma": np.array(col["lemma"]), "oov": np.array(col["oov"]), "upos": np.array(col["upos"]),
                      "tratti": np.array(col["tratti"]).reshape(-1, P.MAX_TRATTI), "maiuscole": np.array(col["maiuscole"]),
                      "parola": np.array(col["parola"])}
        tab = P.tabella_oov(oov)
    vuoti = [i for i, e in out.items() if len(next(iter(e.values()))) == 0]
    assert not vuoti, f"testi senza posizioni: {vuoti[:5]}"
    return out, tab


def lotto(esempi, variante):
    """Unmasked input, truncated to MAX_POS positions, with [CLS] and [SEP]."""
    es = [{k: v[:MAX_POS] for k, v in e.items()} for e in esempi]
    solo_lemma = variante == "fatt_lemma"
    variante = BASE.get(variante, variante)
    chiave = "ids" if variante != "fatt" else "lemma"
    B, L = len(es), -(-(max(len(e[chiave]) for e in es) + 2) // MULTIPLO) * MULTIPLO
    att = np.zeros((B, L), np.int64)
    if variante != "fatt":
        ids = np.full((B, L), PAD, np.int64)
        for r, e in enumerate(es):
            n = len(e["ids"]); ids[r, :n + 2] = np.concatenate([[CLS], e["ids"], [SEP_ID]]); att[r, :n + 2] = 1
        return {"input_ids": ids, "attention_mask": att}
    T = es[0]["tratti"].shape[1]
    o = {"lemma": np.full((B, L), PAD, np.int64), "oov": np.full((B, L), -1, np.int64),
         "upos": np.zeros((B, L), np.int64), "tratti": np.zeros((B, L, T), np.int64),
         "maiuscole": np.zeros((B, L), np.int64), "mascherato": np.zeros((B, L), bool)}
    for r, e in enumerate(es):
        n = len(e["lemma"]); s = slice(1, n + 1)
        o["lemma"][r, 0], o["lemma"][r, n + 1] = CLS, SEP_ID
        for k in ("lemma", "oov", "upos", "tratti", "maiuscole"):
            o[k][r, s] = e[k]
        att[r, :n + 2] = 1
    o["attenzione"] = att
    if solo_lemma:  # as in training: no part of speech or features in the input
        o["upos"][:] = 0; o["tratti"][:] = 0
    return o


def vettori(m, b, variante):
    if BASE.get(variante, variante) != "fatt":
        h = m.bert(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).last_hidden_state
        att = b["attention_mask"]
    else:
        h, att = m.codifica(b), b["attenzione"]
    a = att.unsqueeze(-1).to(h.dtype)
    v = (h * a).sum(1) / a.sum(1)
    return torch.nn.functional.normalize(v.float(), dim=-1)


def stsb(m, enc, coppie, variante, dev):
    m.eval(); out = {}
    with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16):
        for parte in ("dev", "test"):
            cc = [c for c in coppie if c["parte"] == parte]
            sim = []
            for i in range(0, len(cc), CODIFICA):
                g = cc[i:i + CODIFICA]
                va = vettori(m, al_dispositivo(lotto([enc[c["a"]] for c in g], variante), dev), variante)
                vb = vettori(m, al_dispositivo(lotto([enc[c["b"]] for c in g], variante), dev), variante)
                sim.extend((va * vb).sum(-1).tolist())
            out[parte] = 100 * spearmanr(sim, [c["punteggio"] for c in cc]).statistic
    m.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--esecuzione", required=True)
    ap.add_argument("--coppie", type=int, default=None, help="solo per le prove")
    a = ap.parse_args()
    cartella = Path(a.esecuzione)
    info = json.loads((cartella / "info.json").read_text())
    variante, seme = info["variante"], info["seme"]
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(seme)

    t0 = time.time()
    enc, tab = codifica(variante, ["mmarco", "stsb"])
    m, _, _ = prepara_variante(variante)
    stato = torch.load(cartella / "finale.pt", map_location="cpu", weights_only=True)
    m.load_state_dict(stato)
    if BASE.get(variante, variante) == "fatt":  # n-grams of the out-of-vocabulary lemmas in these texts (buffer not saved)
        m.ingresso.oov_ngrammi = torch.as_tensor(tab, dtype=torch.long)
    m.to(dev)
    print(f"{variante} s{seme}: codifica in {time.time() - t0:.0f} s", flush=True)

    coppie_s = [json.loads(r) for r in open(P.DATI / "emb" / "coppie_stsb.jsonl")]
    prima = stsb(m, enc, coppie_s, variante, dev)
    print("prima:", prima, flush=True)

    coppie = [json.loads(r) for r in open(P.DATI / "emb" / "coppie_mmarco.jsonl")]
    presenti = [c for c in coppie if c["a"] in enc and c["b"] in enc]
    if a.coppie is None:
        assert len(presenti) == len(coppie), f"analisi incompleta: {len(presenti)} coppie su {len(coppie)}"
    coppie = presenti[:a.coppie]
    ordine = np.random.default_rng(seme).permutation(len(coppie))
    passi = len(coppie) // LOTTO
    assert passi > 0, "nessuna coppia completa"
    print(f"{len(coppie):,} coppie, {passi} passi", flush=True)
    risc = int(RISCALDAMENTO * passi)
    senza_decay = lambda n: n.endswith("bias") or "LayerNorm" in n or ".norm" in n or "trasforma.2" in n
    gruppi = [{"params": [p for n, p in m.named_parameters() if not senza_decay(n)], "weight_decay": 0.01},
              {"params": [p for n, p in m.named_parameters() if senza_decay(n)], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(gruppi, lr=LR)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s / max(1, risc) if s < risc else max(0.0, (passi - s) / max(1, passi - risc)))
    etichette = torch.arange(LOTTO, device=dev)
    m.train(); t0 = time.time(); ultime = []
    for passo in range(passi):
        g = [coppie[i] for i in ordine[passo * LOTTO:(passo + 1) * LOTTO]]
        with torch.autocast(dev, dtype=torch.bfloat16):
            q = vettori(m, al_dispositivo(lotto([enc[c["a"]] for c in g], variante), dev), variante)
            p = vettori(m, al_dispositivo(lotto([enc[c["b"]] for c in g], variante), dev), variante)
        perdita = torch.nn.functional.cross_entropy(SCALA * q @ p.T, etichette)
        perdita.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        ultime.append(perdita.item())
        if not np.isfinite(ultime[-1]):
            sys.exit(f"perdita non finita al passo {passo}")
        if (passo + 1) % 200 == 0:
            print(f"passo {passo + 1}/{passi}, perdita {np.mean(ultime):.3f}, {time.time() - t0:.0f} s", flush=True)
            ultime = []
    dopo = stsb(m, enc, coppie_s, variante, dev)
    print("dopo:", dopo, flush=True)
    if a.coppie is None:
        torch.save(m.state_dict(), cartella / "emb.pt")
        (cartella / "stsb.json").write_text(json.dumps(
            {"variante": variante, "seme": seme, "prima": prima, "dopo": dopo, "passi": passi,
             "secondi": time.time() - t0}, indent=2))


if __name__ == "__main__":
    main()
