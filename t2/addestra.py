"""T2: pre-training with whole-word masking, identical for the four variants (protocollo.md).

Saves a checkpoint every 1,000 steps and, if relaunched with the same arguments, resumes from there.
Usage, from research/ (under caffeinate):
  caffeinate -i fase0/.venv/bin/python t2/addestra.py --variante bpe --seme 0 --lr 3e-4 [--passi 2000]
"""
import argparse
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

QUI = Path(__file__).parent
sys.path.insert(0, str(QUI))
from modello import ModelloFattorizzato, ModelloSubwordTeste, conta_parametri, modello_subword  # noqa: E402
from prepara import ENC, N_HASH  # noqa: E402

LOTTO, PASSATE, RISCALDAMENTO, MASCHERA = 128, 4, 0.06, 0.15
MAX_POS = 254  # + [CLS] and [SEP]
PAD, UNK, CLS, SEP_ID, MASK = 0, 1, 2, 3, 4
OGNI = 1_000
N_VAL = 2_000
MULTIPLO = 32
BASE = {"unigram_teste": "unigram", "fatt_lemma": "fatt"}  # T3a: variants that reuse another variant's data  # rounded batch lengths: few distinct shapes, less GPU (mps) memory used


class Dati:
    def __init__(self, variante, parte):
        nome = BASE.get(variante, variante)
        self.d = dict(np.load(ENC / f"{nome}_{parte}.npz"))
        if variante == "unigram_teste":  # grammatical labels per token (t3/prepara_teste.py)
            self.d.update(np.load(ENC / f"unigram_teste_{parte}.npz"))
        self.offs = self.d.pop("offs")
        self.n = len(self.offs) - 1

    def esempio(self, i):
        a, b = self.offs[i], min(self.offs[i + 1], self.offs[i] + MAX_POS)
        return {k: v[a:b] for k, v in self.d.items()}


def scegli_maschera(parola, rng):
    """Per position: 0 normal, 1 [MASK], 2 random, 3 unchanged but to be predicted (80/10/10 per word)."""
    n_par = int(parola.max()) + 1
    scelte = rng.random(n_par) < MASCHERA
    if not scelte.any():
        scelte[rng.integers(n_par)] = True
    azione = np.where(scelte, rng.choice([1, 2, 3], size=n_par, p=[0.8, 0.1, 0.1]), 0)
    return azione[parola]


def lotto_subword(esempi, rng, n_voci, tipo_valore=None, n_tipi=0):
    """With tipo_valore (Unigram + heads): also the grammatical labels on the first token of each masked word."""
    L = -(-(max(len(e["ids"]) for e in esempi) + 2) // MULTIPLO) * MULTIPLO
    ids = np.full((len(esempi), L), PAD, np.int64)
    et = np.full((len(esempi), L), -100, np.int64)
    att = np.zeros((len(esempi), L), np.int64)
    if tipo_valore:
        eu = np.full((len(esempi), L), -1, np.int64); etr = np.zeros((len(esempi), L, n_tipi), np.int64)
    for r, e in enumerate(esempi):
        x = e["ids"].astype(np.int64)
        az = scegli_maschera(e["parola"], rng)
        y = np.where(az > 0, x, -100)
        x = np.where(az == 1, MASK, x)
        x = np.where(az == 2, rng.integers(5, n_voci, size=len(x)), x)
        n = len(x)
        ids[r, :n + 2] = np.concatenate([[CLS], x, [SEP_ID]]); et[r, 1:n + 1] = y; att[r, :n + 2] = 1
        if tipo_valore:
            primo = np.r_[True, e["parola"][1:] != e["parola"][:-1]]
            for j in np.nonzero(primo & (az > 0))[0]:
                eu[r, j + 1] = e["upos"][j]
                for f in e["tratti"][j][e["tratti"][j] > 0]:
                    t, v = tipo_valore[f]; etr[r, j + 1, t] = v
    out = {"input_ids": ids, "labels": et, "attention_mask": att}
    if tipo_valore:
        out.update(etichetta_upos=eu, etichetta_tratti=etr)
    return out


def lotto_fatt(esempi, rng, n_lemmi, tipo_valore, n_tipi):
    B, L = len(esempi), -(-(max(len(e["lemma"]) for e in esempi) + 2) // MULTIPLO) * MULTIPLO
    out = {"lemma": np.full((B, L), PAD, np.int64), "oov": np.full((B, L), -1, np.int64),
           "upos": np.zeros((B, L), np.int64), "tratti": np.zeros((B, L, esempi[0]["tratti"].shape[1]), np.int64),
           "maiuscole": np.zeros((B, L), np.int64), "mascherato": np.zeros((B, L), bool),
           "attenzione": np.zeros((B, L), np.int64), "etichetta_lemma": np.full((B, L), -1, np.int64),
           "etichetta_upos": np.zeros((B, L), np.int64), "etichetta_tratti": np.zeros((B, L, n_tipi), np.int64)}
    for r, e in enumerate(esempi):
        n = len(e["lemma"]); s = slice(1, n + 1)
        az = scegli_maschera(e["parola"], rng)
        lem, oov = e["lemma"].astype(np.int64), e["oov"].astype(np.int64)
        up, tr, mai = e["upos"].astype(np.int64), e["tratti"].astype(np.int64), e["maiuscole"].astype(np.int64)
        da = az > 0
        out["etichetta_lemma"][r, s] = np.where(da, lem, -1)
        out["etichetta_upos"][r, s] = up
        et = np.zeros((n, n_tipi), np.int64)
        for j in np.nonzero(da)[0]:
            for f in tr[j][tr[j] > 0]:
                t, v = tipo_valore[f]; et[j, t] = v
        out["etichetta_tratti"][r, s] = et
        cas = az == 2  # random word: a lemma from the vocabulary, without features
        lem = np.where(cas, rng.integers(5, n_lemmi, size=n), lem)
        oov = np.where(cas, -1, oov); up = np.where(cas, 0, up); mai = np.where(cas, 0, mai)
        tr = np.where(cas[:, None], 0, tr)
        out["lemma"][r, 0], out["lemma"][r, n + 1] = CLS, SEP_ID
        out["lemma"][r, s], out["oov"][r, s], out["upos"][r, s] = lem, oov, up
        out["tratti"][r, s], out["maiuscole"][r, s] = tr, mai
        out["mascherato"][r, s] = az == 1
        out["attenzione"][r, :n + 2] = 1
    return out


def perdita_subword(m, b):
    """Like the BertForMaskedLM loss, but vocabulary predictions are computed only on the positions
    to be predicted (as in the factored variant): same loss, much less memory."""
    h = m.bert(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).last_hidden_state
    sel = b["labels"] != -100
    return torch.nn.functional.cross_entropy(m.cls(h[sel]), b["labels"][sel])


def perdita_teste(m, b):
    h = m.bert(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).last_hidden_state
    sel = b["labels"] != -100
    return torch.nn.functional.cross_entropy(m.cls(h[sel]), b["labels"][sel]) + \
        m.perdita_grammatica(h, b["etichetta_upos"], b["etichetta_tratti"])


def senza_grammatica(b):
    """T3a, factored lemma-only: part of speech and features removed from the input (kept as targets)."""
    b["upos"] = np.zeros_like(b["upos"]); b["tratti"] = np.zeros_like(b["tratti"])
    return b


def prepara_variante(variante):
    n_voci = 32_000
    if variante in ("bpe", "unigram", "bpe_morf"):
        return modello_subword(n_voci), (lambda es, rng: lotto_subword(es, rng, n_voci)), perdita_subword
    voc = pickle.load(open(ENC / "fatt_vocabolario.pkl", "rb"))
    tipi = sorted({f.split("=")[0] for f in voc["tratti"]})
    valori = {t: sorted(f for f in voc["tratti"] if f.split("=")[0] == t) for t in tipi}
    tipo_valore = {i + 1: (tipi.index(f.split("=")[0]), valori[f.split("=")[0]].index(f) + 1)
                   for i, f in enumerate(voc["tratti"])}
    dim_tipi = [len(valori[t]) + 1 for t in tipi]
    if variante == "unigram_teste":
        m = ModelloSubwordTeste(n_voci, len(voc["upos"]), dim_tipi)
        return m, (lambda es, rng: lotto_subword(es, rng, n_voci, tipo_valore, len(tipi))), perdita_teste
    oov = np.load(ENC / "fatt_oov_ngrammi.npy")
    m = ModelloFattorizzato(len(voc["lemmi"]), N_HASH, len(voc["upos"]), len(voc["tratti"]), dim_tipi, oov)
    lotto = lambda es, rng: lotto_fatt(es, rng, len(voc["lemmi"]), tipo_valore, len(tipi))
    if variante == "fatt_lemma":
        return m, (lambda es, rng: senza_grammatica(lotto(es, rng))), (lambda m, b: m(b))
    return m, lotto, (lambda m, b: m(b))


def al_dispositivo(b, dev):
    return {k: torch.as_tensor(v, device=dev) for k, v in b.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variante", choices=["bpe", "unigram", "bpe_morf", "fatt", "unigram_teste", "fatt_lemma"], required=True)
    ap.add_argument("--seme", type=int, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--passi", type=int, default=None, help="si ferma prima (prove del tasso di apprendimento)")
    ap.add_argument("--uscita", default=None)
    a = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(a.seme)
    uscita = Path(a.uscita or QUI / "esecuzioni" / (f"{a.variante}-s{a.seme}-lr{a.lr:g}" + ("" if a.passi is None else f"-prova{a.passi}")))
    uscita.mkdir(parents=True, exist_ok=True)

    modello, crea_lotto, perdita_di = prepara_variante(a.variante)
    modello.to(dev)
    tr, va = Dati(a.variante, "train"), Dati(a.variante, "val")
    per_passata = math.ceil(tr.n / LOTTO)
    totale = PASSATE * per_passata
    fine = min(totale, a.passi or totale)
    risc = int(RISCALDAMENTO * totale)
    senza_decay = lambda n: n.endswith("bias") or "LayerNorm" in n or ".norm" in n or "trasforma.2" in n
    gruppi = [{"params": [p for n, p in modello.named_parameters() if not senza_decay(n)], "weight_decay": 0.01},
              {"params": [p for n, p in modello.named_parameters() if senza_decay(n)], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(gruppi, lr=a.lr, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s / max(1, risc) if s < risc else max(0.0, (totale - s) / max(1, totale - risc)))

    passo = 0
    ck = uscita / "ultimo.pt"
    if ck.exists():
        st = torch.load(ck, map_location=dev, weights_only=False)
        modello.load_state_dict(st["modello"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        passo = st["passo"]
        print(f"ripreso dal passo {passo}", flush=True)
    else:
        info = {**vars(a), "parametri": conta_parametri(modello), "esempi_train": tr.n, "passi_totali": totale,
                "dispositivo": dev, "torch": torch.__version__}
        (uscita / "info.json").write_text(json.dumps(info, indent=2))
        print(json.dumps(info), flush=True)

    def valuta():
        modello.eval(); rng = np.random.default_rng(12345); tot = 0.0; n = 0
        with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16):
            for i in range(0, min(N_VAL, va.n), LOTTO):
                es = [va.esempio(j) for j in range(i, min(i + LOTTO, N_VAL, va.n))]
                tot += perdita_di(modello, al_dispositivo(crea_lotto(es, rng), dev)).item() * len(es); n += len(es)
        modello.train()
        return tot / n

    log = open(uscita / "log.jsonl", "a")
    modello.train()
    t0, ultime, posizioni = time.time(), [], 0
    while passo < fine:
        passata, k = divmod(passo, per_passata)
        ordine = np.random.default_rng(a.seme * 1000 + passata).permutation(tr.n)
        idx = ordine[k * LOTTO:(k + 1) * LOTTO]
        rng = np.random.default_rng([a.seme, passo])
        b = crea_lotto([tr.esempio(i) for i in idx], rng)
        posizioni += int(b["attention_mask" if "attention_mask" in b else "attenzione"].sum())
        with torch.autocast(dev, dtype=torch.bfloat16):
            perdita = perdita_di(modello, al_dispositivo(b, dev))
        perdita.backward()
        torch.nn.utils.clip_grad_norm_(modello.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        passo += 1
        ultime.append(perdita.item())
        if not math.isfinite(ultime[-1]):
            log.write(json.dumps({"passo": passo, "divergenza": True}) + "\n"); log.flush()
            sys.exit(f"perdita non finita al passo {passo}")
        if passo % 100 == 0:
            dt = time.time() - t0
            r = {"passo": passo, "perdita": float(np.mean(ultime)), "lr": sched.get_last_lr()[0],
                 "posizioni_al_secondo": posizioni / dt, "ore_mancanti": (fine - passo) * dt / 100 / 3600}
            log.write(json.dumps(r) + "\n"); log.flush(); print(r, flush=True)
            t0, ultime, posizioni = time.time(), [], 0
        if passo % OGNI == 0 or passo == fine:
            r = {"passo": passo, "perdita_convalida": valuta()}
            log.write(json.dumps(r) + "\n"); log.flush(); print(r, flush=True)
            tmp = uscita / "ultimo.tmp"
            torch.save({"modello": modello.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "passo": passo}, tmp)
            os.replace(tmp, ck)
    if passo == totale:
        torch.save(modello.state_dict(), uscita / "finale.pt")
    print("fatto", flush=True)


if __name__ == "__main__":
    main()
