"""T3c: factorized input on multilingual-e5-small (t3/protocollo-t3c.md).

Commands, from research/ (under caffeinate):
  fase0/.venv/bin/python t3/t3c.py prepara                         # teacher tokens for the T2 corpus
  fase0/.venv/bin/python t3/t3c.py fase1 --seme 0 --lr 3e-3 [--passi 1000] [--solo_lemma]
  fase0/.venv/bin/python t3/t3c.py fase2 --modello fatt --seme 0 --da t3/esecuzioni/efatt-f1-s0-lr0.003
  fase0/.venv/bin/python t3/t3c.py fase2 --modello ridotto --seme 0
  fase0/.venv/bin/python t3/t3c.py misura --modello orig|ridotto   # without training
Outputs in t3/esecuzioni/<nome>/: log.jsonl, stsb*.json, mmarcodev.json, ingresso.pt (phase 1), emb.pt (phase 2).

Implementation choices (not fixed by the protocol):
- e5 prefixes as in the original: "query: " for STS-B and for mMARCO queries, "passage: " for passages.
  The E-fatt student has no prefixes.
- Phase 1: AdamW (0.9; 0.98), weight decay 0.01, 6% warmup and linear decay as in T2; loss =
  (1 - cosine) + mean squared error, unweighted. Frozen body without dropout; words truncated in either
  model do not enter the loss (b).
- Phase 2: as t2/embedding.py (batch 128, scale 20, 10% warmup, clip 1, bf16) with learning rate 2e-5;
  teacher and E-ridotto texts truncated to 256 tokens.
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
from torch import nn
from transformers import AutoModel, AutoTokenizer

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "t2"))
import prepara as P  # noqa: E402
from addestra import CLS, SEP_ID, al_dispositivo  # noqa: E402
from embedding import codifica as codifica_fatt, lotto as lotto_fatt  # noqa: E402
from misura_mmarcodev import mrr10  # noqa: E402
from modello import IngressoFattorizzato, conta_parametri  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ORIG, RIDOTTO = "intfloat/multilingual-e5-small", "alphaedge-ai/multilingual-e5-small-ita-32768"
USCITA = R / "t3" / "esecuzioni"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
LOTTO, MAX_TOK, MAX_PAROLE, CODIFICA = 128, 256, P.PAROLE_PER_ESEMPIO, 256
OGNI, N_VAL = 1_000, 2_000
TESTI = {}  # id -> text, for the token models


# ---------------------------------------------------------------- models

class EFatt(nn.Module):
    """e5 body with the factorized input of T2 in place of the token table."""

    def __init__(self, solo_lemma=False):
        super().__init__()
        self.bert = AutoModel.from_pretrained(ORIG, add_pooling_layer=False)
        voc = pickle.load(open(P.ENC / "fatt_vocabolario.pkl", "rb"))
        d = self.bert.config.hidden_size
        self.ingresso = IngressoFattorizzato(len(voc["lemmi"]), P.N_HASH, len(voc["upos"]), len(voc["tratti"]), d,
                                             np.load(P.ENC / "fatt_oov_ngrammi.npy"))
        self.solo_lemma = solo_lemma
        # Protocol initialization: lemma = mean of the e5 vectors of its tokens; UPOS, features and capitalization
        # at zero; n-grams N(0; 0.02).
        tok = AutoTokenizer.from_pretrained(ORIG)
        W = self.bert.embeddings.word_embeddings.weight.data
        speciali = {"[PAD]": tok.pad_token_id, "[UNK]": tok.unk_token_id, "[CLS]": tok.cls_token_id,
                    "[SEP]": tok.sep_token_id, "[MASK]": tok.mask_token_id}
        with torch.no_grad():
            for i, l in enumerate(voc["lemmi"]):
                ids = [speciali[l]] if l in speciali else tok(l, add_special_tokens=False).input_ids or [tok.unk_token_id]
                self.ingresso.lemma.weight[i] = W[ids].mean(0)
            nn.init.normal_(self.ingresso.hash.weight, std=0.02); self.ingresso.hash.weight[-1].zero_()
            for m in (self.ingresso.upos, self.ingresso.tratti, self.ingresso.maiuscole):
                m.weight.zero_()
        self.bert.embeddings.word_embeddings = nn.Embedding(1, d)  # the 250k-token table is no longer needed
        self.bert.embeddings.word_embeddings.requires_grad_(False)

    def stati(self, b):
        if self.solo_lemma:
            b = {**b, "upos": torch.zeros_like(b["upos"]), "tratti": torch.zeros_like(b["tratti"])}
        x = self.ingresso(b["lemma"], b["oov"], b["upos"], b["tratti"], b["maiuscole"], b["mascherato"])
        return self.bert(inputs_embeds=x, attention_mask=b["attenzione"]).last_hidden_state, b["attenzione"]


class EToken(nn.Module):
    def __init__(self, nome):
        super().__init__()
        self.bert = AutoModel.from_pretrained(nome, add_pooling_layer=False)
        self.tok = AutoTokenizer.from_pretrained(nome)

    def stati(self, b):
        return self.bert(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).last_hidden_state, b["attention_mask"]


def media(h, att):
    a = att.unsqueeze(-1).to(h.dtype)
    return (h * a).sum(1) / a.sum(1)


def vettori(m, ids, ruolo, enc=None):
    """Normalized embeddings of a list of texts (by id). ruolo: 'query' or 'passage' (token models only)."""
    if isinstance(m, EFatt):
        b = lotto_fatt([enc[i] for i in ids], "fatt")
    else:
        b = dict(m.tok([f"{ruolo}: {TESTI[i]}" for i in ids], padding=True, truncation=True, max_length=MAX_TOK,
                       return_tensors="np"))
        b.pop("token_type_ids", None)
    h, att = m.stati(al_dispositivo(b, DEV))
    return nn.functional.normalize(media(h, att).float(), dim=-1)


def carica_testi(parti):
    for p in parti:
        for r in open(P.DATI / f"corpus_{p}.jsonl", encoding="utf-8"):
            x = json.loads(r); TESTI[x["id"]] = x["text"]


# ---------------------------------------------------------------- measures

def stsb(m, enc=None):
    coppie = [json.loads(r) for r in open(P.DATI / "emb" / "coppie_stsb.jsonl")]
    m.eval(); out = {}
    with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16):
        for parte in ("dev", "test"):
            cc = [c for c in coppie if c["parte"] == parte]
            sim = []
            for i in range(0, len(cc), CODIFICA):
                g = cc[i:i + CODIFICA]
                sim += (vettori(m, [c["a"] for c in g], "query", enc) * vettori(m, [c["b"] for c in g], "query", enc)).sum(-1).tolist()
            out[parte] = 100 * spearmanr(sim, [c["punteggio"] for c in cc]).statistic
    return out


def mmarcodev(m, fatt):
    d = json.loads((P.DATI / "emb" / "mmarcodev.json").read_text())
    cand, ril = d["candidati"], d["rilevanti"]
    enc = None
    if fatt:
        enc, tab = codifica_fatt("fatt", ["mmarcodev"])
        m.ingresso.oov_ngrammi = torch.as_tensor(tab, dtype=torch.long, device=DEV)
    else:
        carica_testi(["mmarcodev"])
    dom = sorted(cand, key=int); pas = sorted({p for ps in cand.values() for p in ps}, key=int)
    m.eval()

    def tutti(ids, ruolo):
        with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16):
            return torch.cat([vettori(m, ids[i:i + CODIFICA], ruolo, enc).cpu() for i in range(0, len(ids), CODIFICA)])
    vq = dict(zip(dom, tutti([f"d{q}" for q in dom], "query")))
    vp = dict(zip(pas, tutti([f"p{p}" for p in pas], "passage")))
    return {"mrr10": mrr10({q: [float(vq[q] @ vp[p]) for p in ps] for q, ps in cand.items()}, cand, ril)}


def prepara_stsb(m):
    """Encodes the mMARCO-it (pairs) and STS-B texts for the model; for E-fatt, updates the n-gram table."""
    if isinstance(m, EFatt):
        enc, tab = codifica_fatt("fatt", ["mmarco", "stsb"])
        m.ingresso.oov_ngrammi = torch.as_tensor(tab, dtype=torch.long, device=DEV)
        return enc
    carica_testi(["mmarco", "stsb"])
    return None


# ---------------------------------------------------------------- prepara (teacher tokens)

def prepara():
    tok = AutoTokenizer.from_pretrained(ORIG)
    for parte in ("train", "val"):
        studente = np.load(P.ENC / f"fatt_{parte}.npz")
        offs_s, par_s = studente["offs"], studente["parola"]
        gruppi = [[w[2] for w in g] for testo, t in P.leggi(parte) for g, _ in P.pezzi_di_articolo(testo, t)]
        assert len(gruppi) == len(offs_s) - 1, f"{parte}: {len(gruppi)} esempi contro {len(offs_s) - 1} dello studente"
        ids, parole, offs = [], [], [0]
        for i in range(0, len(gruppi), 4096):
            e = tok([["query:"] + g for g in gruppi[i:i + 4096]], is_split_into_words=True, truncation=True, max_length=512)
            for k in range(len(e["input_ids"])):
                ids += e["input_ids"][k]
                parole += [-1 if w in (None, 0) else w - 1 for w in e.word_ids(k)]  # -1: prefix and special tokens
                offs.append(len(ids))
        # alignment check: same words per example (the student has one or more positions per word)
        n_s = np.array([par_s[a:b].max() + 1 for a, b in zip(offs_s[:-1], offs_s[1:])])
        n_m = np.array([len(g) for g in gruppi])
        print(f"{parte}: {len(gruppi):,} esempi, {len(ids) / len(gruppi):.1f} token del maestro per esempio, "
              f"parole uguali in {(n_s == n_m).mean():.2%} degli esempi", flush=True)
        assert (n_s == n_m).mean() > 0.99
        np.savez(P.ENC / f"e5_{parte}.npz", ids=np.array(ids, np.int32), parola=np.array(parole, np.int16),
                 offs=np.array(offs, np.int64))


# ---------------------------------------------------------------- phase 1

class Coppie:
    """Example i: student positions (as t2/addestra.Dati) and teacher tokens."""

    def __init__(self, parte):
        self.s = dict(np.load(P.ENC / f"fatt_{parte}.npz")); self.os = self.s.pop("offs")
        self.m = dict(np.load(P.ENC / f"e5_{parte}.npz")); self.om = self.m.pop("offs")
        self.n = len(self.os) - 1

    def lotto(self, idx):
        es = [{k: v[self.os[i]:self.os[i + 1]] for k, v in self.s.items()} for i in idx]
        b = lotto_fatt(es, "fatt")
        L = b["lemma"].shape[1]
        b["parola_s"] = np.full((len(idx), L), -1, np.int64)
        for r, e in enumerate(es):
            n = min(len(e["parola"]), L - 2); b["parola_s"][r, 1:n + 1] = e["parola"][:n]
        Lm = max(self.om[i + 1] - self.om[i] for i in idx)
        b["input_ids"] = np.ones((len(idx), Lm), np.int64)  # 1 = e5 pad
        b["attention_mask"] = np.zeros((len(idx), Lm), np.int64)
        b["parola_m"] = np.full((len(idx), Lm), -1, np.int64)
        for r, i in enumerate(idx):
            a, z = self.om[i], self.om[i + 1]
            b["input_ids"][r, :z - a] = self.m["ids"][a:z]; b["attention_mask"][r, :z - a] = 1
            b["parola_m"][r, :z - a] = self.m["parola"][a:z]
        return b


def medie_parole(h, w):
    """Mean of the states per word: (B, MAX_PAROLE, d) and number of units per word."""
    oh = nn.functional.one_hot(w.clamp(min=0), MAX_PAROLE).to(h.dtype) * (w >= 0).unsqueeze(-1).to(h.dtype)
    n = oh.sum(1)
    return (oh.transpose(1, 2) @ h) / n.clamp(min=1).unsqueeze(-1), n


def perdita_distillazione(studente, maestro, b):
    with torch.no_grad():
        hm, attm = maestro.stati({"input_ids": b["input_ids"], "attention_mask": b["attention_mask"]})
    hs, atts = studente.stati(b)
    hm, hs = hm.float(), hs.float()
    coseno = nn.functional.cosine_similarity(media(hs, atts), media(hm, attm), dim=-1).mean()
    ps, ns = medie_parole(hs, b["parola_s"]); pm, nm = medie_parole(hm, b["parola_m"])
    valide = (ns > 0) & (nm > 0)
    mse = ((ps - pm) ** 2).mean(-1)[valide].mean()
    return 1 - coseno + mse, (1 - coseno).item(), mse.item()


def fase1(a):
    torch.manual_seed(a.seme)
    nome = f"efatt{'_lemma' if a.solo_lemma else ''}-f1-s{a.seme}-lr{a.lr:g}" + (f"-prova{a.passi}" if a.passi else "")
    uscita = USCITA / nome; uscita.mkdir(parents=True, exist_ok=True)
    studente = EFatt(a.solo_lemma).to(DEV).eval()
    studente.requires_grad_(False); studente.ingresso.requires_grad_(True)
    maestro = EToken(ORIG).to(DEV).eval()
    tr, va = Coppie("train"), Coppie("val")
    totale = math.ceil(tr.n / LOTTO); fine = min(totale, a.passi or totale); risc = int(0.06 * totale)
    nomi = [(n, p) for n, p in studente.ingresso.named_parameters() if n != "maschera"]
    opt = torch.optim.AdamW([p for _, p in nomi], lr=a.lr, betas=(0.9, 0.98), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s / max(1, risc) if s < risc else max(0.0, (totale - s) / max(1, totale - risc)))
    passo, ck = 0, uscita / "ultimo.pt"
    if ck.exists():
        st = torch.load(ck, map_location=DEV, weights_only=False)
        studente.ingresso.load_state_dict(st["ingresso"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        passo = st["passo"]; print(f"ripreso dal passo {passo}", flush=True)
    else:
        info = {**vars(a), "parametri": conta_parametri(studente) - studente.bert.embeddings.word_embeddings.weight.numel(),
                "parametri_ingresso": conta_parametri(studente.ingresso), "esempi_train": tr.n, "passi_totali": totale}
        (uscita / "info.json").write_text(json.dumps(info, indent=2)); print(json.dumps(info), flush=True)

    def valuta():
        tot = n = 0
        with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16):
            for i in range(0, min(N_VAL, va.n), LOTTO):
                idx = range(i, min(i + LOTTO, N_VAL, va.n))
                tot += perdita_distillazione(studente, maestro, al_dispositivo(va.lotto(idx), DEV))[0].item() * len(idx); n += len(idx)
        return tot / n

    log = open(uscita / "log.jsonl", "a"); t0, ultime = time.time(), []
    ordine = np.random.default_rng(a.seme).permutation(tr.n)
    while passo < fine:
        b = al_dispositivo(tr.lotto(ordine[passo * LOTTO:(passo + 1) * LOTTO]), DEV)
        with torch.autocast(DEV, dtype=torch.bfloat16):
            perdita, c, e = perdita_distillazione(studente, maestro, b)
        perdita.backward()
        torch.nn.utils.clip_grad_norm_([p for _, p in nomi], 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        passo += 1; ultime.append((perdita.item(), c, e))
        if not math.isfinite(ultime[-1][0]):
            log.write(json.dumps({"passo": passo, "divergenza": True}) + "\n"); log.flush()
            sys.exit(f"perdita non finita al passo {passo}")
        if passo % 100 == 0 or passo == fine:
            dt = time.time() - t0; u = np.mean(ultime, 0)
            r = {"passo": passo, "perdita": u[0], "coseno": u[1], "mse": u[2], "lr": sched.get_last_lr()[0],
                 "ore_mancanti": (fine - passo) * dt / len(ultime) / 3600}
            log.write(json.dumps(r) + "\n"); log.flush(); print(r, flush=True); t0, ultime = time.time(), []
        if passo % OGNI == 0 or passo == fine:
            r = {"passo": passo, "perdita_convalida": valuta()}
            log.write(json.dumps(r) + "\n"); log.flush(); print(r, flush=True)
            torch.save({"ingresso": studente.ingresso.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "passo": passo}, uscita / "ultimo.tmp")
            os.replace(uscita / "ultimo.tmp", ck)
    if passo == totale:
        torch.save(studente.ingresso.state_dict(), uscita / "ingresso.pt")
        enc = prepara_stsb(studente)
        r = stsb(studente, enc); print("STS-B dopo la fase 1:", r, flush=True)
        (uscita / "stsb_f1.json").write_text(json.dumps(r, indent=2))
    print("fatto", flush=True)


# ---------------------------------------------------------------- phase 2 and measures without training

def fase2(a):
    torch.manual_seed(a.seme)
    if a.modello == "fatt":
        da = Path(a.da); info = json.loads((da / "info.json").read_text())
        m = EFatt(info.get("solo_lemma", False))
        m.ingresso.load_state_dict(torch.load(da / "ingresso.pt", map_location="cpu", weights_only=True))
        nome = f"efatt{'_lemma' if m.solo_lemma else ''}-s{a.seme}"
    else:
        m = EToken(RIDOTTO); nome = f"eridotto-s{a.seme}"
    uscita = USCITA / (nome + (f"-prova{a.coppie}" if a.coppie else "")); uscita.mkdir(parents=True, exist_ok=True)
    m.to(DEV)
    enc = prepara_stsb(m)
    prima = stsb(m, enc); print("prima:", prima, flush=True)
    coppie = [json.loads(r) for r in open(P.DATI / "emb" / "coppie_mmarco.jsonl")][:a.coppie]
    ordine = np.random.default_rng(a.seme).permutation(len(coppie))
    passi = len(coppie) // LOTTO; risc = int(0.10 * passi)
    senza_decay = lambda n: n.endswith("bias") or "LayerNorm" in n
    par = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": [p for n, p in par if not senza_decay(n)], "weight_decay": 0.01},
                             {"params": [p for n, p in par if senza_decay(n)], "weight_decay": 0.0}], lr=2e-5)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s / max(1, risc) if s < risc else max(0.0, (passi - s) / max(1, passi - risc)))
    etichette = torch.arange(LOTTO, device=DEV)
    m.train(); t0 = time.time(); ultime = []
    log = open(uscita / "log.jsonl", "a")
    for passo in range(passi):
        g = [coppie[i] for i in ordine[passo * LOTTO:(passo + 1) * LOTTO]]
        with torch.autocast(DEV, dtype=torch.bfloat16):
            q = vettori(m, [c["a"] for c in g], "query", enc); p = vettori(m, [c["b"] for c in g], "passage", enc)
        perdita = nn.functional.cross_entropy(20.0 * q @ p.T, etichette)
        perdita.backward()
        torch.nn.utils.clip_grad_norm_([p for _, p in par], 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        ultime.append(perdita.item())
        if not math.isfinite(ultime[-1]):
            sys.exit(f"perdita non finita al passo {passo}")
        if (passo + 1) % 200 == 0 or passo + 1 == passi:
            r = {"passo": passo + 1, "perdita": float(np.mean(ultime)), "secondi": time.time() - t0}
            log.write(json.dumps(r) + "\n"); log.flush(); print(r, flush=True); ultime = []
    dopo = stsb(m, enc); print("dopo:", dopo, flush=True)
    (uscita / "stsb.json").write_text(json.dumps({"modello": nome, "seme": a.seme, "prima": prima, "dopo": dopo,
                                                  "passi": passi, "da": a.da}, indent=2))
    if not a.coppie:
        torch.save(m.state_dict(), uscita / "emb.pt")
        r = mmarcodev(m, a.modello == "fatt"); print(r, flush=True)
        (uscita / "mmarcodev.json").write_text(json.dumps(r, indent=2))


def misura(a):
    m = EToken({"orig": ORIG, "ridotto": RIDOTTO}[a.modello]).to(DEV)
    uscita = USCITA / f"e{a.modello}"; uscita.mkdir(parents=True, exist_ok=True)
    r = {"stsb": stsb(m, prepara_stsb(m))}; print(r, flush=True)
    if not a.senza_mmarco:
        r.update(mmarcodev(m, False)); print(r, flush=True)
    (uscita / "misure.json").write_text(json.dumps(r, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="comando", required=True)
    sp.add_parser("prepara")
    f1 = sp.add_parser("fase1"); f1.add_argument("--seme", type=int, required=True); f1.add_argument("--lr", type=float, required=True)
    f1.add_argument("--passi", type=int); f1.add_argument("--solo_lemma", action="store_true")
    f2 = sp.add_parser("fase2"); f2.add_argument("--modello", choices=["fatt", "ridotto"], required=True)
    f2.add_argument("--seme", type=int, required=True); f2.add_argument("--da"); f2.add_argument("--coppie", type=int, help="solo prove")
    mi = sp.add_parser("misura"); mi.add_argument("--modello", choices=["orig", "ridotto"], required=True)
    mi.add_argument("--senza_mmarco", action="store_true")
    a = ap.parse_args()
    {"prepara": lambda: prepara(), "fase1": lambda: fase1(a), "fase2": lambda: fase2(a), "misura": lambda: misura(a)}[a.comando]()


if __name__ == "__main__":
    main()
