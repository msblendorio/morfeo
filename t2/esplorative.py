"""T2, exploratory measures (protocollo.md, Misure 3), on the 12 models.

1. Phase 0 v1 triplets, with the embedding models (emb.pt): a win if cos(anchor, positive) > cos(anchor,
   negative); per group (morphology, control) and per phenomenon; sanity as in fase0/valuta.py.
2. Probes on UD ISDT, with the frozen pre-trained encoders (finale.pt): word vector = mean of its
   positions, for each layer (0 = input, 8 = last). Linear classifier (logistic regression, Adam,
   300 full-batch steps, weight decay 1e-4, seed 0) trained on dev, evaluated on test, for UPOS and six features
   (value, or "_" if absent). On the factored variant the probe is biased: UPOS and features are in the input.
Usage, from research/: fase0/.venv/bin/python t2/esplorative.py | tee t2/risultati-esplorative.txt
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import torch

QUI = Path(__file__).parent
sys.path.insert(0, str(QUI))
import prepara as P  # noqa: E402
from addestra import al_dispositivo, prepara_variante  # noqa: E402
from dati_esplorative import ATTRIBUTI  # noqa: E402
from embedding import CODIFICA, codifica, lotto, vettori  # noqa: E402

VARIANTI = ["bpe", "unigram", "bpe_morf", "fatt"]
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def carica_modello(variante, file, tab):
    m, _, _ = prepara_variante(variante)
    m.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    if variante == "fatt":
        m.ingresso.oov_ngrammi = torch.as_tensor(tab, dtype=torch.long)
    return m.to(DEV).eval()


def terzine(m, enc, variante):
    dati = [json.loads(r) for r in open(QUI.parent / "fase0" / "terzine_it_v1.jsonl", encoding="utf-8")]
    v = {}
    with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16):
        for c in ("ancora", "positivo", "negativo"):
            v[c] = vettori(m, al_dispositivo(lotto([enc[f"{d['id']}|{c}"] for d in dati], variante), DEV), variante)
    sp, sn = (v["ancora"] * v["positivo"]).sum(-1), (v["ancora"] * v["negativo"]).sum(-1)
    vinte = (sp > sn).cpu().numpy()
    sanita = float(((v["ancora"] @ v["positivo"].T).argmax(1).cpu().numpy() == np.arange(len(dati))).mean())
    out = {"sanita": sanita, "gruppo": defaultdict(list), "fenomeno": defaultdict(list)}
    for d, x in zip(dati, vinte):
        out["gruppo"][d["gruppo"]].append(bool(x)); out["fenomeno"][d["fenomeno"]].append(bool(x))
    return out


def strati(m, b, variante):
    if variante != "fatt":
        o = m.bert(input_ids=b["input_ids"], attention_mask=b["attention_mask"], output_hidden_states=True)
    else:
        x = m.ingresso(b["lemma"], b["oov"], b["upos"], b["tratti"], b["maiuscole"], b["mascherato"])
        o = m.bert(inputs_embeds=x, attention_mask=b["attenzione"], output_hidden_states=True)
    return torch.stack(o.hidden_states, 1).float()  # (B, 9, L, d)


def vettori_parole(m, enc, ids, etichette, variante):
    """For each labelled word: (9, d) and the labels."""
    X, Y = [], []
    with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16):
        for i in range(0, len(ids), CODIFICA):
            g = ids[i:i + CODIFICA]
            h = strati(m, al_dispositivo(lotto([enc[k] for k in g], variante), DEV), variante).cpu().numpy()
            for r, k in enumerate(g):
                par = enc[k]["parola"][:h.shape[2] - 2]
                for w, et in enumerate(etichette[k]):
                    pos = np.nonzero(par == w)[0] + 1  # +1: [CLS]
                    if et is None or len(pos) == 0:
                        continue
                    X.append(h[r][:, pos].mean(1)); Y.append(et)
    return np.stack(X), Y


def sonda(Xtr, ytr, Xte, yte):
    classi = sorted(set(ytr))
    idx = {c: i for i, c in enumerate(classi)}
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    xtr = torch.tensor((Xtr - mu) / sd, dtype=torch.float32); xte = torch.tensor((Xte - mu) / sd, dtype=torch.float32)
    t = torch.tensor([idx[c] for c in ytr])
    torch.manual_seed(0)
    lin = torch.nn.Linear(xtr.shape[1], len(classi))
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=1e-4)
    for _ in range(300):
        opt.zero_grad(); torch.nn.functional.cross_entropy(lin(xtr), t).backward(); opt.step()
    pred = lin(xte).argmax(1).numpy()
    return float(np.mean([classi[p] == y for p, y in zip(pred, yte)]))


def main():
    etichette = {json.loads(r)["id"]: json.loads(r)["etichette"] for r in open(P.DATI / "emb" / "etichette_ud.jsonl")}
    ids = {p: [k for k in etichette if k.startswith(p)] for p in ("dev", "test")}
    ris_t, ris_s = defaultdict(list), defaultdict(list)
    for v in VARIANTI:
        enc, tab = codifica(v, ["terzine", "ud"])
        for seme in range(3):
            d = QUI / "esecuzioni" / f"{v}-s{seme}-lr0.0006"
            m = carica_modello(v, d / "emb.pt", tab)
            ris_t[v].append(terzine(m, enc, v))
            m = carica_modello(v, d / "finale.pt", tab)
            Xd, Yd = vettori_parole(m, enc, ids["dev"], etichette, v)
            Xt, Yt = vettori_parole(m, enc, ids["test"], etichette, v)
            acc = {a: [sonda(Xd[:, s], [y[a] for y in Yd], Xt[:, s], [y[a] for y in Yt]) for s in range(Xd.shape[1])]
                   for a in ATTRIBUTI}
            ris_s[v].append(acc)
            print(f"{v} s{seme}: terzine e sonde fatte ({len(Yd)} parole dev, {len(Yt)} test)", file=sys.stderr, flush=True)
            if v == VARIANTI[0] and seme == 0:
                maggioritaria = {a: max(Counter(y[a] for y in Yt).values()) / len(Yt) for a in ATTRIBUTI}

    print("== Terzine v1 della fase 0 (modelli di embedding), % vinte, media dei 3 semi ==")
    print(f"{'variante':10} {'sanità':>7} {'morfologia':>11} {'controllo':>10}   semi morfologia / controllo")
    for v in VARIANTI:
        r = ris_t[v]
        mo = [100 * mean(x["gruppo"]["morfologia"]) for x in r]; co = [100 * mean(x["gruppo"]["controllo"]) for x in r]
        print(f"{v:10} {100 * mean(x['sanita'] for x in r):6.0f}% {mean(mo):10.1f}% {mean(co):9.1f}%   "
              f"{' '.join(f'{x:.0f}' for x in mo)} / {' '.join(f'{x:.0f}' for x in co)}")
    fen = list(ris_t[VARIANTI[0]][0]["fenomeno"])
    print("\nPer fenomeno (vinte su 30 = 10 terzine x 3 semi):")
    print(f"{'fenomeno':20}" + "".join(f"{v:>10}" for v in VARIANTI))
    for f in fen:
        print(f"{f:20}" + "".join(f"{sum(sum(x['fenomeno'][f]) for x in ris_t[v]):>10}" for v in VARIANTI))

    print("\n== Sonde UD ISDT (encoder congelati), accuratezza % su test, media dei 3 semi ==")
    print("Fattorizzata: falsata (UPOS e tratti nell'ingresso), si riporta ma non si confronta.")
    for nome, scegli in (("ultimo strato (8)", lambda xs: xs[-1]), ("strato migliore (scelto sul test: ottimistico)", max),
                         ("strato 0 (ingresso)", lambda xs: xs[0])):
        print(f"\n{nome}")
        print(f"{'attributo':10}{'maggiorit.':>11}" + "".join(f"{v:>10}" for v in VARIANTI))
        for a in ATTRIBUTI:
            print(f"{a:10}{100 * maggioritaria[a]:10.1f}" +
                  "".join(f"{100 * mean(scegli(x[a]) for x in ris_s[v]):10.1f}" for v in VARIANTI))
    (QUI / "risultati-esplorative.json").write_text(json.dumps(
        {"terzine": {v: [{"sanita": x["sanita"], "gruppo": x["gruppo"], "fenomeno": x["fenomeno"]} for x in ris_t[v]]
                     for v in VARIANTI}, "sonde": ris_s, "maggioritaria": maggioritaria}, indent=1))


if __name__ == "__main__":
    main()
