"""Phase 0: how well do embedding models tell apart near-identical Italian forms?

Each triplet has an anchor, a positive (same meaning, different words) and a
negative (nearly the same words, different meaning). The model wins if
cos(anchor, positive) > cos(anchor, negative).

Usage:
  pip install sentence-transformers scikit-learn
  python valuta.py                          # lexical baseline only
  python valuta.py --modelli BAAI/bge-m3 intfloat/multilingual-e5-base
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

QUI = Path(__file__).resolve().parent


def carica(percorso):
    with open(percorso, encoding="utf-8") as f:
        return [json.loads(r) for r in f if r.strip()]


def normalizza(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def baseline_caratteri(testi):
    """TF-IDF on character n-grams: measures surface similarity only."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
    return v.fit_transform(testi).toarray(), None


def modello_st(nome, testi):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(nome)
    # E5 models require a prefix; for symmetric texts it is "query: ".
    prefisso = "query: " if "e5" in nome.lower().split("/")[-1].split("-") else ""
    emb = m.encode([prefisso + t for t in testi], batch_size=32, show_progress_bar=False)
    parole = sum(len(t.split()) for t in testi)
    token = sum(len(m.tokenizer.tokenize(t)) for t in testi)
    return emb, token / parole


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - r), min(1.0, c + r)


def permutazione(a, b, giri=10000, seme=0):
    """Two-sided p-value for the difference in accuracy between two groups."""
    rng = np.random.default_rng(seme)
    tutti = np.concatenate([a, b]).astype(float)
    oss = abs(np.mean(a) - np.mean(b))
    conta = 0
    for _ in range(giri):
        rng.shuffle(tutti)
        conta += abs(tutti[:len(a)].mean() - tutti[len(a):].mean()) >= oss - 1e-12
    return (conta + 1) / (giri + 1)


def valuta(nome, dati, codifica):
    n = len(dati)
    testi = [d[c] for c in ("ancora", "positivo", "negativo") for d in dati]
    emb, fertilita = codifica(testi)
    emb = normalizza(emb)
    a, p, q = emb[:n], emb[n:2 * n], emb[2 * n:]
    sp, sn = (a * p).sum(1), (a * q).sum(1)
    vinte = sp > sn
    # Sanity check: is the correct positive the closest among all positives?
    sanita = float(np.mean((a @ p.T).argmax(1) == np.arange(n)))

    print(f"\n=== {nome} ===")
    if fertilita:
        print(f"token per parola: {fertilita:.2f}")
    print(f"sanità (positivo giusto tra {n}): {sanita:.0%}")
    gruppi, fenomeni = defaultdict(list), defaultdict(list)
    for d, v in zip(dati, vinte):
        gruppi[d["gruppo"]].append(v)
        fenomeni[d["fenomeno"]].append(v)
    for g, v in gruppi.items():
        lo, hi = wilson(sum(v), len(v))
        print(f"{g:<20} {np.mean(v):>5.0%}  (IC 95%: {lo:.0%}-{hi:.0%}, n={len(v)})")
    print("p morfologia vs controllo:",
          f"{permutazione(np.array(gruppi['morfologia']), np.array(gruppi['controllo'])):.3f}")
    for f, v in fenomeni.items():
        print(f"  {f:<18} {sum(v):>2}/{len(v)}")
    return [dict(modello=nome, id=d["id"], fenomeno=d["fenomeno"], gruppo=d["gruppo"],
                 sim_positivo=round(float(x), 4), sim_negativo=round(float(y), 4),
                 margine=round(float(x - y), 4), corretto=int(v))
            for d, x, y, v in zip(dati, sp, sn, vinte)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dati", default=QUI / "terzine_it_v0.jsonl")
    ap.add_argument("--modelli", nargs="*", default=[])
    ap.add_argument("--uscita", default="risultati.csv")
    arg = ap.parse_args()
    dati = carica(arg.dati)
    righe = valuta("baseline-caratteri", dati, baseline_caratteri)
    for nome in arg.modelli:
        try:
            righe += valuta(nome, dati, lambda t, nome=nome: modello_st(nome, t))
        except Exception as e:  # a failing model must not stop the others
            print(f"\n!!! {nome} non valutato: {type(e).__name__}: {e}")
    with open(arg.uscita, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=righe[0].keys())
        w.writeheader()
        w.writerows(righe)
    print(f"\nDettaglio per terzina in {arg.uscita}")


if __name__ == "__main__":
    main()
