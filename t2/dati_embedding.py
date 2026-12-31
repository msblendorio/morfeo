"""T2: data for the conversion to an embedding model (protocollo.md, "Da encoder a modello di embedding").

- Italian mMARCO (Google translation): 200,000 query-positive passage pairs, distinct queries sampled at random
  with seed 0 from the training triples (triples.train.ids.small).
- Italian STS-B (stsb_multi_mt): dev and test.
Each text is truncated to its first 96 whitespace-separated words (like the pre-training examples), identical for
all variants. Writes t2/dati/corpus_{mmarco,stsb}.jsonl (to be analysed with analizza_corpus.py) and the pairs.
Usage, from research/: fase0/.venv/bin/python t2/dati_embedding.py
"""
import json
import random
from pathlib import Path

import pyarrow.parquet as pq

QUI = Path(__file__).parent
EMB = QUI / "dati" / "emb"
N_COPPIE, PAROLE = 200_000, 96


def tronca(s):
    return " ".join(s.split()[:PAROLE])


def main():
    m = EMB / "mmarco" / "data"
    positivo = {}
    for r in open(m / "triples.train.ids.small.tsv"):
        q, p, _ = r.split("\t")
        positivo.setdefault(q, p)  # first positive of the query
    domande = sorted(positivo, key=int)
    random.Random(0).shuffle(domande)
    scelte = sorted(domande[:N_COPPIE], key=int)
    serve = {positivo[q] for q in scelte}
    testo_q = {}
    for r in open(m / "google/queries/train/italian_queries.train.tsv", encoding="utf-8"):
        q, t = r.rstrip("\n").split("\t", 1)
        testo_q[q] = t
    testo_p = {}
    for r in open(m / "google/collections/italian_collection.tsv", encoding="utf-8"):
        p, t = r.rstrip("\n").split("\t", 1)
        if p in serve:
            testo_p[p] = t
    with open(QUI / "dati" / "corpus_mmarco.jsonl", "w", encoding="utf-8") as f:
        for q in scelte:
            f.write(json.dumps({"id": f"q{q}", "text": tronca(testo_q[q])}, ensure_ascii=False) + "\n")
        for p in sorted(serve, key=int):
            f.write(json.dumps({"id": f"p{p}", "text": tronca(testo_p[p])}, ensure_ascii=False) + "\n")
    with open(EMB / "coppie_mmarco.jsonl", "w") as f:
        for q in scelte:
            f.write(json.dumps({"a": f"q{q}", "b": f"p{positivo[q]}"}) + "\n")
    print(f"mMARCO: {len(scelte):,} coppie, {len(serve):,} passaggi distinti")

    with open(QUI / "dati" / "corpus_stsb.jsonl", "w", encoding="utf-8") as f, \
            open(EMB / "coppie_stsb.jsonl", "w") as g:
        for parte in ("dev", "test"):
            righe = pq.read_table(EMB / "stsb" / "it" / f"{parte}-00000-of-00001.parquet").to_pylist()
            for i, r in enumerate(righe):
                a, b = f"s{parte}{i}a", f"s{parte}{i}b"
                f.write(json.dumps({"id": a, "text": tronca(r["sentence1"])}, ensure_ascii=False) + "\n")
                f.write(json.dumps({"id": b, "text": tronca(r["sentence2"])}, ensure_ascii=False) + "\n")
                g.write(json.dumps({"parte": parte, "a": a, "b": b, "punteggio": float(r["similarity_score"])}) + "\n")
            print(f"STS-B {parte}: {len(righe):,} coppie")


if __name__ == "__main__":
    main()
