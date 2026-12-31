"""T3a, second measure: retrieval on Italian mMARCO, dev small queries, reranking of the BM25 top 100 (t3/protocollo.md).

Writes t2/dati/corpus_mmarcodev.jsonl (queries and passages, truncated to 96 words as for the embedding stage,
to be analyzed with analizza_corpus.py --parte mmarcodev) and t2/dati/emb/mmarcodev.json (candidates and relevant).
Usage, from research/: python3 t3/dati_mmarcodev.py
"""
import json
from collections import defaultdict
from pathlib import Path

R = Path(__file__).parent.parent
M = R / "t2" / "dati" / "emb" / "mmarco" / "data"
PRIMI, PAROLE = 100, 96


def tronca(s):
    return " ".join(s.split()[:PAROLE])


def main():
    domande = dict(r.rstrip("\n").split("\t", 1) for r in open(M / "google/queries/dev/italian_queries.dev.small.tsv", encoding="utf-8"))
    candidati = defaultdict(list)
    for r in open(M / "google/runs/run.bm25_italian-msmarco.txt"):
        q, p, k = r.split()
        if int(k) <= PRIMI:
            candidati[q].append((int(k), p))
    candidati = {q: [p for _, p in sorted(v)] for q, v in candidati.items()}
    rilevanti = defaultdict(list)
    for r in open(M / "qrels.dev.small.tsv"):
        q, _, p, _ = r.split()
        rilevanti[q].append(p)
    serve = {p for v in candidati.values() for p in v}
    testi = {}
    for r in open(M / "google/collections/italian_collection.tsv", encoding="utf-8"):
        p, t = r.rstrip("\n").split("\t", 1)
        if p in serve:
            testi[p] = t
    with open(R / "t2" / "dati" / "corpus_mmarcodev.jsonl", "w", encoding="utf-8") as f:
        for q in sorted(domande, key=int):
            f.write(json.dumps({"id": f"d{q}", "text": tronca(domande[q])}, ensure_ascii=False) + "\n")
        for p in sorted(serve, key=int):
            f.write(json.dumps({"id": f"p{p}", "text": tronca(testi[p])}, ensure_ascii=False) + "\n")
    (R / "t2" / "dati" / "emb" / "mmarcodev.json").write_text(json.dumps(
        {"candidati": {q: candidati.get(q, []) for q in domande}, "rilevanti": rilevanti}))
    trovati = sum(any(p in candidati.get(q, []) for p in rilevanti[q]) for q in domande)
    print(f"{len(domande):,} domande, {len(serve):,} passaggi; un rilevante tra i primi {PRIMI} di BM25 per {trovati:,} domande")


if __name__ == "__main__":
    main()
