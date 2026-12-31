"""T2: randomly samples, with a fixed seed, the Italian Wikipedia articles (dump 20231101) for the corpus.

50M training words and 0.5M validation words, whole articles (protocollo.md, section Dati).
Usage, from research/:  fase0/.venv/bin/python t2/corpus.py
"""
import json
import random
from pathlib import Path

import pyarrow.parquet as pq

QUI = Path(__file__).parent
WIKI = sorted((QUI.parent / "t0" / "dati").glob("wiki_it_0*.parquet"))
OBIETTIVI = [("train", 50_000_000), ("val", 500_000)]


def main():
    assert len(WIKI) == 10, f"servono i 10 file del dump, trovati {len(WIKI)}"
    articoli = []
    for f in WIKI:
        t = pq.read_table(f, columns=["id", "title", "text"])
        articoli += zip(t.column("id").to_pylist(), t.column("title").to_pylist(), t.column("text").to_pylist())
    print(f"articoli nel dump: {len(articoli):,}")
    random.Random(0).shuffle(articoli)
    (QUI / "dati").mkdir(exist_ok=True)
    i = 0
    for parte, obiettivo in OBIETTIVI:
        parole = n = 0
        with open(QUI / "dati" / f"corpus_{parte}.jsonl", "w", encoding="utf-8") as out:
            while parole < obiettivo:
                id_, titolo, testo = articoli[i]; i += 1
                out.write(json.dumps({"id": id_, "title": titolo, "text": testo}, ensure_ascii=False) + "\n")
                parole += len(testo.split()); n += 1
        print(f"{parte}: {n:,} articoli, {parole:,} parole")


if __name__ == "__main__":
    main()
