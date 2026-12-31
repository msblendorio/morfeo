"""How much of the Wikipedia text Morph-it! covers, and how many lemmas are needed to cover it.

Descriptive analysis, no thresholds. Usage, from research/:  fase0/.venv/bin/python lessico/copertura.py
"""
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

QUI = Path(__file__).parent
WIKI = QUI.parent / "t0" / "dati" / "wiki_it_08.parquet"
N_PAROLE = 10_000_000
PAROLA = re.compile(r"[^\W\d_]+'?")
TAGLI = [5_000, 10_000, 20_000, 32_000, 50_000, 100_000]


def lessico():
    lemmi = {}
    for riga in open(QUI / "morphit.tsv", encoding="utf-8"):
        c = riga.rstrip("\n").split("\t")
        if len(c) == 3:
            lemmi.setdefault(c[0], c[1])  # ponytail: ambiguous form -> first lemma; good enough for an estimate
    return lemmi


def cerca(forma, lemmi):
    for f in (forma, forma.lower()):
        if f in lemmi:
            return lemmi[f]
    return None


def copertura(conteggi, k):
    tot = sum(conteggi.values())
    return sum(n for _, n in conteggi.most_common(k)) / tot


def main():
    lemmi = lessico()
    forme, lem, mancanti, mancanti_minuscole = Counter(), Counter(), Counter(), Counter()
    n = coperte = maiuscole_mancanti = 0
    for testo in pq.read_table(WIKI, columns=["text"]).column("text").to_pylist():
        for p in PAROLA.findall(testo.replace("’", "'")):
            n += 1
            forme[p.lower()] += 1
            l = cerca(p, lemmi)
            if l is None:
                mancanti[p.lower()] += 1
                maiuscole_mancanti += p[0].isupper()
                if p.islower():
                    mancanti_minuscole[p] += 1
                lem[p.lower()] += 1  # ponytail: an unknown word counts as its own lemma
            else:
                coperte += 1
                lem[l] += 1
        if n >= N_PAROLE:
            break
    print(f"Parole nel campione: {n:,}  forme diverse: {len(forme):,}")
    print(f"Coperte da Morph-it!: {coperte / n:.1%} delle occorrenze, "
          f"{sum(f in lemmi for f in forme) / len(forme):.1%} delle forme diverse")
    print(f"Non coperte: {1 - coperte / n:.1%}, di cui con iniziale maiuscola (nomi propri, probabilmente): "
          f"{maiuscole_mancanti / n:.1%} del totale")
    print("\nVoci più frequenti necessarie per coprire il testo:")
    print(f"{'voci':>8} {'forme':>7} {'lemmi':>7}")
    for k in TAGLI:
        print(f"{k:8,} {copertura(forme, k):7.1%} {copertura(lem, k):7.1%}")
    print("\nNon coperte, le 40 più frequenti:")
    print(", ".join(f"{f} ({c:,})" for f, c in mancanti.most_common(40)))
    print("\nNon coperte e scritte in minuscolo nel testo (quindi non nomi propri), le 40 più frequenti:")
    print(", ".join(f"{f} ({c:,})" for f, c in mancanti_minuscole.most_common(40)))


if __name__ == "__main__":
    main()
