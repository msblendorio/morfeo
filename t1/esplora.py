"""T1, exploratory analysis (not part of the criterion): lemma and features on simple words only,
i.e. tokens that are a single word in the gold standard and that the system delimits the same way.
It separates lemma/feature errors from splitting errors (e.g. spaCy does not split 'della').

Usage, from research/, after valuta.py:  fase0/.venv/bin/python t1/esplora.py
"""
from pathlib import Path

QUI = Path(__file__).parent
TB = {"ISDT": "it_isdt-ud-test.conllu", "VIT": "it_vit-ud-test.conllu", "PoSTWITA": "it_postwita-ud-test.conllu"}


def token_semplici(path):
    """Per sentence: {character span without spaces: (lemma, features)} of single-word tokens."""
    frasi, cur, pos, fine_mwt = [], {}, 0, 0
    for r in open(path, encoding="utf-8"):
        r = r.rstrip("\n")
        if not r:
            frasi.append(cur); cur, pos, fine_mwt = {}, 0, 0
            continue
        if r.startswith("#"):
            continue
        c = r.split("\t")
        if "-" in c[0]:
            fine_mwt = int(c[0].split("-")[1])
            pos += len(c[1])
        elif "." not in c[0]:
            if int(c[0]) <= fine_mwt:
                continue
            tratti = "|".join(sorted(c[5].split("|"))) if c[5] != "_" else "_"
            cur[(pos, pos + len(c[1]))] = (c[2].lower(), tratti)
            pos += len(c[1])
    return frasi


def main():
    print(f"{'treebank':9} {'analizzatore':8} {'parole':>7} {'lemma':>7} {'tratti':>7}")
    for tb, f in TB.items():
        oro = token_semplici(QUI / "dati" / f)
        for nome in ["Stanza", "spaCy"]:
            sis = token_semplici(QUI / "risultati" / f"{tb}-{nome}.conllu")
            n = lem = tr = 0
            for fo, fs in zip(oro, sis):
                for span, (lo, to) in fo.items():
                    if span in fs:
                        n += 1; lem += fs[span][0] == lo; tr += fs[span][1] == to
            print(f"{tb:9} {nome:8} {n:7} {lem / n:7.1%} {tr / n:7.1%}")


if __name__ == "__main__":
    main()
