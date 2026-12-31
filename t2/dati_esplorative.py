"""T2, exploratory measures: texts of the phase 0 v1 triplets and UD sentences for the probes.

Triplets: 100 triplets from fase0/terzine_it_v1.jsonl (anchor, positive, negative).
UD: ISDT dev (probe training) and test (evaluation); train is not used because Stanza is trained on it
and the factored variant's input would be almost perfect. Each sentence's text is rebuilt from the tokens (SpaceAfter),
so whitespace-separated words match the UD tokens exactly.
Labels: only whitespace-separated words made of a single UD token that is a single syntactic word
(no articulated prepositions or attached punctuation).
Usage, from research/: python3 t2/dati_esplorative.py, then bash t2/lancia_analisi.sh 1 3 terzine and ... 3 3 ud
"""
import json
from pathlib import Path

QUI = Path(__file__).parent
R = QUI.parent
ATTRIBUTI = ["UPOS", "Number", "Gender", "Person", "Tense", "Mood", "VerbForm"]


def frasi_ud(percorso):
    frase = []
    for r in open(percorso, encoding="utf-8"):
        r = r.rstrip("\n")
        if not r:
            if frase:
                yield frase
            frase = []
        elif not r.startswith("#"):
            frase.append(r.split("\t"))


def parole_ud(frase):
    """Whitespace-separated words: (text, labels or None)."""
    unita, i = [], 0
    while i < len(frase):
        c = frase[i]
        if "." in c[0]:
            i += 1; continue
        if "-" in c[0]:  # multiword token: surface form, syntactic words to be skipped
            a, b = map(int, c[0].split("-"))
            unita.append((c[1], None, "SpaceAfter=No" in c[9]))
            i += 1
            while i < len(frase) and ("." in frase[i][0] or ("-" not in frase[i][0] and int(frase[i][0]) <= b)):
                i += 1
            continue
        tratti = dict(x.split("=", 1) for x in c[5].split("|")) if c[5] != "_" else {}
        et = {"UPOS": c[3], **{k: tratti.get(k, "_") for k in ATTRIBUTI[1:]}}
        unita.append((c[1], et, "SpaceAfter=No" in c[9]))
        i += 1
    parole, cur, ets = [], "", []
    for forma, et, attaccato in unita:
        cur += forma; ets.append(et)
        if not attaccato:
            parole.append((cur, ets[0] if len(ets) == 1 else None)); cur, ets = "", []
    if cur:
        parole.append((cur, ets[0] if len(ets) == 1 else None))
    return parole


def main():
    with open(QUI / "dati" / "corpus_terzine.jsonl", "w", encoding="utf-8") as f:
        for r in open(R / "fase0" / "terzine_it_v1.jsonl", encoding="utf-8"):
            d = json.loads(r)
            for c in ("ancora", "positivo", "negativo"):
                f.write(json.dumps({"id": f"{d['id']}|{c}", "text": d[c]}, ensure_ascii=False) + "\n")
    n_et = 0
    with open(QUI / "dati" / "corpus_ud.jsonl", "w", encoding="utf-8") as f, \
            open(QUI / "dati" / "emb" / "etichette_ud.jsonl", "w") as g:
        for parte in ("dev", "test"):
            for i, fr in enumerate(frasi_ud(R / "t1" / "dati" / f"it_isdt-ud-{parte}.conllu")):
                pw = parole_ud(fr)
                testo = " ".join(p for p, _ in pw)
                assert len(testo.split()) == len(pw), testo
                f.write(json.dumps({"id": f"{parte}{i}", "text": testo}, ensure_ascii=False) + "\n")
                g.write(json.dumps({"id": f"{parte}{i}", "etichette": [e for _, e in pw]}) + "\n")
                n_et += sum(e is not None for _, e in pw)
    print(f"terzine e UD scritti; parole UD con etichetta: {n_et:,}")


if __name__ == "__main__":
    assert [p for p, _ in parole_ud([["1-2", "della", *"_" * 7, "_"], ["1", "di", "di", "ADP", *"_" * 6],
                                     ["2", "la", "il", "DET", *"_" * 6],
                                     ["3", "casa", "casa", "NOUN", "_", "Gender=Fem|Number=Sing", "_", "_", "_",
                                      "SpaceAfter=No"], ["4", ".", ".", "PUNCT", *"_" * 6]])] == ["della", "casa."]
    main()
