"""T3a: grammatical labels for the Unigram + heads variant (t3/protocollo.md).

For each Unigram token, the part of speech and features of the space-separated word it belongs to. For a
word with several Stanza words, take the first that is neither punctuation nor pronoun (so not a clitic); if
there is none, the first that is not punctuation; otherwise the first. Same feature and part-of-speech
vocabularies as the factorized variant. Writes t2/dati/enc/unigram_teste_{train,val}.npz (upos, tratti), aligned to unigram_{parte}.npz.
Usage, from research/: fase0/.venv/bin/python t3/prepara_teste.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "t2"))
import prepara as P  # noqa: E402


def scegli(ws):
    for esclusi in ({"PUNCT", "PRON"}, {"PUNCT"}, set()):
        for w in ws:
            if w[2] not in esclusi:
                return w
    return None


def etichette_parole(gruppo, token):
    """For each word of the group: (upos, tratti) of the chosen Stanza word, or None."""
    inizi = [w[0] for w in gruppo]
    per_parola = [[] for _ in gruppo]
    iw = 0
    for _, a0, _, ws in token:  # same token-to-word assignment as P.codifica_fatt
        while iw + 1 < len(inizi) and inizi[iw + 1] <= a0:
            iw += 1
        per_parola[iw].extend(ws)
    return [scegli(ws) for ws in per_parola]


def main():
    assert scegli([("dir", "dire", "VERB", ""), ("glie", "gli", "PRON", "")])[0] == "dir"
    assert scegli([("Gliel'", "gli", "PRON", ""), ("ho", "avere", "AUX", "")])[0] == "ho"
    assert scegli([("lui", "lui", "PRON", "")])[0] == "lui"
    voc = pickle.load(open(P.ENC / "fatt_vocabolario.pkl", "rb"))
    id_tratto = {f: i + 1 for i, f in enumerate(voc["tratti"])}
    id_upos = {u: i for i, u in enumerate(voc["upos"])}
    for parte in ("train", "val"):
        rif = np.load(P.ENC / f"unigram_{parte}.npz")
        offs, parola = rif["offs"], rif["parola"]
        upos = np.zeros(len(parola), np.uint8)
        tratti = np.zeros((len(parola), P.MAX_TRATTI), np.uint8)
        k = 0
        for testo, tok in P.leggi(parte):
            for gruppo, token in P.pezzi_di_articolo(testo, tok):
                u = np.zeros(len(gruppo), np.uint8); t = np.zeros((len(gruppo), P.MAX_TRATTI), np.uint8)
                for w, e in enumerate(etichette_parole(gruppo, token)):
                    if e:
                        u[w] = id_upos.get(e[2] or "_", 0)
                        fs = [id_tratto.get(f, 0) for f in (e[3].split("|") if e[3] else [])][:P.MAX_TRATTI]
                        t[w, :len(fs)] = fs
                a, b = offs[k], offs[k + 1]
                upos[a:b] = u[parola[a:b]]; tratti[a:b] = t[parola[a:b]]
                k += 1
        assert k == len(offs) - 1, (k, len(offs))
        np.savez(P.ENC / f"unigram_teste_{parte}.npz", upos=upos, tratti=tratti)
        print(f"{parte}: {k:,} esempi, {len(upos):,} token", flush=True)


if __name__ == "__main__":
    main()
