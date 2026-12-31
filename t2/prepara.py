"""T2: tokenizers, factored vocabulary and encoded examples for the four variants (protocollo.md).

Examples: chunks of 96 consecutive (whitespace-separated) words within an article; the last chunk of an article
is kept if it has at least 24 words (implementation choice, identical for all variants).
Masking unit: the whitespace-separated word, in all variants.

Usage, from research/, once the analysis is finished:  fase0/.venv/bin/python t2/prepara.py [--massimo_blocchi N]
"""
import argparse
import gzip
import os
import json
import pickle
import re
import unicodedata
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

QUI = Path(__file__).parent
DATI = QUI / "dati"
ENC = Path(os.environ.get("T2_ENC", DATI / "enc"))  # T2_ENC: a different folder for tests
PAROLE_PER_ESEMPIO, MINIMO_ULTIMO = 96, 24
VOCE = 32_000
SPECIALI = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
N_LEMMI, N_HASH, MAX_NGRAMMI, MAX_TRATTI = 24_000, 8_000, 24, 10
SEP = "\x1f"  # separates the pre-tokenized pieces
PAROLA = re.compile(r"\S+")


def nfc(s):
    return unicodedata.normalize("NFC", s)


def leggi(parte, massimo_blocchi=None):
    """Per article: text and Stanza tokens (text, start, end, words), in corpus order."""
    testi = {}
    for r in open(DATI / f"corpus_{parte}.jsonl", encoding="utf-8"):
        x = json.loads(r)
        testi[x["id"]] = x["text"]
    blocchi = sorted((DATI / "analisi").glob(f"{parte}-*.jsonl.gz"))[:massimo_blocchi]
    for f in blocchi:
        for r in gzip.open(f, "rt", encoding="utf-8"):
            x = json.loads(r)
            yield testi[x["id"]], [tok for fr in x["frasi"] for tok in fr]


def pezzi_di_articolo(testo, token):
    """The article's examples: for each, the words (start, end, text) and the Stanza tokens it contains."""
    parole = [(m.start(), m.end(), m.group()) for m in PAROLA.finditer(testo)]
    j = 0
    for k in range(0, len(parole), PAROLE_PER_ESEMPIO):
        gruppo = parole[k:k + PAROLE_PER_ESEMPIO]
        if len(gruppo) < MINIMO_ULTIMO:
            break
        inizio, fine = gruppo[0][0], gruppo[-1][1]
        while j < len(token) and token[j][1] < inizio:
            j += 1
        dentro = []
        while j < len(token) and token[j][1] < fine:
            dentro.append(token[j]); j += 1
        yield gruppo, dentro


def confini_morfologici(parola, inizio, token):
    """Positions, inside the word, of clitic and stem|ending boundaries (not those between tokens, e.g. punctuation)."""
    tagli = set()
    for testo, a, b, ws in token:
        if not (inizio <= a and b <= inizio + len(parola)):
            continue
        base = a - inizio
        if len(ws) > 1 and "".join(w[0] for w in ws).lower() == testo.lower():
            pos = base
            for w in ws[:-1]:
                pos += len(w[0]); tagli.add(pos)
        elif len(ws) == 1 and ws[0][2] in ("VERB", "NOUN", "ADJ") and ws[0][1]:
            forma, lemma = testo.lower(), ws[0][1].lower()
            p = next((i for i, (x, y) in enumerate(zip(forma, lemma)) if x != y), min(len(forma), len(lemma)))
            if 2 <= p < len(forma):
                tagli.add(base + p)
    return tagli


def pezzi(gruppo, token, morfologico):
    """Pre-tokenized pieces ('▁' at word start) and, for each, the word index."""
    out, idx = [], []
    for i, (a, _, parola) in enumerate(gruppo):
        # Only morphological boundaries are split: punctuation stays attached as in the BPE/Unigram variants.
        tagli = sorted(t for t in confini_morfologici(parola, a, token) if 0 < t < len(parola)) if morfologico else []
        prec = 0
        for t in tagli + [len(parola)]:
            out.append(("▁" if prec == 0 else "") + nfc(parola[prec:t])); idx.append(i); prec = t
    return out, idx


def maiuscole(s):
    lettere = [c for c in s if c.isalpha()]
    if not lettere or s.islower():
        return 0
    if len(lettere) > 1 and s.isupper():
        return 2
    if lettere[0].isupper() and (len(lettere) == 1 or "".join(lettere[1:]).islower()):
        return 1
    return 3


def ngrammi(lemma):
    s = f"<{lemma}>"
    g = [s[i:i + n] for n in (3, 4, 5) for i in range(len(s) - n + 1)][:MAX_NGRAMMI]
    return [zlib.crc32(x.encode()) % N_HASH for x in g]


def addestra_tokenizzatore(tipo, iteratore):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    if tipo == "unigram":
        tok = Tokenizer(models.Unigram())
        tr = trainers.UnigramTrainer(vocab_size=VOCE, special_tokens=SPECIALI, unk_token="[UNK]")
    else:
        tok = Tokenizer(models.BPE(unk_token="[UNK]"))
        tr = trainers.BpeTrainer(vocab_size=VOCE, special_tokens=SPECIALI)
    tok.pre_tokenizer = pre_tokenizers.Split(SEP, behavior="removed")
    tok.train_from_iterator(iteratore, tr)
    return tok


def codifica_subword(tok, esempi):
    """esempi: list of (pezzi, idx_parola). Returns flat arrays of ids and word indices, plus offsets."""
    enc = tok.encode_batch([SEP.join(p) for p, _ in esempi])
    ids, parole, offs = [], [], [0]
    for e, (_, idx) in zip(enc, esempi):
        ids.extend(e.ids); parole.extend(idx[w] for w in e.word_ids); offs.append(len(ids))
    return {"ids": np.array(ids, np.uint16), "parola": np.array(parole, np.uint8), "offs": np.array(offs, np.int64)}


def codifica_fatt(gruppo, token, id_lemma, id_tratto, id_upos, oov, id_oov, col):
    """Appends to col the positions (one per Stanza word) of an example; new out-of-vocabulary lemmas
    go into oov/id_oov with their n-grams."""
    inizi = [w[0] for w in gruppo]
    iw = 0
    for testo, a0, b0, ws in token:
        while iw + 1 < len(inizi) and inizi[iw + 1] <= a0:
            iw += 1
        for forma, lemma, up, ft in ws:
            l = (lemma or forma).lower()
            i = id_lemma.get(l, 1)
            o = -1
            if i == 1:
                if l not in id_oov:
                    id_oov[l] = len(oov); oov.append(ngrammi(l))
                o = id_oov[l]
            fs = [id_tratto.get(f, 0) for f in (ft.split("|") if ft else [])][:MAX_TRATTI]
            col["lemma"].append(i); col["oov"].append(o); col["upos"].append(id_upos.get(up or "_", 0))
            col["tratti"].append(fs + [0] * (MAX_TRATTI - len(fs)))
            col["maiuscole"].append(maiuscole(forma)); col["parola"].append(iw)


def tabella_oov(oov):
    tab = np.full((max(1, len(oov)), MAX_NGRAMMI), N_HASH, np.int16)  # N_HASH = empty row
    for i, g in enumerate(oov):
        tab[i, :len(g)] = g
    return tab


def controlli():
    tok = [("Voglio", 0, 6, [("Voglio", "volere", "VERB", "")]),
           ("dirglielo", 7, 16, [("dir", "dire", "VERB", ""), ("glie", "gli", "PRON", ""), ("lo", "lo", "PRON", "")]),
           ("subito", 17, 23, [("subito", "subito", "ADV", "")]), (",", 23, 24, [(",", ",", "PUNCT", "")]),
           ("mangiavo", 25, 33, [("mangiavo", "mangiare", "VERB", "")])]
    gruppo = [(0, 6, "Voglio"), (7, 16, "dirglielo"), (17, 24, "subito,"), (25, 33, "mangiavo")]
    assert pezzi(gruppo, tok, False) == (["▁Voglio", "▁dirglielo", "▁subito,", "▁mangiavo"], [0, 1, 2, 3])
    assert pezzi(gruppo, tok, True) == (["▁Vo", "glio", "▁dir", "glie", "lo", "▁subito,", "▁mangia", "vo"],
                                        [0, 0, 1, 1, 1, 2, 3, 3])
    assert maiuscole("casa") == 0 and maiuscole("Roma") == 1 and maiuscole("ONU") == 2 and maiuscole("iPhone") == 3
    testo = " ".join(f"p{i}" for i in range(100))
    assert [len(g) for g, _ in pezzi_di_articolo(testo, [])] == [96]  # the last 4-word chunk is dropped


def main():
    controlli()
    ap = argparse.ArgumentParser()
    ap.add_argument("--massimo_blocchi", type=int, default=None, help="solo per le prove")
    a = ap.parse_args()
    ENC.mkdir(parents=True, exist_ok=True)
    grezzi = {}
    for parte in ("train", "val"):
        grezzi[parte] = [(g, t) for testo, tok in leggi(parte, a.massimo_blocchi)
                         for g, t in pezzi_di_articolo(testo, tok)]
        print(f"{parte}: {len(grezzi[parte]):,} esempi", flush=True)

    # Subword variants: BPE, Unigram, morphological BPE
    for nome, tipo, morf in [("bpe", "bpe", False), ("unigram", "unigram", False), ("bpe_morf", "bpe", True)]:
        es = {p: [pezzi(g, t, morf) for g, t in grezzi[p]] for p in grezzi}
        tok = addestra_tokenizzatore(tipo, (SEP.join(p) for p, _ in es["train"]))
        tok.save(str(ENC / f"{nome}.json"))
        for p in es:
            d = codifica_subword(tok, es[p])
            np.savez(ENC / f"{nome}_{p}.npz", **d)
            n = np.diff(d["offs"])
            print(f"{nome} {p}: {n.mean():.1f} token per esempio, {(n > 254).mean():.2%} oltre 254", flush=True)

    # Factored variant
    conta = Counter(w[1].lower() for g, t in grezzi["train"] for tok in t for w in tok[3] if w[1])
    lemmi = SPECIALI + [l for l, _ in conta.most_common(N_LEMMI)]
    id_lemma = {l: i for i, l in enumerate(lemmi)}
    tratti = sorted({f for g, t in grezzi["train"] for tok in t for w in tok[3] if w[3] for f in w[3].split("|")})
    id_tratto = {f: i + 1 for i, f in enumerate(tratti)}  # 0 = none
    upos = ["_"] + sorted({w[2] for g, t in grezzi["train"] for tok in t for w in tok[3] if w[2]})
    id_upos = {u: i for i, u in enumerate(upos)}
    oov, id_oov = [], {}
    for p in grezzi:
        col = {k: [] for k in ("lemma", "oov", "upos", "tratti", "maiuscole", "parola")}
        offs = [0]
        for gruppo, token in grezzi[p]:
            codifica_fatt(gruppo, token, id_lemma, id_tratto, id_upos, oov, id_oov, col)
            offs.append(len(col["lemma"]))
        np.savez(ENC / f"fatt_{p}.npz", lemma=np.array(col["lemma"], np.int32), oov=np.array(col["oov"], np.int32),
                 upos=np.array(col["upos"], np.uint8), tratti=np.array(col["tratti"], np.uint8),
                 maiuscole=np.array(col["maiuscole"], np.uint8), parola=np.array(col["parola"], np.uint8),
                 offs=np.array(offs, np.int64))
        n = np.diff(offs)
        print(f"fatt {p}: {n.mean():.1f} posizioni per esempio, {(n > 254).mean():.2%} oltre 254", flush=True)
    np.save(ENC / "fatt_oov_ngrammi.npy", tabella_oov(oov))
    with open(ENC / "fatt_vocabolario.pkl", "wb") as f:
        pickle.dump({"lemmi": lemmi, "tratti": tratti, "upos": upos}, f)
    coperti = sum(c for l, c in conta.items() if l in id_lemma) / sum(conta.values())
    print(f"fatt: {len(lemmi):,} lemmi (copertura {coperti:.1%}), {len(tratti)} tratti, {len(upos)} upos, "
          f"{len(oov):,} lemmi fuori vocabolario")


if __name__ == "__main__":
    main()
