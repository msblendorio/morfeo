"""The analyzer chosen in T1: Stanza + clitic splitter (clitici.py). Used by T1 and T2."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from clitici import dividi, solo_senza_clitici  # noqa: E402

# Stanza's Italian models use PyTorch's old pickle format, which torch rejects with weights_only=True.
# They come from huggingface.co/stanfordnlp with a verified md5: same trust as the stanza package.
# ponytail: exception only for files in Stanza's cache, only in this process.
_carica = torch.load


def _carica_stanza(f, *a, **k):
    if "stanza" in str(f):
        k["weights_only"] = False
    return _carica(f, *a, **k)


torch.load = _carica_stanza


def crea(clitici=True, dividi_frasi=False, device=None, correzioni=False):
    """Returns analizza(texts) -> per text, a list of sentences; sentence = list of tokens
    (text, start, end, [(form, lemma, upos, features)]). With dividi_frasi=False each text is one sentence.
    correzioni=True (T1c, deviation of 26 Dec 2026): rejoins Stanza's verb+clitic splits on forms that
    Morph-it knows only without clitics ('diversi', 'parla'), and does not split capitalized words mid-sentence."""
    import stanza
    opz = {"verbose": False, **({"device": device} if device else {})}
    nlp = stanza.Pipeline("it", processors="tokenize,mwt,pos,lemma", tokenize_no_ssplit=not dividi_frasi, **opz)
    pre = stanza.Pipeline("it", processors="tokenize,pos,lemma", tokenize_pretokenized=True, **opz) if clitici else None

    def decidi(tok, j):
        """The parts to split the token into, or None to leave it as is."""
        testo, parole = tok[0], tok[3]
        if len(parole) == 1:
            if correzioni and j > 0 and testo[:1].isupper():
                return None
            return dividi(testo)
        if correzioni and parole[-1][2] == "PRON" and parole[0][2] != "ADP" and solo_senza_clitici(testo):
            return [testo]  # rejoin
        return None

    def analizza(testi):
        docs = nlp([stanza.Document([], text=t) for t in testi])
        out = [[[(t.text, t.start_char, t.end_char, [(w.text, w.lemma, w.upos, w.feats) for w in t.words])
                 for t in s.tokens] for s in d.sentences] for d in docs]
        if not clitici:
            return out
        cambiate = []
        for i, frasi in enumerate(out):
            for k, toks in enumerate(frasi):
                nuove = [(tok, decidi(tok, j)) for j, tok in enumerate(toks)]
                if any(d for _, d in nuove):
                    cambiate.append((i, k, [(tok, d or [w[0] for w in tok[3]]) for tok, d in nuove]))
        if cambiate:
            doc = pre([[f for _, fs in toks for f in fs] for _, _, toks in cambiate])
            for (i, k, toks), s in zip(cambiate, doc.sentences):
                parole = iter((w.text, w.lemma, w.upos, w.feats) for w in s.words)
                out[i][k] = [(t, a, b, [next(parole) for _ in fs]) for (t, a, b, _), fs in toks]
        return out
    return analizza
