"""Compiled MORFEO v2 (31 Dec 2026, decision for the model to be published; outside the protocols, the T3d
code stays unchanged). Three fixes to v1 (t3/tabella_stanza.py + t3/t3d.py), seen on mMARCO in T3d:
  1. text: repair of mis-encoded characters (UTF-8 read as cp1252/latin-1, e.g. "Ã¨" -> "è");
  2. pre-tokenizer: a run of identical symbols ("-----", "...") is a single unit, as in Stanza;
  3. homographs: for ambiguous forms, the most frequent analysis given the previous (or next) token, if seen
     often enough; otherwise the most frequent overall, as in v1.
The table is built like v1 on the T2 training analysis, plus the mMARCO training pairs (web text), except
the blocks held out for development. Tuning only on development data: T2 validation set (Wikipedia) and
held-out blocks of mMARCO training. mMARCO dev (test) is not used here.
Usage, from research/: nice fase0/.venv/bin/python t3/morfeo_v2.py costruisci   -> t2/dati/enc/tabella_morfeo_v2.pkl
                   fase0/.venv/bin/python t3/morfeo_v2.py valuta        -> t3/risultati-morfeo-v2.json
"""
import gzip
import json
import pickle
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

R = Path(__file__).resolve().parent.parent
A = R / "t2" / "dati" / "analisi"
TAB = R / "t2" / "dati" / "enc" / "tabella_morfeo_v2.pkl"
PRE1 = re.compile(r"\d+(?:[.,]\d+)*|\w+['’]|\w+(?:-\w+)*|[^\w\s]")
PRE2 = re.compile(r"\d+(?:[.,]\d+)*|\w+['’]|\w+(?:-\w+)*|([^\w\s])\1*")
SVILUPPO_WEB = 100  # first blocks of mMARCO training: development, kept out of the table
MIN_CONTESTO = 3
C1 = re.compile(r"[\x80-\x9f]")
MOJI = re.compile(r"[ÃÂâ][\x80-\xbf\u0152\u0153\u0160\u0161\u0178\u017d\u017e\u0192\u02c6\u02dc\u2013-\u203a\u20ac\u2122\u00a0-\u00ff]+")


def ripara(t):
    """UTF-8 read as cp1252 (even twice): re-encode as long as possible. The rest of the text is unchanged."""
    def uno(m):
        s = m.group()
        for _ in range(3):
            try:
                s2 = s.encode("cp1252").decode("utf-8")
            except (UnicodeEncodeError, UnicodeDecodeError):
                try:
                    s2 = s.encode("latin-1").decode("utf-8")
                except (UnicodeEncodeError, UnicodeDecodeError):
                    break
            if s2 == s:
                break
            s = s2
        return s
    return unicodedata.normalize("NFC", C1.sub("", MOJI.sub(uno, t)))  # C1: leftovers of partial repairs


def analisi(ws):
    return tuple(((l or f).lower(), u or "_", t or "") for f, l, u, t in ws)


def voce(ws):
    return (tuple(w[0] for w in ws), analisi(ws))


def file_tabella():
    mm = sorted(A.glob("mmarco-*.jsonl.gz"))
    return sorted(A.glob("train-*.jsonl.gz")) + mm[SVILUPPO_WEB:]


def frasi(f):
    for r in gzip.open(f, "rt", encoding="utf-8"):
        x = json.loads(r)
        for fr in x["frasi"]:
            yield x["id"], fr


def conta(f):
    c = defaultdict(Counter)
    for _, fr in frasi(f):
        for testo, _, _, ws in fr:
            c[testo][voce(ws)] += 1
    return c


def conta_contesti(args):
    f, ambigue = args
    prima, dopo = defaultdict(Counter), defaultdict(Counter)
    for _, fr in frasi(f):
        for i, (testo, _, _, ws) in enumerate(fr):
            if testo in ambigue:
                v = voce(ws)
                prima[(fr[i - 1][0].lower() if i else "<s>", testo)][v] += 1
                dopo[(testo, fr[i + 1][0].lower() if i + 1 < len(fr) else "</s>")][v] += 1
    return prima, dopo


def costruisci():
    tot = defaultdict(Counter)
    with Pool(4) as p:
        for c in p.imap_unordered(conta, file_tabella(), chunksize=8):
            for k, v in c.items():
                tot[k].update(v)
    print(f"forme: {len(tot):,}", flush=True)
    tabella, ambigue = {}, set()
    for k, v in tot.items():
        (top, n), = v.most_common(1)
        tabella[k] = top
        if n < 0.9 * sum(v.values()):
            ambigue.add(k)
    minuscole = defaultdict(Counter)
    for k, v in tot.items():
        minuscole[k.lower()].update(v)
    minuscole = {k: v.most_common(1)[0][0] for k, v in minuscole.items()}
    del tot
    print(f"ambigue: {len(ambigue):,}", flush=True)
    prima, dopo = defaultdict(Counter), defaultdict(Counter)
    with Pool(4) as p:
        for a, b in p.imap_unordered(conta_contesti, [(f, ambigue) for f in file_tabella()], chunksize=8):
            for k, v in a.items():
                prima[k].update(v)
            for k, v in b.items():
                dopo[k].update(v)
    # a context is kept only if seen often enough and it changes the choice compared to the table
    prima_s = {k: v.most_common(1)[0][0] for k, v in prima.items() if sum(v.values()) >= MIN_CONTESTO and v.most_common(1)[0][0] != tabella[k[1]]}
    dopo_s = {k: v.most_common(1)[0][0] for k, v in dopo.items() if sum(v.values()) >= MIN_CONTESTO and v.most_common(1)[0][0] != tabella[k[0]]}
    print(f"contesti utili: prima {len(prima_s):,}, dopo {len(dopo_s):,}", flush=True)
    with open(TAB, "wb") as f:
        pickle.dump({"tabella": tabella, "minuscole": minuscole, "ambigue": ambigue, "prima": prima_s, "dopo": dopo_s}, f)


# ---------------------------------------------------------------- usage

class Compilatore:
    def __init__(self, versione=2):
        self.v = versione
        self.T = pickle.load(open(TAB if versione == 2 else R / "t2/dati/enc/tabella_morfeo.pkl", "rb"))

    def cerca(self, s):
        T = self.T
        v = T["tabella"].get(s) or T["minuscole"].get(s.lower())
        if v is None and self.v == 2 and len(s) > 1 and len(set(s)) == 1:  # run of identical symbols
            v = T["tabella"].get(s[0])
        return v

    def token(self, testo, contesto=True):
        """Tokens in the Stanza format (text, start, end, words), words from the table."""
        if self.v == 2:
            testo = ripara(testo)
        pre = PRE2 if self.v == 2 else PRE1
        ss = [(m.group(), m.start(), m.end()) for m in pre.finditer(testo)]
        out = []
        for i, (s, a, b) in enumerate(ss):
            v = None
            if self.v == 2 and contesto and s in self.T["ambigue"]:
                v = self.T["prima"].get((ss[i - 1][0].lower() if i else "<s>", s))
                if v is None:
                    v = self.T["dopo"].get((s, ss[i + 1][0].lower() if i + 1 < len(ss) else "</s>"))
            v = v or self.cerca(s)
            ws = [(s, s.lower(), "_", "")] if v is None else [(f, l, u, t) for f, (l, u, t) in zip(*v)]
            out.append((s, a, b, ws))
        return out


def codifica(variante, parti, c=None):
    """Same interface as t2/embedding.codifica and t3/t3d.codifica: text id -> array, n-gram table."""
    sys.path.insert(0, str(R / "t2"))
    import numpy as np
    import prepara as P
    voc = pickle.load(open(P.ENC / "fatt_vocabolario.pkl", "rb"))
    idl = {l: i for i, l in enumerate(voc["lemmi"])}; idt = {f: i + 1 for i, f in enumerate(voc["tratti"])}
    idu = {u: i for i, u in enumerate(voc["upos"])}
    c = c or Compilatore(2)
    oov, ido, out = [], {}, {}
    for p in parti:
        for r in open(P.DATI / f"corpus_{p}.jsonl", encoding="utf-8"):
            x = json.loads(r)
            t = ripara(x["text"])
            col = {k: [] for k in ("lemma", "oov", "upos", "tratti", "maiuscole", "parola")}
            P.codifica_fatt([(m.start(), m.end(), m.group()) for m in P.PAROLA.finditer(t)], c.token(t), idl, idt, idu, oov, ido, col)
            out[x["id"]] = {k: np.array(v) for k, v in col.items()}
            out[x["id"]]["tratti"] = out[x["id"]]["tratti"].reshape(-1, P.MAX_TRATTI)
    return out, P.tabella_oov(oov)


def valuta():
    """Agreement with Stanza on development data, for v1 and v2 (with and without context)."""
    import difflib
    testi = {}
    for p in ("val", "mmarco"):
        for r in open(R / "t2" / "dati" / f"corpus_{p}.jsonl", encoding="utf-8"):
            x = json.loads(r); testi[x["id"]] = x["text"]
    gruppi = {"wikipedia_val": sorted(A.glob("val-*.jsonl.gz")), "web_mmarco_sviluppo": sorted(A.glob("mmarco-*.jsonl.gz"))[:SVILUPPO_WEB]}
    sistemi = {"v1": (Compilatore(1), True), "v2_senza_contesto": (Compilatore(2), False), "v2": (Compilatore(2), True)}
    out = {}
    for g, fs in gruppi.items():
        n = Counter()
        for f in fs:
            for r in gzip.open(f, "rt", encoding="utf-8"):
                x = json.loads(r)
                lem_s = [a[0] for fr in x["frasi"] for _, _, _, ws in fr for a in analisi(ws)]
                an_s = [a for fr in x["frasi"] for _, _, _, ws in fr for a in analisi(ws)]
                n["unita_stanza"] += len(lem_s)
                for nome, (c, ctx) in sistemi.items():
                    toks = c.token(testi[x["id"]], ctx)
                    an_c = [a for _, _, _, ws in toks for a in analisi(ws)]
                    lem_c = [a[0] for a in an_c]
                    sm = difflib.SequenceMatcher(None, lem_s, lem_c, autojunk=False)
                    n[nome + "_lemmi"] += sum(b.size for b in sm.get_matching_blocks())
                    sm = difflib.SequenceMatcher(None, an_s, an_c, autojunk=False)
                    n[nome + "_completo"] += sum(b.size for b in sm.get_matching_blocks())
                    n[nome + "_unita"] += len(lem_c)
        tot = n["unita_stanza"]
        out[g] = {"unita_stanza": tot, **{nome: {"lemmi_ritrovati": round(100 * n[nome + "_lemmi"] / tot, 2),
                                                 "analisi_complete_ritrovate": round(100 * n[nome + "_completo"] / tot, 2),
                                                 "unita_su_stanza": round(n[nome + "_unita"] / tot, 3)} for nome in sistemi}}
        print(g, json.dumps(out[g], indent=1), flush=True)
    (R / "t3" / "risultati-morfeo-v2.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    {"costruisci": costruisci, "valuta": valuta}[sys.argv[1]]()
