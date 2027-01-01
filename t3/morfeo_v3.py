"""Compiled MORFEO v3 (1 Jan 2027, exploratory). Changes with respect to v2 (t3/morfeo_v2.py):
  1. homographs: three scores are summed, the frequency of each analysis of the form, the previous and the next token
     (v2 followed a single neighbour: "perché lo stato" -> pronoun, "richiesti." -> adjective);
  2. unseen verbs with clitics (inviarglieli): split if the first part is a known truncated infinitive or gerund and the
     second a known clitic group.
Scores are integers (hundredths of a logarithm): Python and Rust make the same choice. Same data as v2: tuning only on
development data. Usage, from research/: fase0/.venv/bin/python t3/morfeo_v3.py conta | taratura | costruisci"""
import gzip
import json
import math
import pickle
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import morfeo_v2 as V2
from morfeo_v2 import A, PRE2, R, SVILUPPO_WEB, conta, conta_contesti, file_tabella, ripara

CONTI = R / "t2/dati/enc/conti_v3.pkl"
TAB = R / "t2/dati/enc/tabella_morfeo_v3.pkl"
CANDIDATI, MIN_CODA = 5, 5


def conta_tutto():
    tot = defaultdict(Counter)
    with Pool(6) as p:
        for c in p.imap_unordered(conta, file_tabella(), chunksize=8):
            for k, v in c.items():
                tot[k].update(v)
    ambigue = {k for k, v in tot.items() if v.most_common(1)[0][1] < 0.95 * sum(v.values())}
    print(f"forme {len(tot):,}, ambigue {len(ambigue):,}", flush=True)
    prima, dopo = defaultdict(Counter), defaultdict(Counter)
    with Pool(6) as p:
        for a, b in p.imap_unordered(conta_contesti, [(f, ambigue) for f in file_tabella()], chunksize=8):
            for k, v in a.items():
                prima[k].update(v)
            for k, v in b.items():
                dopo[k].update(v)
    tieni = lambda d: {k: dict(v) for k, v in d.items() if sum(v.values()) >= 3}
    with open(CONTI, "wb") as f:
        pickle.dump({"tot": {k: dict(v) for k, v in tot.items()}, "prima": tieni(prima), "dopo": tieni(dopo)}, f)


def clitici(tot):
    """First parts (truncated infinitive, gerund) and clitic tails, from the splits seen in the corpus."""
    tronchi, code = defaultdict(Counter), defaultdict(Counter)
    for forma, vv in tot.items():
        for (fo, an), n in vv.items():
            l, u, t = an[0]
            if u not in ("VERB", "AUX") or not ("VerbForm=Inf" in t or "VerbForm=Ger" in t):
                continue
            f0 = fo[0].lower()
            if len(fo) > 1 and all(a[1] == "PRON" for a in an[1:]):
                tronchi[f0][an[0]] += n
                code["".join(fo[1:]).lower()][(tuple(x.lower() for x in fo[1:]), an[1:])] += n
            elif len(fo) == 1 and f0.endswith(("are", "ere", "ire")):
                tronchi[f0[:-1]][an[0]] += n
            elif len(fo) == 1 and f0.endswith("rre"):
                tronchi[f0[:-2]][an[0]] += n
            elif len(fo) == 1 and f0.endswith(("ando", "endo")):
                tronchi[f0][an[0]] += n
    t = {k: v.most_common(1)[0][0] for k, v in tronchi.items() if sum(v.values()) >= 3 and k.endswith(("ar", "er", "ir", "or", "ur", "ando", "endo"))}
    c = {k: v.most_common(1)[0][0] for k, v in code.items() if sum(v.values()) >= MIN_CODA and "".join(v.most_common(1)[0][0][0]) == k}
    return t, c


CHIUSE = {"AUX", "DET", "ADP", "PRON", "SCONJ", "CCONJ", "PUNCT"}


def classe(a):
    """Class of a neighbour: part of speech, plus the lemma for function words (after "avere" a participle is expected)."""
    return a[1] + ":" + a[0] if a[1] in CHIUSE else a[1]


def tipo(an):
    """Type of an analysis: part of speech and non-finite form of the first word."""
    return an[0][1] + next((":" + x[9:] for x in an[0][2].split("|") if x.startswith("VerbForm=") and x != "VerbForm=Fin"), "")


def tabella(conti, soglia=0.95, m=1.0, minimo=3, scarto=20, generici=True):
    """soglia: a form is ambiguous if its most frequent analysis is below it; m: smoothing towards the frequency of the form;
    minimo: occurrences of a context; scarto: a context that moves the scores by less (hundredths) is not stored."""
    tot = conti["tot"]; T = {"tabella": {}, "omografi": {}, "prima": {}, "dopo": {}}
    minus = defaultdict(Counter); pr = {}
    for k, v in tot.items():
        o = sorted(v.items(), key=lambda x: -x[1]); T["tabella"][k] = o[0][0]; minus[k.lower()].update(v)
        n = sum(v.values())
        if o[0][1] < soglia * n:
            o = o[:CANDIDATI]; pr[k] = [x[1] / n for x in o]
            T["omografi"][k] = ([x[0] for x in o], [round(100 * math.log(p)) for p in pr[k]])
    T["minuscole"] = {k: v.most_common(1)[0][0] for k, v in minus.items()}
    for lato, pos in (("prima", 1), ("dopo", 0)):
        for k, v in conti[lato].items():
            f = k[pos]
            if f not in pr or (n := sum(v.values())) < minimo:
                continue
            s = [round(100 * math.log((v.get(c, 0) + m * p) / (n + m) / p)) for c, p in zip(T["omografi"][f][0], pr[f])]
            if max(s) - min(s) >= scarto or n >= 20:  # a frequent, neutral context must not fall into the back-off
                T[lato][k] = s
    T["tronchi"], T["code"] = clitici(tot)
    # back-off for unseen pairs: observed / expected count of each type of analysis next to a class of words
    T["generici"] = {"prima": {}, "dopo": {}}
    for lato, pos in (("prima", 1), ("dopo", 0)) if generici else ():
        oss, att = defaultdict(Counter), defaultdict(Counter)
        for k, v in conti[lato].items():
            f, w = k[pos], k[1 - pos]
            vic = T["minuscole"].get(w)
            if f not in pr or not (vic or w in ("<s>", "</s>")):
                continue
            c = classe(vic[1][-1 if lato == "prima" else 0]) if vic else w; n = sum(v.values())
            for x, p in zip(T["omografi"][f][0], pr[f]):
                oss[c][tipo(x[1])] += v.get(x, 0); att[c][tipo(x[1])] += n * p
        for c in oss:
            g = {t: round(100 * math.log((oss[c][t] + 5) / (att[c][t] + 5))) for t in att[c]}
            if sum(att[c].values()) >= 50:
                T["generici"][lato][c] = g
    return T


class Compilatore:
    def __init__(self, T=None):
        self.T = T or pickle.load(open(TAB, "rb"))

    def dividi(self, s):
        b = s.lower()
        if len(b) != len(s):
            return None
        for i in range(len(b) - 2, 2, -1):  # longest possible first part
            t = self.T["tronchi"].get(b[:i]); c = self.T["code"].get(b[i:]) if t else None
            if c:
                forme, j = [s[:i]], i
                for f in c[0]:
                    forme.append(s[j:j + len(f)]); j += len(f)
                return tuple(forme), (t,) + tuple(c[1])
        return None

    def cerca(self, s):
        T = self.T
        v = T["tabella"].get(s) or T["minuscole"].get(s.lower())
        if v is None and len(s) > 1 and len(set(s)) == 1:  # run of identical symbols
            v = T["tabella"].get(s[0])
        return v or self.dividi(s)

    def token(self, testo, contesto=True):
        """Tokens in the Stanza format (text, start, end, words), words from the table."""
        ss = [(m.group(), m.start(), m.end()) for m in PRE2.finditer(ripara(testo))]
        out = []
        for i, (s, a, b) in enumerate(ss):
            om = self.T["omografi"].get(s) if contesto else None
            if om:
                p = list(om[1])
                w1 = ss[i - 1][0].lower() if i else "<s>"; w2 = ss[i + 1][0].lower() if i + 1 < len(ss) else "</s>"
                for lato, k, w in (("prima", (w1, s), w1), ("dopo", (s, w2), w2)):
                    x = self.T[lato].get(k)
                    if x is None and self.T["generici"][lato]:
                        vic = self.T["minuscole"].get(w)
                        g = self.T["generici"][lato].get(classe(vic[1][-1 if lato == "prima" else 0]) if vic else w, {})
                        x = [g.get(tipo(a[1]), 0) for a in om[0]]
                    if x:
                        p = [q + y for q, y in zip(p, x)]
                v = om[0][p.index(max(p))]
            else:
                v = self.cerca(s)
            out.append((s, a, b, [(s, s.lower(), "_", "")] if v is None else [(f, l, u, t) for f, (l, u, t) in zip(*v)]))
        return out


def codifica(variante, parti, c=None):
    return V2.codifica(variante, parti, c or Compilatore())


# ---------------------------------------------------------------- agreement with Stanza

GRUPPI = {"wikipedia_val": ("val", slice(None)), "web_mmarco_sviluppo": ("mmarco", slice(SVILUPPO_WEB))}


def accordo(sistemi):
    import difflib
    testi = {}
    for p in ("val", "mmarco"):
        for r in open(R / "t2/dati" / f"corpus_{p}.jsonl", encoding="utf-8"):
            x = json.loads(r); testi[x["id"]] = x["text"]
    out = {}
    for g, (pre, sl) in GRUPPI.items():
        n = Counter()
        for f in sorted(A.glob(f"{pre}-*.jsonl.gz"))[sl]:
            for r in gzip.open(f, "rt", encoding="utf-8"):
                x = json.loads(r)
                st = [a for fr in x["frasi"] for _, _, _, ws in fr for a in V2.analisi(ws)]; n["tot"] += len(st)
                for nome, c in sistemi.items():
                    an = [a for _, _, _, ws in c.token(testi[x["id"]]) for a in V2.analisi(ws)]
                    for q, a, b in (("lemmi", [y[0] for y in st], [y[0] for y in an]), ("completo", st, an)):
                        n[nome, q] += sum(z.size for z in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())
        out[g] = {"unita_stanza": n["tot"], **{s: {"lemmi_ritrovati": round(100 * n[s, "lemmi"] / n["tot"], 2),
                                                  "analisi_complete_ritrovate": round(100 * n[s, "completo"] / n["tot"], 2)} for s in sistemi}}
        print(g, json.dumps(out[g]), flush=True)
    return out


def oro():
    """Pairs (sentence, [(lemma, UPOS)]) annotated by hand: development sets of UD ISDT and VIT. The test sets are not used."""
    for tb in ("isdt", "vit"):
        t, a = None, []
        for l in open(R / f"t1/dati/it_{tb}-ud-dev.conllu", encoding="utf-8"):
            if l.startswith("# text = "):
                t = l[9:].strip()
            elif l[0].isdigit() and (c := l.split("\t"))[0].isdigit():
                a.append((c[2].lower(), c[3]))
            elif not l.strip():
                yield tb, t, a; a = []


def accordo_oro(sistemi):
    import difflib
    n = Counter()
    for tb, t, a in oro():
        n[tb] += len(a)
        for nome, c in sistemi.items():
            b = [(y[0], y[1]) for w in c.token(t) for y in V2.analisi(w[3])]
            for q, u, v in (("lemmi", [x[0] for x in a], [x[0] for x in b]), ("lemma+UPOS", a, b)):
                n[tb, nome, q] += sum(z.size for z in difflib.SequenceMatcher(None, u, v, autojunk=False).get_matching_blocks())
    out = {tb: {s: {q: round(100 * n[tb, s, q] / n[tb], 2) for q in ("lemmi", "lemma+UPOS")} for s in sistemi} for tb in ("isdt", "vit")}
    print(json.dumps(out, indent=1), flush=True)
    return out


def taratura():
    conti = pickle.load(open(CONTI, "rb"))
    s = {"v1": V2.Compilatore(1), "v2": V2.Compilatore(2)}
    for so, m, g in ((0.95, 3.0, False), (0.95, 3.0, True), (0.95, 1.0, True), (0.9, 3.0, True)):
        T = tabella(conti, so, m, generici=g); s[f"soglia{so} m{m} generici{int(g)}"] = Compilatore(T)
        print(so, m, g, {k: len(v) for k, v in T.items()}, T["generici"]["prima"].get("AUX:avere"), flush=True)
    for nome, c in s.items():
        print(nome, [(w[1], w[2]) for t in c.token("Ieri dobbiamo inviarglieli perché lo stato li ha richiesti.") for w in t[3]], flush=True)
    (R / "t3/risultati-taratura-v3.json").write_text(json.dumps({"oro_ud_sviluppo": accordo_oro(s), **accordo(s)}, indent=2))


def costruisci():
    """Table chosen by the tuning (threshold 0.95, m 1, general back-off), as pickle and as JSON for the Rust encoder."""
    T = tabella(pickle.load(open(CONTI, "rb")))
    pickle.dump(T, open(TAB, "wb"))
    voc = pickle.load(open(R / "t2/dati/enc/fatt_vocabolario.pkl", "rb")); idx = {}
    i = lambda v: idx.setdefault(v, len(idx))
    out = {"versione": 3, "tabella": {k: i(v) for k, v in T["tabella"].items()}, "minuscole": {k: i(v) for k, v in T["minuscole"].items()},
           "omografi": {k: [[i(v) for v in a], b] for k, (a, b) in T["omografi"].items()},
           "prima": [[a, b, v] for (a, b), v in T["prima"].items()], "dopo": [[a, b, v] for (a, b), v in T["dopo"].items()],
           "generici": T["generici"], "tronchi": T["tronchi"], "code": T["code"], "lemmi": voc["lemmi"], "tratti": voc["tratti"], "upos": voc["upos"]}
    out["voci"] = [[list(f), [list(a) for a in an]] for f, an in idx]
    p = R / "t2/dati/enc/morfeo-v3.json"
    p.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(p, f"{p.stat().st_size / 1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    {"conta": conta_tutto, "taratura": taratura, "costruisci": costruisci}[sys.argv[1]]()
