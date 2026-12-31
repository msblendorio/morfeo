"""Exploratory (29 Dec 2026): how much of Stanza can be "compiled" into a form -> analysis table.

Table built on the T2 training analysis (50M words): for each Stanza token (exact form), the most frequent
analysis, i.e. the words the splitter divides it into, with lemma (lowercase, as in MORFEO), UPOS and features.
Measured on the T2 validation set (0.5M words, never seen by the table), per Stanza token occurrence:
  - coverage: form present in the table (with fallback to the lowercase form);
  - full agreement (split + lemmas + UPOS + features), lemmas only (lemma-only MORFEO input), split, UPOS;
  - share of ambiguous forms (most frequent analysis below 90% of occurrences) and agreement on them;
  - pre-tokenization: how many Stanza tokens a simple regular expression reproduces;
  - table speed (pre-tokenization + lookup, one process), to compare with t2/risultati-velocita.json.
Usage, from research/: nice python3 t3/tabella_stanza.py   ->  t3/risultati-tabella.json, t2/dati/enc/tabella_morfeo.pkl
"""
import gzip
import json
import pickle
import re
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

R = Path(__file__).resolve().parent.parent
A = R / "t2" / "dati" / "analisi"
PRE = re.compile(r"\d+(?:[.,]\d+)*|\w+['’]|\w+(?:-\w+)*|[^\w\s]")


def analisi(ws):
    return tuple(((l or f).lower(), u or "_", t or "") for f, l, u, t in ws)


def divisione(ws):
    return tuple(w[0] for w in ws)


def conta(f):
    c = defaultdict(Counter)
    for r in gzip.open(f, "rt", encoding="utf-8"):
        for fr in json.loads(r)["frasi"]:
            for testo, _, _, ws in fr:
                c[testo][(divisione(ws), analisi(ws))] += 1
    return c


def main():
    t0 = time.time()
    tot = defaultdict(Counter)
    with Pool(4) as p:
        for c in p.imap_unordered(conta, sorted(A.glob("train-*.jsonl.gz")), chunksize=4):
            for k, v in c.items():
                tot[k].update(v)
    print(f"conteggi: {len(tot):,} forme in {time.time() - t0:.0f} s", flush=True)
    tabella, ambigue = {}, set()
    for k, v in tot.items():
        (top, n), = v.most_common(1)
        tabella[k] = top
        if n < 0.9 * sum(v.values()):
            ambigue.add(k)
    minuscole = {}
    for k, v in tot.items():  # fallback: lowercase form -> most frequent analysis among its capitalization variants
        minuscole.setdefault(k.lower(), Counter()).update(v)
    minuscole = {k: v.most_common(1)[0][0] for k, v in minuscole.items()}
    del tot

    n = Counter()
    testi = {json.loads(x)["id"]: json.loads(x)["text"] for x in open(R / "t2" / "dati" / "corpus_val.jsonl", encoding="utf-8")}
    for f in sorted(A.glob("val-*.jsonl.gz")):
        for r in gzip.open(f, "rt", encoding="utf-8"):
            x = json.loads(r)
            t = testi[x["id"]]
            stanza = {(a, b) for fr in x["frasi"] for _, a, b, _ in fr}
            pre = {(m.start(), m.end()) for m in PRE.finditer(t)}
            n["pre_uguali"] += len(stanza & pre); n["pre_stanza"] += len(stanza)
            for fr in x["frasi"]:
                for testo, _, _, ws in fr:
                    n["token"] += 1
                    voce = tabella.get(testo) or minuscole.get(testo.lower())
                    if voce is None:
                        n["fuori"] += 1
                        continue
                    d, an = voce
                    ok = d == divisione(ws) and an == analisi(ws)
                    n["completo"] += ok
                    n["lemmi"] += tuple(a[0] for a in an) == tuple(a[0] for a in analisi(ws))
                    n["divisione"] += d == divisione(ws)
                    n["upos"] += tuple(a[1] for a in an) == tuple(a[1] for a in analisi(ws))
                    if len(ws) > 1:
                        n["con_clitici"] += 1; n["clitici_ok"] += d == divisione(ws)
                    if testo in ambigue:
                        n["ambigue"] += 1; n["ambigue_ok"] += ok; n["ambigue_lemmi"] += tuple(a[0] for a in an) == tuple(a[0] for a in analisi(ws))

    coperti = n["token"] - n["fuori"]
    pc = lambda a, b: round(100 * a / b, 2)
    out = {"forme_in_tabella": len(tabella), "token_convalida": n["token"],
           "copertura": pc(coperti, n["token"]),
           "accordo_su_coperti": {k: pc(n[k], coperti) for k in ("completo", "lemmi", "divisione", "upos")},
           "accordo_su_tutti": {k: pc(n[k], n["token"]) for k in ("completo", "lemmi")},
           "token_con_clitici": n["con_clitici"], "divisione_clitici_ok": pc(n["clitici_ok"], max(1, n["con_clitici"])),
           "quota_ambigue": pc(n["ambigue"], coperti), "ambigue_completo": pc(n["ambigue_ok"], max(1, n["ambigue"])),
           "ambigue_lemmi": pc(n["ambigue_lemmi"], max(1, n["ambigue"])),
           "pre_tokenizzazione_uguale_a_stanza": pc(n["pre_uguali"], n["pre_stanza"])}

    # speed: pre-tokenization + lookup, one process, on the validation text
    lista = list(testi.values()); parole = sum(len(t.split()) for t in lista)
    t1 = time.perf_counter()
    for t in lista:
        for m in PRE.finditer(t):
            s = m.group()
            tabella.get(s) or minuscole.get(s.lower())
    out["parole_al_secondo"] = round(parole / (time.perf_counter() - t1))
    vel = json.loads((R / "t2" / "risultati-velocita.json").read_text())
    out["riferimento_parole_al_secondo"] = {k: round(vel[k]) for k in ("bpe", "unigram")}
    (R / "t3" / "risultati-tabella.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    with open(R / "t2" / "dati" / "enc" / "tabella_morfeo.pkl", "wb") as f:
        pickle.dump({"tabella": tabella, "minuscole": minuscole, "ambigue": ambigue}, f)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
