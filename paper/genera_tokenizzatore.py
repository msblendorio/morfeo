"""Tables and numbers of the tokenizer programme (T0, T1, T2, T3c candidates), read from the result files.
No number in the paper is written by hand: everything is regenerated with  python3 paper/genera_tokenizzatore.py
Writes paper/tabelle/{t0,t1,t2,t2_sonde,candidati}.tex and paper/tabelle/numeri_tok.tex."""
import csv
import json
import statistics
from pathlib import Path

R = Path(__file__).resolve().parent.parent
T = R / "paper" / "tabelle"
NUMERI = {}


def num(nome, valore, cifre=1):
    NUMERI[nome] = (f"{valore:.{cifre}f}" if isinstance(valore, float) else str(valore)).replace("-", r"\ensuremath{-}")


def tabella(nome, didascalia, etichetta, colonne, testa, righe, nota=None):
    out = [r"\begin{table}[ht]", r"\centering", rf"\caption{{{didascalia}}}", rf"\label{{{etichetta}}}", r"\small",
           rf"\begin{{tabular}}{{@{{}}{colonne}@{{}}}}", r"\toprule", testa + r" \\", r"\midrule"]
    out += [r if r.startswith(("\\addlinespace", "\\midrule")) else r + r" \\" for r in righe]
    out += [r"\bottomrule", r"\end{tabular}"]
    if nota:
        out.append(rf"\par\smallskip\parbox{{\linewidth}}{{\footnotesize {nota}}}")
    out += [r"\end{table}", ""]
    (T / f"{nome}.tex").write_text("\n".join(out), encoding="utf-8")


def t0():
    righe = list(csv.DictReader(open(R / "t0/risultati/riepilogo.csv", encoding="utf-8")))
    nomi = {"XLM-R (BGE-M3, mE5)": "XLM-R (BGE-M3, mE5)", "IT-ModernBERT": "Italian ModernBERT",
            "BERT italiano (dbmdz)": "Italian BERT (dbmdz)", "Minerva-7B": "Minerva-7B",
            "Qwen3-Embedding": "Qwen3-Embedding", "BPE 32k (Wikipedia it)": "BPE 32k (it Wikipedia)",
            "Unigram 32k (Wikipedia it)": "Unigram 32k (it Wikipedia)"}
    get = lambda tok, cat: next(r for r in righe if r["tokenizzatore"] == tok and r["categoria"] == cat)
    corpo, risp = [], []
    for tok, nome in nomi.items():
        tutte, fl, cl = get(tok, "TUTTE (SIGMORPHON)"), get(tok, "flessione"), get(tok, "clitici")
        p = lambda r, k: 100 * float(r[k])
        risp.append(p(tutte, "rispettate"))
        corpo.append(f"{nome} & {float(tutte['token_per_parola']):.2f} & {p(tutte, 'rispettate'):.0f} & "
                     f"{p(fl, 'recall'):.0f} / {p(fl, 'recall_casuale'):.0f} & {p(cl, 'recall'):.0f} / {p(cl, 'recall_casuale'):.0f}")
    n = int(get("IT-ModernBERT", "TUTTE (SIGMORPHON)")["parole"])
    tabella("t0", rf"How subword tokenizers segment Italian words ({str(n)[:-3]}{{,}}{str(n)[-3:]} words with gold segmentations from the SIGMORPHON 2022 data, plus 2,000 verb forms with clitics). "
            r"\emph{Respected}: words whose gold boundaries are all token boundaries. \emph{Recall / random}: share of gold boundaries that are also token boundaries, "
            r"against the share expected from the same number of random cuts.",
            "tab:t0", "lcccc", r"Tokenizer & Tokens/word & Respected (\%) & \shortstack{Inflection\\recall / random} & \shortstack{Clitics\\recall / random}",
            corpo)
    num("tzeroRispMin", min(risp), 0); num("tzeroRispMax", max(risp), 0); num("tzeroParole", f"{n:,}".replace(",", "{,}"))
    num("tzeroTok", len(nomi))


def t1():
    righe = list(csv.DictReader(open(R / "t1/risultati/riepilogo.csv", encoding="utf-8")))
    nomi = {"spaCy it_core_news_lg": "spaCy (it\\_core\\_news\\_lg)", "Stanza": "Stanza",
            "Stanza + clitici v2": "Stanza + clitic splitter (ours)"}
    corpo = []
    for a, nome in nomi.items():
        for tb in ("ISDT", "VIT", "PoSTWITA"):
            r = next(x for x in righe if x["analizzatore"] == a and x["treebank"] == tb)
            p = lambda k: 100 * float(r[k])
            corpo.append(f"{nome if tb == 'ISDT' else ''} & {tb} & {p('Lemmas'):.1f} & {p('UPOS'):.1f} & {p('UFeats'):.1f} & "
                         f"{p('clitici'):.0f} ({r['n_clitici']}) & {float(r['parole_al_secondo']):,.0f}".replace(",", "{,}"))
            if a == "Stanza + clitici v2":
                num(f"tunoClitici{tb}", p("clitici"), 0); num(f"tunoLemmi{tb}", p("Lemmas"), 1)
            if a == "Stanza":
                num(f"tunoCliticiStanza{tb}", p("clitici"), 0)
        corpo.append(r"\addlinespace[2pt]")
    corpo.pop()
    dev = list(csv.DictReader(open(R / "t1/risultati/riepilogo-dev.csv", encoding="utf-8")))
    for tb in ("ISDT", "VIT"):
        r = next(x for x in dev if x["analizzatore"] == "Stanza + clitici v2" and x["treebank"] == tb)
        num(f"tunoCliticiDev{tb}", 100 * float(r["clitici"]), 0)
    tabella("t1", r"Analyzers on the test sets of three Italian UD treebanks (CoNLL 2018 scorer, F1 \%). "
            r"\emph{Clitics}: verb forms with attached clitic pronouns that are split correctly, with their number in brackets. Speed in words per second on CPU.",
            "tab:t1", "llccccr", r"Analyzer & Treebank & Lemma & UPOS & Features & Clitics & Words/s", corpo)


def esecuzioni(variante, lr):
    return [json.loads(f.read_text()) for f in sorted((R / "t2/esecuzioni").glob(f"{variante}-s*-lr{lr}/stsb.json"))]


def t2():
    varianti = [("bpe", "BPE"), ("unigram", "Unigram"), ("bpe_morf", "Morphological BPE"), ("fatt", r"\textbf{\textsc{Morfeo} (ours)}")]
    macro = {"bpe": "Bpe", "unigram": "Unigram", "bpe_morf": "BpeMorf", "fatt": "Fatt"}
    corpo, medie = [], {}
    for v, nome in varianti:
        es = esecuzioni(v, "0.0006")
        assert len(es) == 3, (v, len(es))
        test = [e["dopo"]["test"] for e in es]
        dev = statistics.mean(e["dopo"]["dev"] for e in es)
        prima = statistics.mean(e["prima"]["test"] for e in es)
        m, sd = statistics.mean(test), statistics.stdev(test)
        medie[v] = m
        corpo.append(f"{nome} & {m:.2f} $\\pm$ {sd:.2f} & {' / '.join(f'{x:.1f}' for x in test)} & {dev:.2f} & {prima:.1f}")
        num(f"tdue{macro[v]}", m, 2); num(f"tdue{macro[v]}Sd", sd, 2); num(f"tdue{macro[v]}Prima", prima, 1)
    rif = max(medie["bpe"], medie["unigram"])
    num("tdueSoglia", rif - 2, 2); num("tdueVantaggio", medie["fatt"] - rif, 2)
    info = {v: json.loads((R / f"t2/esecuzioni/{v}-s0-lr0.0006/info.json").read_text()) for v in ("bpe", "fatt")}
    num("tdueParamPezzi", info["bpe"]["parametri"] / 1e6, 1); num("tdueParamFatt", info["fatt"]["parametri"] / 1e6, 1)
    num("tduePassi", f"{info['bpe']['passi_totali']:,}".replace(",", "{,}")); num("tdueEsempi", f"{info['bpe']['esempi_train']:,}".replace(",", "{,}"))
    tabella("t2", r"STS-B Italian (Spearman $\times 100$) for four encoders that differ only in their input. Mean and standard deviation over 3 seeds; "
            r"\emph{Dev} and \emph{Before} (test, before contrastive fine-tuning) are exploratory.",
            "tab:t2", "lcccc", r"Input & Test & Seeds 0 / 1 / 2 & Dev & Before", corpo)
    # UD probes, last layer
    d = json.loads((R / "t2/risultati-esplorative.json").read_text())
    attr = ["UPOS", "Number", "Gender", "Person", "Tense", "Mood", "VerbForm"]
    corpo = []
    for a in attr:
        celle = [f"{100 * d['maggioritaria'][a]:.1f}"]
        for v, _ in varianti:
            celle.append(f"{100 * statistics.mean(s[a][-1] for s in d['sonde'][v]):.1f}")
        corpo.append(" & ".join([a] + celle))
    tabella("t2_sonde", r"Linear probes on the frozen last layer, UD Italian-ISDT test, accuracy \% (mean of 3 seeds). "
            r"The \textsc{Morfeo} encoder receives part of speech and features as input, so its scores are shown but not comparable.",
            "tab:t2_sonde", "lccccc", r"Attribute & Majority & BPE & Unigram & Morph.\ BPE & \textcolor{gray}{\textsc{Morfeo}}", corpo)
    # v1 triplets
    for v, _ in varianti:
        num(f"tdueSanita{macro[v]}", 100 * statistics.mean(s["sanita"] for s in d["terzine"][v]), 0)


def t3a():
    tassi = json.loads((R / "t3/tassi.json").read_text())
    lr = {**tassi, "unigram_teste": tassi["unigram"], "fatt_lemma": tassi["fatt"], "bpe_morf": 6e-4}
    nomi = {"bpe": "BPE", "unigram": "Unigram", "bpe_morf": r"Morphological BPE$^\dagger$", "unigram_teste": "Unigram with heads",
            "fatt_lemma": r"\textsc{Morfeo}, lemma only", "fatt": r"\textbf{\textsc{Morfeo}}"}
    macro = {"bpe": "Bpe", "unigram": "Unigram", "bpe_morf": "BpeMorf", "unigram_teste": "UnigramTeste", "fatt_lemma": "FattLemma", "fatt": "Fatt"}
    esp = lambda x: {1e-3: r"$1\times10^{-3}$", 6e-4: r"$6\times10^{-4}$"}[x]
    bm25 = []

    def riga(v, tasso, pref):
        ds = sorted((R / "t2/esecuzioni").glob(f"{v}-s*-lr{tasso:g}"))
        es = [json.loads((d / "stsb.json").read_text()) for d in ds if (d / "stsb.json").exists()]
        assert len(es) == 3, (v, tasso, len(es))
        test = [e["dopo"]["test"] for e in es]
        mr = [json.loads((d / "mmarcodev.json").read_text()) for d in ds if (d / "mmarcodev.json").exists()]
        bm25.extend(x["bm25_mrr10"] for x in mr)
        m, sd = statistics.mean(test), statistics.stdev(test)
        num(f"{pref}{macro[v]}", m, 2)
        if len(mr) == 3:
            mm = statistics.mean(x["mrr10"] for x in mr)
            num(f"{pref}{macro[v]}Mrr", mm, 2)
            cella = f"{mm:.2f} $\\pm$ {statistics.stdev(x['mrr10'] for x in mr):.2f}"
        else:
            cella = r"\todo{pending}"
        return m, f"{nomi[v]} & {esp(tasso)} & {m:.2f} $\\pm$ {sd:.2f} & {' / '.join(f'{x:.1f}' for x in test)} & {cella}"

    medie, corpo = {}, []
    for v in ("bpe", "unigram", "bpe_morf", "unigram_teste", "fatt_lemma", "fatt"):
        medie[v], r = riga(v, lr[v], "tre"); corpo.append(r)
    corpo += [r"\midrule", r"\multicolumn{5}{@{}l}{\emph{Section~\ref{sec:t2}, all at $6\times10^{-4}$}}"]
    for v in ("bpe", "unigram", "fatt"):
        corpo.append(riga(v, 6e-4, "treT")[1])
    assert len(set(bm25)) == 1
    corpo += [r"\midrule", rf"BM25 (first-stage ranking) & & & & {bm25[0]:.2f}"]
    num("treBmVenticinque", bm25[0], 2)
    migliore = max(("bpe", "unigram"), key=medie.get)
    num("treAuno", medie["fatt"] - medie["unigram_teste"], 2)
    num("treAdue", medie["fatt_lemma"] - medie[migliore], 2)
    num("treFattSuMigliore", medie["fatt"] - medie[migliore], 2)
    tabella("t3a", r"Controls of Section~\ref{sec:t3a}: STS-B Italian test (Spearman $\times 100$) and MRR@10 on mMARCO Italian dev "
            r"(reranking the BM25 top 100), mean and standard deviation over 3 seeds. Each input at its best learning rate; the two ablations "
            r"use the rate of their parent input. $^\dagger$Kept at $6\times10^{-4}$, below its best rate.",
            "tab:t3a", "llccc", r"Input & LR & STS-B test & Seeds 0 / 1 / 2 & MRR@10", corpo)


def t3c():
    E = R / "t3/esecuzioni"
    leggi = lambda p: json.loads(p.read_text())
    ms = lambda xs: (statistics.mean(xs), statistics.stdev(xs))
    cella = lambda xs: f"{ms(xs)[0]:.2f} $\\pm$ {ms(xs)[1]:.2f}"
    corpo = []
    # untrained models: a single value
    for nome, d, pref in (("Original (250k tokens)", "eorig", "treCOrig"), ("Trimmed (32,768 tokens)", "eridotto", "treCRid")):
        m = leggi(E / d / "misure.json"); w = leggi(E / d / "wic.json")["accuratezza_test"]
        num(pref, m["stsb"]["test"], 2); num(pref + "Mrr", m["mrr10"], 2); num(pref + "Wic", w, 1)
        corpo.append(f"{nome} & -- & {m['stsb']['test']:.2f} & {m['mrr10']:.2f} & {w:.1f}")
    corpo.append(r"\midrule")
    righe = (("\\textsc{Morfeo}-e5-small", "alignment", "efatt-f1-s*-lr0.003", "treCFattUno"),
             ("\\textsc{Morfeo}-e5-small, lemma only", "alignment", "efatt_lemma-f1-s*-lr0.003", "treCLemmaUno"),
             ("Trimmed", "fine-tuning", "eridotto-s*", "treCRidDue"),
             ("\\textsc{Morfeo}-e5-small", "fine-tuning", "efatt-s[0-9]", "treCFattDue"),
             ("\\textsc{Morfeo}-e5-small, lemma only", "fine-tuning", "efatt_lemma-s[0-9]", "treCLemmaDue"))
    medie = {}
    for nome, fase, glob, pref in righe:
        ds = sorted(E.glob(glob)); assert len(ds) == 3, (glob, len(ds))
        if fase == "alignment":
            st = [leggi(d / "stsb_f1.json")["test"] for d in ds]
            mr = [leggi(d / "misure_f1.json")["mrr10"] for d in ds if (d / "misure_f1.json").exists()]
        else:
            st = [leggi(d / "stsb.json")["dopo"]["test"] for d in ds]
            mr = [leggi(d / "mmarcodev.json")["mrr10"] for d in ds]
        wi = [leggi(d / "wic.json")["accuratezza_test"] for d in ds if (d / "wic.json").exists()]
        medie[pref] = ms(st)[0]
        num(pref, ms(st)[0], 2); num(pref + "Sd", ms(st)[1], 2)
        c_mr = c_wi = "--"
        if len(mr) == 3: num(pref + "Mrr", ms(mr)[0], 2); c_mr = cella(mr)
        if len(wi) == 3: num(pref + "Wic", ms(wi)[0], 1); c_wi = f"{ms(wi)[0]:.1f}"
        corpo.append(f"{nome} & {fase} & {cella(st)} & {c_mr} & {c_wi}")
    num("treC", medie["treCFattDue"] - medie["treCRidDue"], 2)
    num("treCPrefisso", leggi(E / "eorig/diagnosi_prefisso.json")["mrr10"], 2)
    tabella("t3c", r"Transfer to multilingual E5 small (Section~\ref{sec:t3c}): STS-B Italian test (Spearman $\times 100$), MRR@10 on mMARCO "
            r"Italian dev and Italian WiC test accuracy. Trained models: mean (and standard deviation) over 3 seeds. Alignment trains only "
            r"the input, with the body frozen; fine-tuning is contrastive, on mMARCO, after alignment for \textsc{Morfeo}. "
            r"MRR@10 and WiC after alignment alone are exploratory.",
            "tab:t3c", "llccc", r"Model & Training & STS-B test & MRR@10 & WiC", corpo)


def t3d():
    leggi = lambda p: json.loads(p.read_text())
    T2, E = R / "t2/esecuzioni", R / "t3/esecuzioni"
    gruppi = (("\\textsc{Morfeo}, lemma only (Sec.~\\ref{sec:t3a})$^*$", T2, "fatt_lemma-s*-lr0.001", "Lemma", False),
              ("\\textsc{Morfeo} (Sec.~\\ref{sec:t3a})", T2, "fatt-s*-lr0.001", "Fatt", False),
              ("\\textsc{Morfeo} (Sec.~\\ref{sec:t2})", T2, "fatt-s*-lr0.0006", "FattT", False),
              ("\\textsc{Morfeo}-e5-small$^*$", E, "efatt-s[0-9]", "E", False),
              ("\\textsc{Morfeo}-e5-small, lemma only", E, "efatt_lemma-s[0-9]", "ELemma", False),
              ("\\textsc{Morfeo}-e5-small, alignment only", E, "efatt-f1-s*-lr0.003", "EUno", True))
    media = lambda xs: statistics.mean(xs) if len(xs) == 3 else None
    f = lambda x: "--" if x is None else f"{x:.2f}"
    corpo, d = [], {}
    for nome, base, glob, m, uno in gruppi:
        ds = sorted(base.glob(glob)); assert len(ds) == 3, (glob, len(ds))
        if uno:
            st = [leggi(x / "stsb_f1.json")["test"] for x in ds]; mr = [leggi(x / "misure_f1.json")["mrr10"] for x in ds]
        else:
            st = [leggi(x / "stsb.json")["dopo"]["test"] for x in ds]; mr = [leggi(x / "mmarcodev.json")["mrr10"] for x in ds]
        v = {k: [leggi(x / f"{k}.json") for x in ds if (x / f"{k}.json").exists()] for k in ("t3d", "v2", "v3")}
        s = {"s": media(st), "s1": media([e["stsb"]["test"] for e in v["t3d"]]), "s2": media([e["stsb"]["test"] for e in v["v2"]]), "s3": media([e["stsb"]["test"] for e in v["v3"]]),
             "m": media(mr), "m1": media([e["mrr10"] for e in v["t3d"]]), "m2": media([e["mrr10"] for e in v["v2"]]), "m3": media([e["mrr10"] for e in v["v3"]])}
        d[m] = s
        for k, x in s.items():
            if x is not None: num(f"treD{m}{k.replace('1', 'Uno').replace('2', 'Due').replace('3', 'Tre').replace('s', 'St').replace('m', 'Mrr')}", x, 2)
        corpo.append(f"{nome} & {f(s['s'])} & {f(s['s1'])} & {f(s['s2'])} & {f(s['s3'])} & {f(s['m'])} & {f(s['m1'])} & {f(s['m2'])} & {f(s['m3'])}")
    for m in ("Lemma", "E"):  # the two decisive models of criterion D (v1, i.e. the protocol's table)
        num(f"treD{m}DiffSt", d[m]["s1"] - d[m]["s"], 2); num(f"treD{m}DiffMrr", d[m]["m1"] - d[m]["m"], 2)
        if d[m]["m2"] is not None:
            num(f"treD{m}DiffMrrDue", d[m]["m2"] - d[m]["m"], 2); num(f"treD{m}DiffStDue", d[m]["s2"] - d[m]["s"], 2)
        num(f"treD{m}DiffMrrTre", d[m]["m3"] - d[m]["m"], 2); num(f"treD{m}DiffStTre", d[m]["s3"] - d[m]["s"], 2)
    for ver, mv in (("v2", "Due"), ("v3", "Tre")):
        num(f"treDEUnoWic{mv}", media([leggi(x / f"wic_{ver}.json")["accuratezza_test"] for x in sorted(E.glob("efatt-f1-s*-lr0.003"))]), 1)
    acc = leggi(R / "t3/risultati-morfeo-v2.json")
    for g, m in (("wikipedia_val", "Wiki"), ("web_mmarco_sviluppo", "Web")):
        for ver, mv in (("v1", "Uno"), ("v2", "Due")):
            num(f"treDAcc{m}{mv}", acc[g][ver]["analisi_complete_ritrovate"], 1)
            num(f"treDLem{m}{mv}", acc[g][ver]["lemmi_ritrovati"], 1)
    tar = leggi(R / "t3/risultati-taratura-v3.json"); V3 = "soglia0.95 m1.0 generici1"  # chosen variant
    for g, m in (("wikipedia_val", "Wiki"), ("web_mmarco_sviluppo", "Web")):
        num(f"treDAcc{m}Tre", tar[g][V3]["analisi_complete_ritrovate"], 1)
    for tb, m in (("isdt", "Isdt"), ("vit", "Vit")):
        for ver, mv in (("v2", "Due"), (V3, "Tre")):
            num(f"treDOro{m}{mv}", tar["oro_ud_sviluppo"][tb][ver]["lemma+UPOS"], 1)
    v3 = leggi(R / "t3/risultati-velocita-v3.json")
    num("treDVelDue", f"{round(v3['v3'], -3):,.0f}".replace(",", "{,}"))
    num("treDVelRust", f"{round(v3['v3_rust'], -3):,.0f}".replace(",", "{,}"))
    ver = leggi(R / "t3/risultati-verifica-rust-v3.json")
    assert all(x["testi_diversi"] == 0 and x["tabella_oov_uguale"] for x in ver.values())
    num("treDRustTesti", f"{sum(x['testi'] for x in ver.values()):,}".replace(",", "{,}"))
    num("treDRustPos", sum(x["posizioni"] for x in ver.values()) / 1e6, 0)
    vel = leggi(R / "t3/risultati-t3d-velocita.json")
    num("treDVelVuota", f"{round(vel['parole_al_secondo_memoria_vuota'], -3):,.0f}".replace(",", "{,}"))
    num("treDVelPiena", f"{round(vel['parole_al_secondo_memoria_piena'], -3):,.0f}".replace(",", "{,}"))
    tabella("t3d", r"Compiled \textsc{Morfeo} (Section~\ref{sec:t3d}): the same weights read the test texts analysed by the analyzer (A), "
            r"by the table fixed in the protocol (v1) or by the two revised tables (v2 and v3, exploratory). STS-B Italian test and MRR@10 on mMARCO "
            r"Italian dev, mean over 3 seeds. $^*$Decisive models of criterion~D.",
            "tab:t3d", "lcccccccc", r"& \multicolumn{4}{c}{STS-B test} & \multicolumn{4}{c}{MRR@10} \\ \cmidrule(lr){2-5}\cmidrule(lr){6-9} "
            r"Model & A & v1 & v2 & v3 & A & v1 & v2 & v3", corpo)


def costo():
    import numpy as np
    pos = {v: len(np.load(R / f"t2/dati/enc/{v}_val.npz")["parola"]) for v in ("bpe", "unigram", "bpe_morf", "fatt")}
    num("costoMenoBpe", 100 * (1 - pos["fatt"] / pos["bpe"]), 0)
    num("costoMenoUnigram", 100 * (1 - pos["fatt"] / pos["unigram"]), 0)
    vel = json.loads((R / "t2/risultati-velocita.json").read_text())
    righe = list(csv.DictReader(open(R / "t1/risultati/riepilogo.csv", encoding="utf-8")))
    an = statistics.mean(float(r["parole_al_secondo"]) for r in righe
                         if r["analizzatore"] == "Stanza + clitici v2" and r["treebank"] in ("ISDT", "VIT"))
    num("costoAnalizzatore", f"{round(an, -2):,.0f}".replace(",", "{,}"))
    num("costoBpe", vel["bpe"] / 1e6, 1)
    num("costoRapporto", f"{round(vel['bpe'] / an, -1):,.0f}".replace(",", "{,}"))
    v3d = json.loads((R / "t3/risultati-t3d-velocita.json").read_text())
    num("treDSuAnalizzatore", f"{round(v3d['parole_al_secondo_memoria_vuota'] / an, -1):,.0f}".replace(",", "{,}"))
    num("treDSottoBpe", vel["bpe"] / v3d["parole_al_secondo_memoria_vuota"], 1)
    rust = json.loads((R / "t3/risultati-velocita-v3.json").read_text())["v3_rust"]
    num("costoRustSuAnalizzatore", f"{round(rust / an, -1):,.0f}".replace(",", "{,}"))
    num("costoRustSottoBpe", vel["bpe"] / rust, 1)
    # positions per word (space-separated words in the validation set) and e5's 510-position limit
    e5 = json.loads((R / "t3/risultati-posizioni-e5.json").read_text())
    assert e5["parole"] == vel["parole"]
    per = {**{v: pos[v] / vel["parole"] for v in ("fatt", "bpe", "unigram")}, "e5": e5["token_e5"] / e5["parole"]}
    for v, m in (("fatt", "Fatt"), ("bpe", "Bpe"), ("unigram", "Unigram"), ("e5", "Efive")):
        num(f"posPerParola{m}", per[v], 2)
    num("paroleFinestraFatt", round(510 / per["fatt"], -1), 0); num("paroleFinestraEfive", round(510 / per["e5"], -1), 0)


def vocabolario():
    import pickle
    import sys
    sys.path.insert(0, str(R / "t2"))
    from prepara import N_HASH
    voc = pickle.load(open(R / "t2/dati/enc/fatt_vocabolario.pkl", "rb"))
    righe = len(voc["lemmi"]) + N_HASH + len(voc["upos"]) + len(voc["tratti"]) + 4  # 4 = capitalisation
    f = lambda n: f"{n:,}".replace(",", "{,}")
    num("vocLemmi", f(len(voc["lemmi"]))); num("vocHash", f(N_HASH)); num("vocUpos", len(voc["upos"]))
    num("vocTratti", len(voc["tratti"])); num("vocRighe", f(righe))
    tabella("vocabolario", r"The \morfeo{} vocabulary. Entries are ingredients, not units of text: the vector of one position "
            r"is the sum of several entries. The same vocabulary serves every base model; only the length of the vectors changes "
            r"(512 in the encoders of Section~\ref{sec:t2}, 384 in \textsc{Morfeo}-e5-small).",
            "tab:vocabolario", "llr", r"Component & Example & Entries",
            [rf"Lemmas (lowercased, with special symbols) & \textit{{mangiare}} & {f(len(voc['lemmi']))}",
             rf"Hashed character $n$-grams for other lemmas & 3--5 characters & {f(N_HASH)}",
             rf"Part of speech (UPOS) & \texttt{{VERB}} & {len(voc['upos'])}",
             rf"Morphological feature values & \texttt{{Tense=Imp}} & {len(voc['tratti'])}",
             r"Capitalisation & initial capital & 4", r"\midrule",
             rf"Total & & {f(righe)}"])
    num("ingressoFattE", righe * 384 / 1e6, 1); num("ingressoRidE", 32768 * 384 / 1e6, 1)
    tab = json.loads((R / "t3/risultati-tabella.json").read_text())
    num("formeCorpus", tab["forme_in_tabella"] / 1e6, 2)


def candidati():
    d = json.loads((R / "t3/risultati-candidati.json").read_text())
    nomi = [("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "paraphrase-multilingual-MiniLM-L12", ""),
            ("intfloat/multilingual-e5-small", "multilingual-e5-small", ""),
            ("alphaedge-ai/multilingual-e5-small-ita-32768", "multilingual-e5-small, trimmed to Italian", ""),
            ("ibm-granite/granite-embedding-107m-multilingual", "granite-embedding-107m-multilingual", ""),
            ("alphaedge-ai/granite-embedding-107m-ita-32768", "granite-embedding-107m, trimmed to Italian", ""),
            ("ibm-granite/granite-embedding-97m-multilingual-r2", "granite-embedding-97m-multilingual-r2", ""),
            ("nickprock/Italian-ModernBERT-base-embed-mmarco-mnrl", "Italian ModernBERT embed (mMARCO)", ""),
            ("nickprock/mmarco-bert-base-italian-uncased", "Italian BERT (mMARCO)", "")]
    corpo = [f"\\texttt{{{n}}} & {d[k]['parametri'] / 1e6:.1f} & {d[k]['test']:.2f} & {d[k]['dev']:.2f}" for k, n, _ in nomi]
    tabella("candidati", r"Existing embedding models on the same STS-B Italian test (Spearman $\times 100$), measured by us with mean pooling as configured by each model. "
            r"Exploratory: used to choose the base model for the transfer experiment. Computed in 32-bit precision; Table~\ref{tab:t3c} uses bf16, hence differences of 0.01.",
            "tab:candidati", "lccc", r"Model & Params (M) & Test & Dev", corpo)
    e5, rid = d["intfloat/multilingual-e5-small"], d["alphaedge-ai/multilingual-e5-small-ita-32768"]
    num("efiveTest", e5["test"], 2); num("efiveRidTest", rid["test"], 2)
    num("efiveParam", e5["parametri"] / 1e6, 0); num("efiveRidParam", rid["parametri"] / 1e6, 1)


def main():
    T.mkdir(exist_ok=True)
    t0(); t1(); t2(); t3a(); t3c(); t3d(); costo(); vocabolario(); candidati()
    (T / "numeri_tok.tex").write_text("".join(rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in NUMERI.items()), encoding="utf-8")
    print(f"{len(NUMERI)} numeri, tabelle t0 t1 t2 t2_sonde candidati")


if __name__ == "__main__":
    main()
