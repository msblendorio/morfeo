"""T1: Stanza and spaCy on Italian UD. Rules in protocollo.md.

Usage, from research/:  fase0/.venv/bin/python t1/valuta.py [test|dev]
"""
import csv
import importlib.util
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import analizzatore  # noqa: E402  (also applies the torch.load exception for Stanza)

QUI = Path(__file__).parent
DATI, RIS = QUI / "dati", QUI / "risultati"
PARTE = sys.argv[1] if len(sys.argv) > 1 else "test"  # "test" or "dev"
SUFFISSO = "" if PARTE == "test" else f"-{PARTE}"
TREEBANK = {tb: f"it_{tb.lower()}-ud-{PARTE}.conllu" for tb in ("ISDT", "VIT", "PoSTWITA")}
SOGLIE = {"Words": 0.98, "Lemmas": 0.95, "UFeats": 0.95, "clitici": 0.90}

spec = importlib.util.spec_from_file_location("ud_eval", DATI / "conll18_ud_eval.py")
ud_eval = importlib.util.module_from_spec(spec); spec.loader.exec_module(ud_eval)


def leggi_oro(path):
    """Per sentence: text, number of words, and verb+clitic forms (form, parts)."""
    frasi, cur = [], None
    for riga in open(path, encoding="utf-8"):
        riga = riga.rstrip("\n")
        if riga.startswith("# text = "):
            cur = {"testo": riga[9:], "parole": 0, "clitici": [], "semplici": set(), "mwt": None}
        elif not riga:
            if cur:
                frasi.append(cur)
            cur = None
        elif cur and not riga.startswith("#"):
            c = riga.split("\t")
            if "-" in c[0]:
                cur["mwt"] = {"forma": c[1].lower(), "fine": int(c[0].split("-")[1]), "parti": [], "upos": [], "feats": []}
            elif "." not in c[0]:
                cur["parole"] += 1
                m = cur["mwt"]
                if not m:
                    cur["semplici"].add(c[1].lower())
                if m:
                    m["parti"].append(c[1].lower()); m["upos"].append(c[3]); m["feats"].append(c[5])
                    if int(c[0]) == m["fine"]:
                        if m["upos"][0] in ("VERB", "AUX") and any("Clitic=Yes" in f for f in m["feats"][1:]):
                            cur["clitici"].append((m["forma"], tuple(m["parti"])))
                        cur["mwt"] = None
    return frasi


def scrivi_conllu(path, frasi_sys):
    """frasi_sys: per sentence, a list of tokens (text, [(form, lemma, upos, feats)])."""
    with open(path, "w", encoding="utf-8") as f:
        for toks in frasi_sys:
            i = 1
            for testo, parole in toks:
                if len(parole) > 1:
                    f.write(f"{i}-{i + len(parole) - 1}\t{testo}" + "\t_" * 8 + "\n")
                for forma, lemma, upos, feats in parole:
                    # ponytail: dummy tree (a chain) only because the CoNLL script requires one; syntax is not measured
                    f.write(f"{i}\t{forma}\t{lemma or '_'}\t{upos or '_'}\t_\t{feats or '_'}\t{i - 1}\t{'root' if i == 1 else 'dep'}\t_\t_\n")
                    i += 1
            f.write("\n")


def con_stanza(clitici=False, correzioni=False):
    analizza_testi = analizzatore.crea(clitici=clitici, correzioni=correzioni)

    def analizza(testi):
        return [[(t, parole) for t, _, _, parole in frasi[0]] for frasi in analizza_testi(testi)]
    return analizza


def con_stanza_clitici():
    return con_stanza(clitici=True)


def con_spacy():
    import spacy
    nlp = spacy.load("it_core_news_lg", exclude=["parser", "ner"])

    def analizza(testi):
        return [[(t.text, [(t.text, t.lemma_, t.pos_, str(t.morph))]) for t in d if not t.is_space]
                for d in nlp.pipe(testi)]
    return analizza


def clitici_presi(oro, sistema):
    tot = presi = 0
    for fo, fs in zip(oro, sistema):
        sys_tok = {(t.lower(), tuple(p[0].lower() for p in parole)) for t, parole in fs}
        tot += len(fo["clitici"])
        presi += sum(c in sys_tok for c in fo["clitici"])
    return presi / tot if tot else float("nan"), tot


def divisioni_sbagliate(oro, sistema):
    """Tokens split by the system that appear as a single word in the gold standard of the same sentence."""
    return sum(len(p) > 1 and t.lower() in fo["semplici"] for fo, fs in zip(oro, sistema) for t, p in fs)


def main():
    RIS.mkdir(exist_ok=True)
    righe = []
    analizzatori = [("Stanza", "Stanza", con_stanza), ("Stanza + clitici", "StanzaClitici", con_stanza_clitici),
                    ("Stanza + clitici v2", "StanzaCliticiV2", lambda: con_stanza(clitici=True, correzioni=True)),
                    ("spaCy it_core_news_lg", "spaCy", con_spacy)]
    for nome, sigla, crea in analizzatori:
        analizza = crea()
        for tb, file in TREEBANK.items():
            oro = leggi_oro(DATI / file)
            t0 = time.perf_counter()
            sistema = analizza([f["testo"] for f in oro])
            sec = time.perf_counter() - t0
            if len(sistema) != len(oro):
                sys.exit(f"{nome}/{tb}: {len(sistema)} frasi invece di {len(oro)}")
            out = RIS / f"{tb}-{sigla}{SUFFISSO}.conllu"
            scrivi_conllu(out, sistema)
            s = ud_eval.evaluate(ud_eval.load_conllu_file(str(DATI / file)), ud_eval.load_conllu_file(str(out)))
            cl, ncl = clitici_presi(oro, sistema)
            righe.append({"analizzatore": nome, "treebank": tb, "Words": s["Words"].f1, "UPOS": s["UPOS"].f1,
                          "Lemmas": s["Lemmas"].f1, "UFeats": s["UFeats"].f1, "clitici": cl, "n_clitici": ncl, "divisioni_sbagliate": divisioni_sbagliate(oro, sistema),
                          "parole_al_secondo": sum(f["parole"] for f in oro) / sec})
            print(righe[-1], file=sys.stderr)
    with open(RIS / f"riepilogo{SUFFISSO}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(righe[0])); w.writeheader(); w.writerows(righe)
    print(f"\n{'analizzatore':24} {'treebank':9} {'Words':>6} {'UPOS':>6} {'Lemmas':>7} {'UFeats':>7} {'clitici':>9} {'div.sbagl':>9} {'par/s':>7}")
    for r in righe:
        print(f"{r['analizzatore']:24} {r['treebank']:9} {r['Words']:6.1%} {r['UPOS']:6.1%} {r['Lemmas']:7.1%}"
              f" {r['UFeats']:7.1%} {r['clitici']:6.0%}/{r['n_clitici']:<3} {r['divisioni_sbagliate']:9} {r['parole_al_secondo']:7.0f}")
    print(f"\nAdatto secondo il protocollo (ISDT e VIT, parte {PARTE}):")
    for nome in dict.fromkeys(r["analizzatore"] for r in righe):
        sel = [r for r in righe if r["analizzatore"] == nome and r["treebank"] in ("ISDT", "VIT")]
        ko = [f"{k} {r['treebank']}" for r in sel for k, v in SOGLIE.items() if not r[k] >= v]
        media = sum(r["Lemmas"] + r["UFeats"] for r in sel) / (2 * len(sel))
        print(f"  {nome}: {'sì' if not ko else 'no, sotto soglia: ' + ', '.join(ko)} (media Lemmas+UFeats {media:.1%})")


if __name__ == "__main__":
    main()
