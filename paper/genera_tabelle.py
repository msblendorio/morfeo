"""Creates tabelle/risultati.tex and tabelle/numeri.tex from the latest phase 0 CSV.

Excludes triplets marked "no" in fase0/revisione.csv. If conferma_autore is
filled in, it takes precedence over ok_si_no (Claude's judgment). Usage: python3 genera_tabelle.py
"""
import csv
import math
from collections import OrderedDict
from pathlib import Path

QUI = Path(__file__).resolve().parent
FASE0 = QUI.parent / "fase0"
NOMI = OrderedDict([
    ("clitici", "Clitics"), ("tempo_aspetto", "Tense and aspect"), ("modo", "Mood"),
    ("soggetto_sottinteso", "Null subject"), ("derivazione", "Derivation"),
    ("grafia", "Spelling and accents"), ("negazione", "Negation"),
    ("ruoli", "Argument roles"), ("quantita", "Quantity"), ("preposizioni", "Prepositions")])
BREVI = {"baseline-caratteri": "Char", "BAAI/bge-m3": "BGE-M3",
         "intfloat/multilingual-e5-base": "mE5-base",
         "intfloat/multilingual-e5-large": "mE5-large",
         "nickprock/Italian-ModernBERT-base-embed-mmarco-mnrl": "IT-MBERT"}


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - r), min(1.0, c + r)


def leggi(percorso):
    testo = percorso.read_text(encoding="utf-8-sig")
    sep = ";" if testo.split("\n", 1)[0].count(";") > testo.split("\n", 1)[0].count(",") else ","
    return list(csv.DictReader(testo.splitlines(), delimiter=sep))


def main():
    dettagli = sorted((FASE0 / "risultati").glob("*-dettaglio.csv"))
    if not dettagli:
        raise SystemExit("Nessun risultato: lancia prima fase0/avvia.sh")
    # The v1 results use the v1 review.
    revisione = "revisione_v1.csv" if dettagli[-1].name.startswith("v1") else "revisione.csv"
    scarti = {r["id"] for r in leggi(FASE0 / revisione)
              if ((r.get("conferma_autore") or "").strip() or r["ok_si_no"] or "").strip().lower() == "no"}
    righe = [r for r in leggi(dettagli[-1]) if r["id"] not in scarti]
    modelli = list(OrderedDict.fromkeys(r["modello"] for r in righe))

    def voti(m, campo, valore):
        return [int(r["corretto"]) for r in righe if r["modello"] == m and r[campo] == valore]

    def testa(m):
        return BREVI.get(m, m.split("/")[-1]).replace("_", r"\_")

    def riga(nome, campo, valore, intervallo=False):
        celle = []
        for m in modelli:
            v = voti(m, campo, valore)
            if not v:
                celle.append("--")
            elif intervallo:
                lo, hi = wilson(sum(v), len(v))
                celle.append(rf"\shortstack{{{100*sum(v)/len(v):.0f}\\{{\scriptsize [{100*lo:.0f}, {100*hi:.0f}]}}}}")
            else:
                celle.append(f"{100*sum(v)/len(v):.0f}")
        return " & ".join([nome] + celle) + r" \\"

    chiavi, k = list(NOMI), len(modelli) + 1
    n = len({r["id"] for r in righe})
    out = [r"\begin{table}[ht]", r"\centering",
           rf"\caption{{Triplet accuracy (\%) on {n} items. Brackets show 95\% Wilson intervals.}}",
           r"\label{tab:results}", r"\small",
           r"\begin{tabular}{@{}l" + "c" * len(modelli) + "@{}}", r"\toprule",
           " & ".join(["Category"] + [testa(m) for m in modelli]) + r" \\", r"\midrule"]
    for gruppo, titolo, fen in (("morfologia", "Morphology", chiavi[:6]),
                                ("controllo", "Control", chiavi[6:])):
        out.append(rf"\multicolumn{{{k}}}{{@{{}}l}}{{\emph{{{titolo}}}}} \\")
        out += [riga(NOMI[f], "fenomeno", f) for f in fen]
        out.append(r"\addlinespace[2pt]")
        out.append(riga(r"\textbf{All " + titolo.lower() + "}", "gruppo", gruppo, True))
        out.append(r"\midrule" if gruppo == "morfologia" else r"\bottomrule")
    out += [r"\end{tabular}", r"\end{table}", ""]
    (QUI / "tabelle").mkdir(exist_ok=True)
    (QUI / "tabelle" / "risultati.tex").write_text("\n".join(out), encoding="utf-8")
    # Numbers quoted in the paper text: neural models only, without the baseline.
    neurali = [m for m in modelli if m != "baseline-caratteri"]
    acc = {g: [100 * sum(v) / len(v) for v in (voti(m, "gruppo", g) for m in neurali)]
           for g in ("morfologia", "controllo")}
    numeri = {"nModelli": len(neurali), "maxMorfologia": max(acc["morfologia"]),
              "maxControllo": max(acc["controllo"]),
              "maxDivario": max(abs(a - b) for a, b in zip(acc["morfologia"], acc["controllo"]))}
    (QUI / "tabelle" / "numeri.tex").write_text(
        "".join(rf"\newcommand{{\{k}}}{{{v:.0f}}}" + "\n" for k, v in numeri.items()), encoding="utf-8")
    print(f"Tabella creata da {dettagli[-1].name}: {n} terzine, {len(scarti)} scartate, {len(modelli)} modelli")


if __name__ == "__main__":
    main()
