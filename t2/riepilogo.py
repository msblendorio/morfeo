"""T2: STS-B summary (test, after the conversion), mean over seeds, and criterion for T3 (protocollo.md).
Usage, from research/: python3 t2/riepilogo.py | tee t2/risultati-stsb.txt
"""
import json
from pathlib import Path
from statistics import mean, stdev

QUI = Path(__file__).parent
r = {}
for f in sorted((QUI / "esecuzioni").glob("*-lr0.0006/stsb.json")):
    x = json.loads(f.read_text())
    r.setdefault(x["variante"], []).append(x)
print(f"{'variante':10} {'semi':>4} {'test':>13} {'dev':>6} {'test prima':>10}")
for v in ("bpe", "unigram", "bpe_morf", "fatt"):
    xs = r.get(v, [])
    if xs:
        t = [x["dopo"]["test"] for x in xs]
        sd = f"±{stdev(t):.2f}" if len(t) > 1 else ""
        print(f"{v:10} {len(xs):>4} {mean(t):7.2f}{sd:>6} {mean(x['dopo']['dev'] for x in xs):6.2f} "
              f"{mean(x['prima']['test'] for x in xs):10.2f}   semi: {', '.join(f'{y:.2f}' for y in t)}")
if all(len(r.get(v, [])) == 3 for v in ("bpe", "unigram", "fatt")):
    m = {v: mean(x["dopo"]["test"] for x in r[v]) for v in r}
    soglia = max(m["bpe"], m["unigram"]) - 2
    divergenze = [l for l in (QUI / "esecuzioni").glob("fatt-*-lr0.0006/log.jsonl") if "divergenza" in l.read_text()]
    ok = m["fatt"] >= soglia and not divergenze
    print(f"\nCriterio: fatt {m['fatt']:.2f} >= max(bpe, unigram) - 2 = {soglia:.2f}, divergenze: {len(divergenze)}"
          f" -> {'non peggiore: si passa a T3' if ok else 'peggiore: niente T3 in questa forma'}")
    if "bpe_morf" in m and m["bpe_morf"] > m["fatt"]:
        print("Il BPE morfologico batte la fattorizzata: va detto.")
else:
    print("\nCriterio: servono 3 semi per bpe, unigram e fatt.")
