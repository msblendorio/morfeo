"""T3a: summary of STS-B (test, after the embedding stage) and MRR@10 on mMARCO dev, mean over seeds, and criterion A (t3/protocollo.md).
Usage, from research/: python3 t3/riepilogo.py | tee t3/risultati-t3a.txt
"""
import json
from pathlib import Path
from statistics import mean, stdev

R = Path(__file__).resolve().parent.parent
E = R / "t2" / "esecuzioni"
tassi = json.loads((R / "t3" / "tassi.json").read_text())
# learning rate of each variant: ablations take their parent's; the morphological BPE stays at 6e-4 (deviation of 28 Dec)
lr = {**tassi, "unigram_teste": tassi["unigram"], "fatt_lemma": tassi["fatt"], "bpe_morf": 6e-4}
ORDINE = ("bpe", "unigram", "bpe_morf", "unigram_teste", "fatt_lemma", "fatt")


def esecuzioni(v, tasso):
    return [d for d in sorted(E.glob(f"{v}-s*-lr{tasso:g}")) if (d / "stsb.json").exists()]


def media(xs):
    return f"{mean(xs):6.2f}" + (f" ±{stdev(xs):.2f}" if len(xs) > 1 else "      ")


def tabella(titolo, lr_di):
    print(titolo)
    print(f"{'variante':14} {'tasso':>7} {'semi':>4} {'STS-B test':>14} {'dev':>6} {'MRR@10':>14}   test per seme")
    m = {}
    for v in ORDINE:
        ds = esecuzioni(v, lr_di[v])
        if not ds:
            continue
        s = [json.loads((d / "stsb.json").read_text()) for d in ds]
        t = [x["dopo"]["test"] for x in s]
        mr = [json.loads((d / "mmarcodev.json").read_text())["mrr10"] for d in ds if (d / "mmarcodev.json").exists()]
        m[v] = (len(t), mean(t))
        print(f"{v:14} {lr_di[v]:>7g} {len(t):>4} {media(t):>14} {mean(x['dopo']['dev'] for x in s):6.2f} "
              f"{media(mr) if mr else '-':>14}   {', '.join(f'{y:.2f}' for y in t)}")
    return m


m = tabella("T3a (tasso migliore; ablazioni al tasso della madre)", lr)
print()
m2 = tabella("Riferimento T2 (6e-4)", dict.fromkeys(ORDINE, 6e-4))

print()
servono = ("bpe", "unigram", "unigram_teste", "fatt_lemma", "fatt")
mancano = [v for v in servono if m.get(v, (0,))[0] < 3]
if mancano:
    print(f"Criterio A: servono 3 semi; mancano ancora per {', '.join(mancano)}.")
else:
    t = {v: m[v][1] for v in servono}
    migliore = max(("bpe", "unigram"), key=t.get)
    a1 = t["fatt"] - t["unigram_teste"] >= 1
    a2 = t["fatt_lemma"] - t[migliore] >= 1
    div = [p.parent.name for v in servono for p in E.glob(f"{v}-s*-lr{lr[v]:g}/log.jsonl") if "divergenza" in p.read_text()]
    print(f"A1 fatt {t['fatt']:.2f} - unigram_teste {t['unigram_teste']:.2f} = {t['fatt'] - t['unigram_teste']:+.2f} "
          f"(soglia +1): {'vera' if a1 else 'falsa'}")
    print(f"A2 fatt_lemma {t['fatt_lemma']:.2f} - {migliore} {t[migliore]:.2f} = {t['fatt_lemma'] - t[migliore]:+.2f} "
          f"(soglia +1): {'vera' if a2 else 'falsa'}")
    print(f"Divergenze: {div or 'nessuna'}")
    if a1 and a2:
        print("Esito: entrambe vere -> il vantaggio è dell'ingresso a lemmi in sé; T3b con fatt e fatt_lemma.")
    elif a1:
        print("Esito: solo la prima -> serve la grammatica nell'ingresso; T3b, e nel paper la dipendenza dall'analizzatore.")
    else:
        print("Esito: la prima è falsa -> la grammatica come obiettivo basta; la proposta non è necessaria in questa forma.")
    # last clause of the criterion: the rate change changes the best between BPE and Unigram
    if all(m2.get(v, (0,))[0] == 3 for v in ("bpe", "unigram")):
        prima = max(("bpe", "unigram"), key=lambda v: m2[v][1])
        if prima != migliore and t["fatt"] - t[migliore] < 1:
            print(f"Attenzione: il tasso cambia il migliore ({prima} -> {migliore}) e fatt non lo supera più di 1 punto: "
                  "esito principale, il vantaggio di T2 era dovuto al tasso.")
    print(f"Informativo: fatt - {migliore} = {t['fatt'] - t[migliore]:+.2f}")
