"""T3a, all in sequence (t3/protocollo.md). Restartable: skips what is already done.

1. Learning rate: for BPE, Unigram and factorized (deviation of 28 Dec 2026) compare the validation loss at 2,000 steps of 1e-3 with that of 6e-4; if
   it improves, try 1.5e-3 and then 2e-3, as long as it improves and does not diverge.
2. Full trainings, 3 seeds: the ablations (unigram_teste at the unigram rate, fatt_lemma at the fatt rate) and
   the T2 variants whose best rate is not 6e-4. After each: embedding stage and STS-B.
3. MRR@10 on mMARCO dev for all T2 and T3a models, once the mMARCO dev analysis is complete.
Usage, from research/: nohup caffeinate -i fase0/.venv/bin/python t3/lancia_t3a.py >> t2/log/t3a.log 2>&1 &
"""
import json
import subprocess
import sys
import time
from pathlib import Path

R = Path(__file__).parent.parent
E = R / "t2" / "esecuzioni"
PY = str(R / "fase0" / ".venv" / "bin" / "python")
SALITA = [6e-4, 1e-3, 1.5e-3, 2e-3]


def esegui(*argomenti):
    print(time.strftime("%d/%m %H:%M"), " ".join(argomenti), flush=True)
    r = subprocess.run([PY, *argomenti], cwd=R)
    return r.returncode == 0


def nome(v, s, lr, prova=False):
    return E / (f"{v}-s{s}-lr{lr:g}" + ("-prova2000" if prova else ""))


def perdita_prova(v, lr):
    d = nome(v, 0, lr, True)
    if not (d / "log.jsonl").exists() or "divergenza" in (d / "log.jsonl").read_text():
        return None
    righe = [json.loads(x) for x in open(d / "log.jsonl") if '"perdita_convalida"' in x]
    fine = [x["perdita_convalida"] for x in righe if x["passo"] == 2000]
    return fine[-1] if fine else None


def tasso_migliore(v):
    migliore, l_m = SALITA[0], perdita_prova(v, SALITA[0])
    for lr in SALITA[1:]:
        if perdita_prova(v, lr) is None:
            esegui("t2/addestra.py", "--variante", v, "--seme", "0", "--lr", f"{lr:g}", "--passi", "2000")
        l = perdita_prova(v, lr)
        print(f"  {v}: lr {lr:g} -> {l} (migliore finora {migliore:g}: {l_m})", flush=True)
        if l is None or l >= l_m:
            break
        migliore, l_m = lr, l
    return migliore


def main():
    # Deviation of 28 Dec 2026 (decided to limit compute): rate increase and retraining only
    # for the variants that enter criterion A; the morphological BPE stays the T2 one at 6e-4.
    tassi = {v: tasso_migliore(v) for v in ("bpe", "unigram", "fatt")}
    (R / "t3" / "tassi.json").write_text(json.dumps(tassi, indent=2))
    print("tassi:", tassi, flush=True)
    da_fare = [("unigram_teste", tassi["unigram"]), ("fatt_lemma", tassi["fatt"])]
    da_fare += [(v, lr) for v, lr in tassi.items() if lr != 6e-4]
    for seme in range(3):
        for v, lr in da_fare:
            d = nome(v, seme, lr)
            if not (d / "finale.pt").exists():
                if not esegui("t2/addestra.py", "--variante", v, "--seme", str(seme), "--lr", f"{lr:g}"):
                    sys.exit(f"addestramento fallito: {d.name}")
            if not (d / "stsb.json").exists():
                if not esegui("t2/embedding.py", "--esecuzione", str(d)):
                    sys.exit(f"embedding fallito: {d.name}")
    while subprocess.run(["pgrep", "-f", "analizza_corpus.py --parte mmarcodev"], capture_output=True).returncode == 0:
        time.sleep(300)
    cartelle = [str(d) for d in sorted(E.iterdir()) if (d / "emb.pt").exists() and not (d / "mmarcodev.json").exists()]
    if cartelle and not esegui("t3/misura_mmarcodev.py", *cartelle):
        sys.exit("misura mMARCO dev fallita")
    print(time.strftime("%d/%m %H:%M"), "T3a finito", flush=True)


if __name__ == "__main__":
    main()
