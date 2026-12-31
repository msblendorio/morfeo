"""T3c, all in a row (t3/protocollo-t3c.md); restartable: skips the steps already done.
Waits for the end of T3a, then: phase 1 learning-rate trials, phase 1 with 3 seeds, phase 2 of E-fatt and E-ridotto with 3 seeds,
measures of E-orig and E-ridotto without training.
Usage, from research/: nohup caffeinate -i fase0/.venv/bin/python t3/lancia_t3c.py >> t3/log/t3c.log 2>&1 &
E-fatt-lemma (if criterion A requires it) is added by hand: fase1 --solo_lemma and fase2 --da ... for the 3 seeds.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

R = Path(__file__).resolve().parent.parent
E = R / "t3" / "esecuzioni"
PY = str(R / "fase0" / ".venv" / "bin" / "python")


def esegui(*argomenti):
    print(time.strftime("%d/%m %H:%M"), *argomenti, flush=True)
    return subprocess.run([PY, str(R / "t3" / "t3c.py"), *argomenti], cwd=R).returncode == 0 or sys.exit(f"fallito: {argomenti}")


def convalida(d, passo):
    righe = [json.loads(x) for x in open(d / "log.jsonl") if '"perdita_convalida"' in x]
    return next(r["perdita_convalida"] for r in righe if r["passo"] == passo)


def main():
    while "T3a finito" not in (R / "t2" / "log" / "t3a.log").read_text():
        time.sleep(600)
    prove = {}
    for lr in (1e-3, 3e-3, 1e-2):
        d = E / f"efatt-f1-s0-lr{lr:g}-prova1000"
        if not (d / "ultimo.pt").exists() or '"passo": 1000, "perdita_convalida"' not in (d / "log.jsonl").read_text():
            esegui("fase1", "--seme", "0", "--lr", f"{lr:g}", "--passi", "1000")
        prove[lr] = convalida(d, 1000)
    lr = min(prove, key=prove.get)
    print("prove del tasso:", prove, "-> scelto", lr, flush=True)
    for s in range(3):
        d = E / f"efatt-f1-s{s}-lr{lr:g}"
        if not (d / "stsb_f1.json").exists():
            esegui("fase1", "--seme", str(s), "--lr", f"{lr:g}")
        if not (E / f"efatt-s{s}" / "mmarcodev.json").exists():
            esegui("fase2", "--modello", "fatt", "--seme", str(s), "--da", str(d))
    for s in range(3):
        if not (E / f"eridotto-s{s}" / "mmarcodev.json").exists():
            esegui("fase2", "--modello", "ridotto", "--seme", str(s))
    for m in ("orig", "ridotto"):
        if not (E / f"e{m}" / "misure.json").exists():
            esegui("misura", "--modello", m)
    print(time.strftime("%d/%m %H:%M"), "T3c finito", flush=True)


if __name__ == "__main__":
    main()
