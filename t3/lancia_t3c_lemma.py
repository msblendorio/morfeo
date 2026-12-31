"""E-fatt-lemma of T3c (t3/protocollo-t3c.md: added if both conditions of criterion A hold in T3a,
outcome of 30 Dec 2026). Waits for "T3c finito" in t3/log/t3c.log, uses the phase 1 learning rate chosen for E-fatt, then phase 1
--solo_lemma and phase 2 for the 3 seeds. Restartable.
Usage, from research/: nohup caffeinate -i fase0/.venv/bin/python t3/lancia_t3c_lemma.py >> t3/log/t3c_lemma.log 2>&1 &"""
import re
import time

from lancia_t3c import E, esegui, R

LOG = R / "t3" / "log" / "t3c.log"


def main():
    while "T3c finito" not in LOG.read_text():
        time.sleep(600)
    lr = float(re.search(r"-> scelto ([\d.e-]+)", LOG.read_text()).group(1))
    print("tasso della fase 1 (come E-fatt):", lr, flush=True)
    for s in range(3):
        d = E / f"efatt_lemma-f1-s{s}-lr{lr:g}"
        if not (d / "stsb_f1.json").exists():
            esegui("fase1", "--seme", str(s), "--lr", f"{lr:g}", "--solo_lemma")
        if not (E / f"efatt_lemma-s{s}" / "mmarcodev.json").exists():
            esegui("fase2", "--modello", "fatt", "--seme", str(s), "--da", str(d))
    print(time.strftime("%d/%m %H:%M"), "E-fatt-lemma finito", flush=True)


if __name__ == "__main__":
    main()
