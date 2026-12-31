"""T2: analyses the corpus with the T1 analyser (Stanza + clitic splitter), in blocks.

Each block of articles is saved in its own file; if the process is interrupted, relaunching it resumes
from the missing blocks. Usage, from research/ (under caffeinate if it takes hours):
  caffeinate -i fase0/.venv/bin/python t2/analizza_corpus.py --parte train [--lavoratore 0 --lavoratori 1]
"""
import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path

QUI = Path(__file__).parent
sys.path.insert(0, str(QUI.parent / "t1"))
ARTICOLI_PER_BLOCCO = 200


def blocchi(parte):
    righe = open(QUI / "dati" / f"corpus_{parte}.jsonl", encoding="utf-8").readlines()
    return [righe[i:i + ARTICOLI_PER_BLOCCO] for i in range(0, len(righe), ARTICOLI_PER_BLOCCO)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parte", choices=["train", "val", "mmarco", "stsb", "terzine", "ud", "mmarcodev", "wic"], required=True)
    ap.add_argument("--lavoratore", type=int, default=0)
    ap.add_argument("--lavoratori", type=int, default=1)
    ap.add_argument("--device", default="cpu", help="cpu (predefinito, più veloce qui) o mps")
    ap.add_argument("--thread", type=int, default=None, help="thread di torch per processo")
    ap.add_argument("--massimo", type=int, default=None, help="solo i primi N blocchi (per le prove)")
    a = ap.parse_args()
    import torch
    # oneDNN fails on Stanza's LSTMs with large batches ("could not create a primitive"); without it, the CPU
    # runs at ~1,800 words/s versus ~800 on the GPU (mps). Only here: T1 was measured with the default settings.
    torch.backends.mkldnn.enabled = False
    if a.thread:
        torch.set_num_threads(a.thread)
    import analizzatore
    analizza = analizzatore.crea(clitici=True, dividi_frasi=True, device=a.device, correzioni=True)  # v2, approved deviation
    cartella = QUI / "dati" / "analisi"
    cartella.mkdir(parents=True, exist_ok=True)
    tutti = blocchi(a.parte)[:a.massimo]
    miei = [b for b in range(len(tutti)) if b % a.lavoratori == a.lavoratore]
    da_fare = [b for b in miei if not (cartella / f"{a.parte}-{b:05d}.jsonl.gz").exists()]
    print(f"{a.parte}: {len(tutti)} blocchi, {len(miei)} di questo lavoratore, {len(da_fare)} da fare", flush=True)
    t0, parole = time.time(), 0
    for n, b in enumerate(da_fare, 1):
        articoli = [json.loads(r) for r in tutti[b]]
        analisi = analizza([x["text"] for x in articoli])
        finale = cartella / f"{a.parte}-{b:05d}.jsonl.gz"
        tmp = finale.with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            for x, frasi in zip(articoli, analisi):
                f.write(json.dumps({"id": x["id"], "frasi": frasi}, ensure_ascii=False) + "\n")
        os.replace(tmp, finale)  # the block exists only if it is complete
        parole += sum(len(x["text"].split()) for x in articoli)
        v = parole / (time.time() - t0)
        resto = (len(da_fare) - n) * parole / n / v / 3600
        print(f"blocco {b} fatto ({n}/{len(da_fare)}), {v:,.0f} parole/s, mancano circa {resto:.1f} ore", flush=True)


if __name__ == "__main__":
    main()
