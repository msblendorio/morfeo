"""Speed of the T2 statistical tokenizers (BPE, Unigram) on the validation corpus, single process and single
thread, to compare with the analyser's words per second (t1/risultati/riepilogo.csv). Writes t2/risultati-velocita.json.
Usage, from research/: RAYON_NUM_THREADS=1 fase0/.venv/bin/python t2/velocita.py"""
import json
import time
from pathlib import Path

from tokenizers import Tokenizer

QUI = Path(__file__).parent
testi = [json.loads(x)["text"] for x in open(QUI / "dati/corpus_val.jsonl")]
parole = sum(len(t.split()) for t in testi)
out = {"parole": parole}
for v in ("bpe", "unigram"):
    tok = Tokenizer.from_file(str(QUI / f"dati/enc/{v}.json"))
    t0 = time.perf_counter()
    for t in testi:
        tok.encode(t)
    out[v] = parole / (time.perf_counter() - t0)
(QUI / "risultati-velocita.json").write_text(json.dumps(out, indent=2))
print(out)
