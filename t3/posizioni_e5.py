"""multilingual-e5-small tokens per word on the T2 validation corpus, to compare with the MORFEO positions.
Writes t3/risultati-posizioni-e5.json. Usage, from research/: fase0/.venv/bin/python t3/posizioni_e5.py"""
import json
from pathlib import Path

from transformers import AutoTokenizer

R = Path(__file__).resolve().parent.parent
tok = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-small")
testi = [json.loads(x)["text"] for x in open(R / "t2/dati/corpus_val.jsonl")]
out = {"parole": sum(len(t.split()) for t in testi),
       "token_e5": sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t in testi)}
(R / "t3/risultati-posizioni-e5.json").write_text(json.dumps(out, indent=2))
print(out)
