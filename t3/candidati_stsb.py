"""Existing embedding models on Italian STS-B (same pairs as T2), to choose the base for transferring the
factorized input. Exploratory, on the CPU. Usage, from research/: fase0/.venv/bin/python t3/candidati_stsb.py
Writes t3/risultati-candidati.json; models that cannot be loaded without remote code are skipped."""
import json
import time
from pathlib import Path

import torch
from scipy.stats import spearmanr
from sentence_transformers import SentenceTransformer

R = Path(__file__).parent.parent
# (model, prefix): e5 wants "query: " also for symmetric similarity
CANDIDATI = [
    ("nickprock/Italian-ModernBERT-base-embed-mmarco-mnrl", ""),
    ("nickprock/mmarco-bert-base-italian-uncased", ""),
    ("nickprock/sentence-bert-base-italian-xxl-uncased", ""),  # trained on stsb_multi_mt: contaminated
    ("nickprock/zagreus-0.4B-ita-embeddings", ""),
    ("alphaedge-ai/granite-embedding-107m-ita-32768", ""),
    ("ibm-granite/granite-embedding-97m-multilingual-r2", ""),
    ("intfloat/multilingual-e5-small", "query: "),
    ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", ""),
    ("ibm-granite/granite-embedding-107m-multilingual", ""),  # original of the alphaedge-ai trimmed model
    ("alphaedge-ai/multilingual-e5-small-ita-32768", "query: "),  # e5-small trimmed to Italian
]


def main():
    torch.set_num_threads(4)  # ponytail: CPU shared with the ongoing training
    testi = {r["id"]: r["text"] for r in map(json.loads, open(R / "t2/dati/corpus_stsb.jsonl"))}
    coppie = [json.loads(x) for x in open(R / "t2/dati/emb/coppie_stsb.jsonl")]
    uscita = R / "t3/risultati-candidati.json"
    ris = json.loads(uscita.read_text()) if uscita.exists() else {}
    for nome, pre in CANDIDATI:
        if nome in ris:
            continue
        t0 = time.time()
        try:
            m = SentenceTransformer(nome, device="cpu", trust_remote_code=False)
        except Exception as e:  # noqa: BLE001
            print(nome, "saltato:", str(e)[:200], flush=True)
            ris[nome] = {"errore": str(e)[:300]}
            continue
        out = {"parametri": sum(p.numel() for p in m.parameters())}
        for parte in ("dev", "test"):
            cc = [c for c in coppie if c["parte"] == parte]
            a = m.encode([pre + testi[c["a"]] for c in cc], batch_size=64, normalize_embeddings=True, convert_to_tensor=True)
            b = m.encode([pre + testi[c["b"]] for c in cc], batch_size=64, normalize_embeddings=True, convert_to_tensor=True)
            out[parte] = 100 * spearmanr((a * b).sum(-1).tolist(), [c["punteggio"] for c in cc]).statistic
        out["secondi"] = round(time.time() - t0)
        ris[nome] = out
        print(nome, out, flush=True)
        uscita.write_text(json.dumps(ris, indent=2))
        del m


if __name__ == "__main__":
    main()
