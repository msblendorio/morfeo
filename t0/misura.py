"""T0: how well tokenizers split Italian words at morphological boundaries.

Rules in protocollo.md. Usage, from research/:
  fase0/.venv/bin/python t0/misura.py
"""
import csv

import random
import sys
from collections import defaultdict
from pathlib import Path

QUI = Path(__file__).parent
DATI = QUI / "dati"
RIS = QUI / "risultati"

HF = {
    "XLM-R (BGE-M3, mE5)": "BAAI/bge-m3",
    "IT-ModernBERT": "nickprock/Italian-ModernBERT-base-embed-mmarco-mnrl",
    "BERT italiano (dbmdz)": "dbmdz/bert-base-italian-xxl-cased",
    "Minerva-7B": "sapienzanlp/Minerva-7B-base-v1.0",
    "Qwen3-Embedding": "Qwen/Qwen3-Embedding-0.6B",
}
CATEGORIE = {"100": "flessione", "010": "derivazione", "110": "flessione+derivazione"}
VERBALIZZATORI = {"are", "ere", "ire"}
CLITICI = [["lo"], ["la"], ["li"], ["le"], ["ne"], ["mi"], ["ti"], ["si"], ["ci"], ["gli"],
           ["me", "lo"], ["te", "lo"], ["ce", "lo"], ["se", "ne"], ["glie", "lo"], ["glie", "ne"]]


def confini_sigmorphon(parola, seg):
    """Gold boundaries (positions) and affix spans, or None if they cannot be derived with certainty."""
    m = seg.split(" @@")
    i, j, sx, dx = 0, len(m), 0, len(parola)
    confini, affissi = set(), []
    while j - 1 > i and parola[sx:dx].endswith(m[j - 1]) and dx - len(m[j - 1]) > sx:
        affissi.append((dx - len(m[j - 1]), dx))
        dx -= len(m[j - 1]); j -= 1; confini.add(dx)
    while i < j - 1 and parola[sx:dx].startswith(m[i]) and sx + len(m[i]) < dx:
        affissi.append((sx, sx + len(m[i])))
        sx += len(m[i]); i += 1; confini.add(sx)
    centro = m[i:j]
    if any(x not in VERBALIZZATORI for x in centro[1:]):
        return None
    radice, canonica = parola[sx:dx], centro[0]
    comune = next((k for k, (a, b) in enumerate(zip(radice, canonica)) if a != b), min(len(radice), len(canonica)))
    if comune < max(1, len(canonica) - 3) or comune < len(radice) - 3:
        return None
    return (confini, affissi) if confini else None


def carica_sigmorphon():
    voci, scarti = [], 0
    for riga in csv.reader(open(DATI / "ita.word.test.gold.tsv", encoding="utf-8"), delimiter="\t"):
        parola, seg, cat = riga
        r = confini_sigmorphon(parola, seg)
        if r is None:
            scarti += 1
            continue
        voci.append((parola, *r, CATEGORIE.get(cat, "composti e altro")))
    return voci, scarti


def genera_clitici(n=2000):
    lemmi = set()
    for parola, seg, cat in csv.reader(open(DATI / "ita.word.test.gold.tsv", encoding="utf-8"), delimiter="\t"):
        v = seg.split(" @@")[0]
        if cat == "100" and v.isalpha() and len(v) >= 6 and v[-3:] in VERBALIZZATORI \
                and not v.endswith(("rre", "fare", "dire")):
            lemmi.add(v)
    voci = []
    for v in sorted(lemmi):
        basi = [v[:-1], v[:-3] + ("ando" if v.endswith("are") else "endo")]
        for base in basi:
            for gruppo in CLITICI:
                pos, confini, affissi = len(base), set(), []
                for c in gruppo:
                    confini.add(pos); affissi.append((pos, pos + len(c))); pos += len(c)
                voci.append((base + "".join(gruppo), confini, affissi, "clitici"))
    return random.Random(0).sample(voci, n)


def addestra_riferimenti():
    """BPE and Unigram with 32,000 entries on the same Italian Wikipedia sample."""
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers
    import pyarrow.parquet as pq
    uscite = {"BPE 32k (Wikipedia it)": DATI / "bpe32k.json", "Unigram 32k (Wikipedia it)": DATI / "unigram32k.json"}
    if all(p.exists() for p in uscite.values()):
        return {k: Tokenizer.from_file(str(p)) for k, p in uscite.items()}
    testi, tot = [], 0
    for t in pq.read_table(DATI / "wiki_it_08.parquet", columns=["text"]).column("text").to_pylist():
        testi.append(t); tot += len(t)
        if tot > 100_000_000:  # ponytail: 100M characters are enough for a 32k vocabulary
            break
    ris = {}
    for nome, p in uscite.items():
        if "BPE" in nome:
            tok = Tokenizer(models.BPE(unk_token="<unk>"))
            tr = trainers.BpeTrainer(vocab_size=32000, special_tokens=["<unk>"])
        else:
            tok = Tokenizer(models.Unigram())
            tr = trainers.UnigramTrainer(vocab_size=32000, special_tokens=["<unk>"], unk_token="<unk>")
        tok.normalizer = normalizers.NFC()
        tok.pre_tokenizer = pre_tokenizers.Metaspace()
        tok.train_from_iterator(testi, tr)
        tok.save(str(p))
        ris[nome] = tok
    return ris


def offset_fn(tok):
    if hasattr(tok, "encode_batch") and not hasattr(tok, "convert_tokens_to_ids"):
        return lambda testo: tok.encode(testo, add_special_tokens=False).offsets
    return lambda testo: tok(testo, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]


def tagli(offsets, L):
    """Number of tokens and internal boundaries, as word positions (the text is ' ' + word)."""
    dentro = [(s, e) for s, e in offsets if e > 1]
    confini = {s - 1 for s, e in dentro if 0 < s - 1 < L}
    return len(dentro), confini


def misura(nome, tok, voci):
    off = offset_fn(tok)
    acc = defaultdict(lambda: defaultdict(float))
    for parola, oro, affissi, cat in voci:
        L = len(parola)
        n, conf = tagli(off(" " + parola), L)
        for c in (cat, "TUTTE (SIGMORPHON)" if cat != "clitici" else None):
            if c is None:
                continue
            a = acc[c]
            a["parole"] += 1
            a["token"] += n
            a["oro"] += len(oro)
            a["presi"] += len(oro & conf)
            a["casuale"] += len(oro) * len(conf) / (L - 1)
            a["rispettate"] += oro <= conf
            a["violate"] += any(s < b < e for b in conf for s, e in affissi)
            a["intere"] += n == 1
    righe = []
    for c, a in acc.items():
        righe.append({
            "tokenizzatore": nome, "categoria": c, "parole": int(a["parole"]),
            "token_per_parola": a["token"] / a["parole"],
            "recall": a["presi"] / a["oro"], "recall_casuale": a["casuale"] / a["oro"],
            "rispettate": a["rispettate"] / a["parole"],
            "tagli_in_affisso": a["violate"] / a["parole"], "intere": a["intere"] / a["parole"],
        })
    return righe


def controlli():
    """Known examples: they fail if the boundary derivation changes."""
    assert confini_sigmorphon("elargiscono", "elargire @@ono") == ({8}, [(8, 11)])
    assert confini_sigmorphon("smonetate", "s @@moneta @@are @@ate") == ({1, 6}, [(6, 9), (0, 1)])
    assert confini_sigmorphon("ammazziate", "a @@mazza @@are @@iate") is None
    assert confini_sigmorphon("rassegnarsi", "rassegnare @@si") == ({9}, [(9, 11)])
    assert tagli([(0, 1), (1, 3), (3, 7)], 6) == (2, {2})  # a lone '▁' does not count


def main():
    controlli()
    voci, scarti = carica_sigmorphon()
    clitici = genera_clitici()
    print(f"SIGMORPHON: {len(voci)} parole tenute, {scarti} scartate. Clitici: {len(clitici)}.", file=sys.stderr)
    from transformers import AutoTokenizer
    toks = {k: AutoTokenizer.from_pretrained(v) for k, v in HF.items()}
    toks.update(addestra_riferimenti())
    righe = []
    for nome, tok in toks.items():
        righe += misura(nome, tok, voci + clitici)
    RIS.mkdir(exist_ok=True)
    with open(RIS / "riepilogo.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(righe[0]))
        w.writeheader(); w.writerows(righe)
    ordine = ["TUTTE (SIGMORPHON)", "flessione", "derivazione", "flessione+derivazione", "composti e altro", "clitici"]
    for c in ordine:
        sel = [r for r in righe if r["categoria"] == c]
        if not sel:
            continue
        print(f"\n== {c} (n={sel[0]['parole']}) ==")
        print(f"{'tokenizzatore':30} {'tok/par':>7} {'recall':>7} {'casuale':>7} {'diff':>6} {'rispett':>7} {'in affisso':>10} {'intere':>6}")
        for r in sel:
            print(f"{r['tokenizzatore']:30} {r['token_per_parola']:7.2f} {r['recall']:7.0%} {r['recall_casuale']:7.0%}"
                  f" {100*(r['recall']-r['recall_casuale']):+6.0f} {r['rispettate']:7.0%} {r['tagli_in_affisso']:10.0%} {r['intere']:6.0%}")


if __name__ == "__main__":
    main()
