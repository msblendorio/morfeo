"""WiC-ITA (EVALITA 2023, Cassotti et al.), binary subtask: secondary measure of T3c, exploratory on T2 and T3a.
Evaluation only (decided on 29 Dec 2026): data from github.com/wic-ita/data, not redistributed.

Target word vector: mean of the last-layer states over the word's units (space-separated word; in the data
the target is always a whole word). Similarity: cosine. Threshold: the one with the highest accuracy on the
dev split (500 pairs). Accuracy is reported on the test split (500 pairs, labels from gold_truth).
The e5 token models receive the prefix "query: ", as for STS-B.

Usage, from research/:
  python3 t3/wic.py prepara        # writes t2/dati/corpus_wic.jsonl and t2/dati/emb/wic.json; then the analysis:
  fase0/.venv/bin/python t2/analizza_corpus.py --parte wic
  fase0/.venv/bin/python t3/wic.py t2/esecuzioni/fatt-s0-lr0.0006 [...] t3/esecuzioni/efatt-s0 eorig eridotto
Writes wic.json in each run's folder (eorig/eridotto: t3/esecuzioni/eorig, t3/esecuzioni/eridotto).
"""
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent
ORIGINALE = R / "t2" / "dati" / "wic_originale"


def soglia_e_accuratezza(sim_dev, y_dev, sim_test, y_test):
    s, y = np.asarray(sim_dev), np.asarray(y_dev)
    cand = np.r_[-np.inf, (np.sort(s)[1:] + np.sort(s)[:-1]) / 2, np.inf]
    acc = [((s > c) == y).mean() for c in cand]
    c = cand[int(np.argmax(acc))]
    return float(c), 100 * max(acc), 100 * float(((np.asarray(sim_test) > c) == np.asarray(y_test)).mean())


def prepara():
    gold = {x["id"]: x["label"] for x in map(json.loads, open(ORIGINALE / "test_gold.jsonl"))}
    coppie, righe = [], []
    for parte in ("dev", "test"):
        for n, x in enumerate(map(json.loads, open(ORIGINALE / f"{parte}.jsonl"))):
            c = {"parte": parte, "id": x["id"], "etichetta": x["label"] if parte == "dev" else gold[x["id"]]}
            for k, lato in (("1", "a"), ("2", "b")):
                s, a = x["sentence" + k], x["start" + k]
                i = f"w{parte}{n}{lato}"
                righe.append({"id": i, "text": s})
                c[lato], c["parola_" + lato], c["span_" + lato] = i, len(s[:a].split()), [a, x["end" + k]]
            coppie.append(c)
    with open(R / "t2" / "dati" / "corpus_wic.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in righe)
    (R / "t2" / "dati" / "emb" / "wic.json").write_text(json.dumps(coppie, ensure_ascii=False))
    print(len(coppie), "coppie,", len(righe), "frasi")


def misura(cartelle, file="wic.json", parola_di=None):
    """parola_di(testo, inizio): index of the target word for an encoder that changes the text (e.g. the v2 repair)."""
    import torch
    sys.path.insert(0, str(R / "t2")); sys.path.insert(0, str(R / "t3"))
    from addestra import BASE, al_dispositivo, prepara_variante
    from embedding import codifica, lotto
    import t3c
    DEV = t3c.DEV
    coppie = json.loads((R / "t2" / "dati" / "emb" / "wic.json").read_text())
    testi = {r["id"]: r["text"] for r in map(json.loads, open(R / "t2" / "dati" / "corpus_wic.jsonl", encoding="utf-8"))}
    cache = {}
    if parola_di:
        for c in coppie:
            for lato in ("a", "b"):
                c["parola_" + lato] = parola_di(testi[c[lato]], c["span_" + lato][0])

    def enc_di(v):  # encoding of the analyzed texts, once per variant
        if v not in cache:
            cache[v] = codifica(v, ["wic"])
        return cache[v]

    for cartella in map(Path, cartelle):
        nome = cartella.name
        if nome in ("eorig", "eridotto"):
            m, tipo = t3c.EToken({"eorig": t3c.ORIG, "eridotto": t3c.RIDOTTO}[nome]), "token"
        elif nome.startswith("eridotto-s"):  # E-ridotto after phase 2
            m, tipo = t3c.EToken(t3c.RIDOTTO), "token"
            m.load_state_dict(torch.load(cartella / "emb.pt", map_location="cpu", weights_only=True))
        elif nome.startswith("efatt"):
            m = t3c.EFatt("_lemma" in nome); tipo, v = "fatt", "fatt"
            m.load_state_dict(torch.load(cartella / "emb.pt", map_location="cpu", weights_only=True))
        else:
            v = json.loads((cartella / "info.json").read_text())["variante"]
            m, _, _ = prepara_variante(v); tipo = "t2"
            m.load_state_dict(torch.load(cartella / "emb.pt", map_location="cpu", weights_only=True))
        if tipo != "token":
            enc, tab = enc_di(BASE.get(v, v))
            if BASE.get(v, v) == "fatt":
                m.ingresso.oov_ngrammi = torch.as_tensor(tab, dtype=torch.long)
        m.to(DEV).eval()

        def vettore(i, parola, span):
            """Last-layer states over the units of the target word, averaged."""
            if tipo == "token":
                pre = "query: "
                e = m.tok(pre + testi[i], return_offsets_mapping=True, truncation=True, max_length=512, return_tensors="pt")
                off = e.pop("offset_mapping")[0].tolist()
                e.pop("token_type_ids", None)
                h, _ = m.stati({k: x.to(DEV) for k, x in e.items()})
                a, b = span[0] + len(pre), span[1] + len(pre)
                sel = [j for j, (x, y) in enumerate(off) if y > x and x < b and y > a]
            else:
                e = enc[i]
                b_ = al_dispositivo(lotto([e], v), DEV)
                if tipo == "fatt":
                    h, _ = m.stati(b_)
                elif BASE.get(v, v) == "fatt":
                    h = m.codifica(b_)
                else:
                    h = m.bert(input_ids=b_["input_ids"], attention_mask=b_["attention_mask"]).last_hidden_state
                sel = [j + 1 for j, p in enumerate(e["parola"][:254]) if p == parola]  # +1: [CLS]
            assert sel, f"bersaglio non trovato: {i}"
            return h[0, sel].float().mean(0)

        sim = {"dev": [], "test": []}; y = {"dev": [], "test": []}
        with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16):
            for c in coppie:
                va, vb = vettore(c["a"], c["parola_a"], c["span_a"]), vettore(c["b"], c["parola_b"], c["span_b"])
                sim[c["parte"]].append(float(torch.nn.functional.cosine_similarity(va, vb, dim=0)))
                y[c["parte"]].append(c["etichetta"])
        soglia, acc_dev, acc_test = soglia_e_accuratezza(sim["dev"], y["dev"], sim["test"], y["test"])
        r = {"soglia": soglia, "accuratezza_dev": acc_dev, "accuratezza_test": acc_test}
        uscita = cartella if cartella.exists() else R / "t3" / "esecuzioni" / nome
        uscita.mkdir(parents=True, exist_ok=True)
        (uscita / file).write_text(json.dumps(r, indent=2))
        print(nome, r, flush=True)


if __name__ == "__main__":
    c, acc_d, acc_t = soglia_e_accuratezza([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1], [0.15, 0.85], [0, 1])
    assert acc_d == 100 and acc_t == 100 and 0.2 < c < 0.8
    if sys.argv[1:] == ["prepara"]:
        prepara()
    else:
        misura(sys.argv[1:])
