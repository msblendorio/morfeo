"""T3d: compiled MORFEO (t3/protocollo-compilato.md). The text analysis comes from the form -> analysis table
(t2/dati/enc/tabella_morfeo.pkl) instead of Stanza; model weights unchanged.

Usage, from research/:
  fase0/.venv/bin/python t3/t3d.py sviluppo                       # test on the T2 validation set + speed
  fase0/.venv/bin/python t3/t3d.py misura <cartelle MORFEO>       # T2/T3a (fatt, fatt_lemma) or T3c (efatt*)
Writes t3d.json (STS-B, MRR@10, coverage) and wic_compilato.json in each model's folder. The Stanza side is
the one already measured with the same weights (stsb.json "dopo", mmarcodev.json, wic.json).
"""
import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "t2")); sys.path.insert(0, str(R / "t3"))
import prepara as P  # noqa: E402
from tabella_stanza import PRE  # noqa: E402

T = pickle.load(open(P.ENC / "tabella_morfeo.pkl", "rb"))
VOC = pickle.load(open(P.ENC / "fatt_vocabolario.pkl", "rb"))
IDL = {l: i for i, l in enumerate(VOC["lemmi"])}
IDT = {f: i + 1 for i, f in enumerate(VOC["tratti"])}
IDU = {u: i for i, u in enumerate(VOC["upos"])}
COPERTURA = Counter()


def token_compilati(testo):
    """Tokens in the Stanza analysis format (text, start, end, words), with the words taken from the table."""
    out = []
    for m in PRE.finditer(testo):
        s = m.group()
        voce = T["tabella"].get(s)
        if voce is not None:
            COPERTURA["esatta"] += 1
        else:
            voce = T["minuscole"].get(s.lower())
            COPERTURA["minuscola" if voce is not None else "assente"] += 1
        if voce is None:
            ws = [(s, s.lower(), "_", "")]
        else:
            ws = [(f, l, u, t) for f, (l, u, t) in zip(*voce)]
        out.append((s, m.start(), m.end(), ws))
    return out


UNITA = {}  # form -> already encoded units: (lemma, lemma id, upos, features, capitalization)


def unita(s):
    u = UNITA.get(s)
    if u is None:
        u = []
        for forma, lemma, up, ft in token_compilati(s)[0][3]:
            l = (lemma or forma).lower()
            fs = [IDT.get(f, 0) for f in (ft.split("|") if ft else [])][:P.MAX_TRATTI]
            u.append((l, IDL.get(l, 1), IDU.get(up or "_", 0), fs + [0] * (P.MAX_TRATTI - len(fs)), P.maiuscole(forma)))
        UNITA[s] = u
    else:
        COPERTURA["esatta" if s in T["tabella"] else "minuscola" if s.lower() in T["minuscole"] else "assente"] += 1
    return u


def codifica_testo(testo, oov, ido):
    """Like prepara.codifica_fatt on the table's tokens, with the units of each form computed only once."""
    inizi = [m.start() for m in P.PAROLA.finditer(testo)]
    lem, oo, up, tr, mai, par = [], [], [], [], [], []
    iw = 0
    for m in PRE.finditer(testo):
        a0 = m.start()
        while iw + 1 < len(inizi) and inizi[iw + 1] <= a0:
            iw += 1
        for l, i, u, fs, mj in unita(m.group()):
            o = -1
            if i == 1:
                o = ido.get(l)
                if o is None:
                    o = ido[l] = len(oov); oov.append(P.ngrammi(l))
            lem.append(i); oo.append(o); up.append(u); tr.append(fs); mai.append(mj); par.append(iw)
    return {"lemma": np.array(lem), "oov": np.array(oo), "upos": np.array(up),
            "tratti": np.array(tr).reshape(-1, P.MAX_TRATTI), "maiuscole": np.array(mai), "parola": np.array(par)}


def codifica_lenta(testo, oov, ido):  # reference: prepara.codifica_fatt, for the check in sviluppo()
    gruppo = [(m.start(), m.end(), m.group()) for m in P.PAROLA.finditer(testo)]
    col = {k: [] for k in ("lemma", "oov", "upos", "tratti", "maiuscole", "parola")}
    P.codifica_fatt(gruppo, token_compilati(testo), IDL, IDT, IDU, oov, ido, col)
    return {k: np.array(v) for k, v in col.items()}


def codifica(variante, parti):
    """Same interface as t2/embedding.codifica, for the MORFEO variants: text id -> array, n-gram table."""
    oov, ido, out = [], {}, {}
    for p in parti:
        for r in open(P.DATI / f"corpus_{p}.jsonl", encoding="utf-8"):
            x = json.loads(r)
            out[x["id"]] = codifica_testo(x["text"], oov, ido)
    return out, P.tabella_oov(oov)


def copertura():
    n = sum(COPERTURA.values())
    r = {k: round(100 * v / n, 2) for k, v in COPERTURA.items()}
    COPERTURA.clear()
    return r


def sviluppo():
    """Test on the T2 validation set: same positions and same lemmas as the Stanza analysis? And speed."""
    import embedding
    stanza, _ = embedding.codifica("fatt", ["val"])
    comp, _ = codifica("fatt", ["val"])
    print("copertura sulla convalida:", copertura())
    import difflib
    uguali = tot = 0
    for i, e in stanza.items():  # Stanza positions recovered, after aligning the two lemma sequences
        sm = difflib.SequenceMatcher(None, list(e["lemma"]), list(comp[i]["lemma"]), autojunk=False)
        uguali += sum(x.size for x in sm.get_matching_blocks()); tot += len(e["lemma"])
    print(f"posizioni di Stanza ritrovate con lo stesso lemma: {100 * uguali / tot:.2f}% di {tot:,}")
    testi = [json.loads(x)["text"] for x in open(P.DATI / "corpus_val.jsonl", encoding="utf-8")]
    o1, d1, o2, d2 = [], {}, [], {}
    for t in testi[:300]:  # the fast encoder gives the same outputs as the reference
        a, b = codifica_testo(t, o1, d1), codifica_lenta(t, o2, d2)
        assert all(np.array_equal(a[k].reshape(-1), b[k].reshape(-1)) for k in a), "uscite diverse"
    assert o1 == o2
    UNITA.clear(); COPERTURA.clear()
    parole = sum(len(t.split()) for t in testi)
    vel = []
    for _ in range(2):  # first pass: empty form cache; second: forms already encoded (precompiled table)
        t0 = time.perf_counter(); oov, ido = [], {}
        for t in testi:
            codifica_testo(t, oov, ido)
        vel.append(parole / (time.perf_counter() - t0))
    rif = json.loads((R / "t2" / "risultati-velocita.json").read_text())
    r = {"parole_al_secondo_memoria_vuota": round(vel[0]), "parole_al_secondo_memoria_piena": round(vel[1]), "bpe": round(rif["bpe"]), "unigram": round(rif["unigram"])}
    print("velocità del codificatore completo (un processo):", r)
    (R / "t3" / "risultati-t3d-velocita.json").write_text(json.dumps(r, indent=2))


def misura(cartelle, cod=None, nome="t3d", con_wic=True):
    """cod: alternative encoder (e.g. morfeo_v2.codifica); nome: output files <nome>.json and wic_<nome>.json."""
    global codifica, copertura
    if cod is not None:
        codifica, copertura = cod, (lambda: {})
    import torch
    import embedding
    import misura_mmarcodev as M
    import t3c
    import wic
    from addestra import BASE, prepara_variante
    t3c.codifica_fatt = codifica  # T3c: E-fatt uses the compiled encoder
    dev = t3c.DEV
    coppie_s = [json.loads(r) for r in open(P.DATI / "emb" / "coppie_stsb.jsonl")]
    d = json.loads((P.DATI / "emb" / "mmarcodev.json").read_text())
    cand, ril = d["candidati"], d["rilevanti"]
    dom = sorted(cand, key=int); pas = sorted({p for ps in cand.values() for p in ps}, key=int)
    enc_s, tab_s = codifica("fatt", ["stsb"]); cop_s = copertura()
    enc_m, tab_m = codifica("fatt", ["mmarcodev"]); cop_m = copertura()
    for cartella in map(Path, cartelle):
        efatt = cartella.name.startswith("efatt")
        if efatt:
            m = t3c.EFatt("_lemma" in cartella.name)
            v = "fatt"
        else:
            v = json.loads((cartella / "info.json").read_text())["variante"]
            assert BASE.get(v, v) == "fatt", f"{cartella.name}: non è un modello MORFEO"
            m, _, _ = prepara_variante(v)
        m.load_state_dict(torch.load(cartella / "emb.pt", map_location="cpu", weights_only=True))
        m.ingresso.oov_ngrammi = torch.as_tensor(tab_s, dtype=torch.long)
        m.to(dev).eval()
        stsb = t3c.stsb(m, enc_s) if efatt else embedding.stsb(m, enc_s, coppie_s, v, dev)
        m.ingresso.oov_ngrammi = torch.as_tensor(tab_m, dtype=torch.long, device=dev)
        if efatt:
            enc_q = enc_m
            with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16):
                tutti = lambda ids: torch.cat([t3c.vettori(m, ids[i:i + t3c.CODIFICA], "", enc_q).cpu()
                                               for i in range(0, len(ids), t3c.CODIFICA)])
                vq = dict(zip(dom, tutti([f"d{q}" for q in dom]))); vp = dict(zip(pas, tutti([f"p{p}" for p in pas])))
        else:
            vq = dict(zip(dom, M.codifica_tutti(m, enc_m, [f"d{q}" for q in dom], v)))
            vp = dict(zip(pas, M.codifica_tutti(m, enc_m, [f"p{p}" for p in pas], v)))
        mrr = M.mrr10({q: [float(vq[q] @ vp[p]) for p in ps] for q, ps in cand.items()}, cand, ril)
        r = {"stsb": stsb, "mrr10": mrr, "copertura_stsb": cop_s, "copertura_mmarcodev": cop_m}
        (cartella / f"{nome}.json").write_text(json.dumps(r, indent=2))
        print(cartella.name, r, flush=True)
    if not con_wic:
        return
    embedding.codifica = codifica  # WiC: the function is imported at call time
    wic.misura(cartelle, "wic_compilato.json" if nome == "t3d" else f"wic_{nome}.json")


if __name__ == "__main__":
    {"sviluppo": sviluppo, "misura": lambda: misura(sys.argv[2:])}[sys.argv[1]]()
