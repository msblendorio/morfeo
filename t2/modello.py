"""T2: the models. The body is the same BERT for all variants; only the input changes (protocollo.md)."""
import torch
from torch import nn
from transformers import BertConfig, BertForMaskedLM, BertModel

CORPO = dict(hidden_size=512, num_hidden_layers=8, num_attention_heads=8, intermediate_size=2048,
             max_position_embeddings=258, type_vocab_size=1)


def modello_subword(n_voci=32_000):
    return BertForMaskedLM(BertConfig(vocab_size=n_voci, **CORPO))


class IngressoFattorizzato(nn.Module):
    """Word vector = root + part of speech + sum of features + capitalisation.
    Root: the lemma vector or, for out-of-vocabulary lemmas, the mean of its n-gram vectors."""

    def __init__(self, n_lemmi, n_hash, n_upos, n_tratti, d, oov_ngrammi):
        super().__init__()
        self.lemma = nn.Embedding(n_lemmi, d)
        self.hash = nn.Embedding(n_hash + 1, d, padding_idx=n_hash)  # last row = empty
        self.upos = nn.Embedding(n_upos, d)
        self.tratti = nn.Embedding(n_tratti + 1, d, padding_idx=0)
        self.maiuscole = nn.Embedding(4, d)
        self.maschera = nn.Parameter(torch.zeros(d))
        self.register_buffer("oov_ngrammi", torch.as_tensor(oov_ngrammi, dtype=torch.long), persistent=False)
        self.n_hash = n_hash

    def forward(self, lemma, oov, upos, tratti, maiuscole, mascherato):
        radice = self.lemma(lemma)
        fuori = oov >= 0
        if fuori.any():
            ng = self.oov_ngrammi[oov[fuori]]                     # (n, K)
            validi = (ng != self.n_hash).sum(-1, keepdim=True).clamp(min=1)
            radice = radice.clone()
            radice[fuori] = self.hash(ng).sum(1) / validi
        x = radice + self.upos(upos) + self.tratti(tratti).sum(-2) + self.maiuscole(maiuscole)
        return torch.where(mascherato.unsqueeze(-1), self.maschera.to(x.dtype), x)


class ModelloFattorizzato(nn.Module):
    """BERT with factored input. Heads: lemma (tied to the lemma vectors), part of speech, one
    classifier per feature type (values + 'absent')."""

    def __init__(self, n_lemmi, n_hash, n_upos, n_tratti, tipi_tratti, oov_ngrammi):
        super().__init__()
        cfg = BertConfig(vocab_size=1, **CORPO)  # BERT's vocabulary is not used: the input already arrives as vectors
        self.bert = BertModel(cfg, add_pooling_layer=False)
        d = cfg.hidden_size
        self.ingresso = IngressoFattorizzato(n_lemmi, n_hash, n_upos, n_tratti, d, oov_ngrammi)
        self.trasforma = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.LayerNorm(d, eps=cfg.layer_norm_eps))
        self.bias_lemma = nn.Parameter(torch.zeros(n_lemmi))
        self.testa_upos = nn.Linear(d, n_upos)
        self.dim_tipi = tipi_tratti                      # number of classes per type (values + absent)
        self.testa_tratti = nn.Linear(d, sum(tipi_tratti))
        # Same initialisation as BERT (normal 0.02, zero padding) for the new modules too: otherwise the vectors
        # would start with deviation 1 and the variant would be disadvantaged from the start.
        for m in (self.ingresso, self.trasforma, self.testa_upos, self.testa_tratti):
            m.apply(self.bert._init_weights)

    def codifica(self, b):
        x = self.ingresso(b["lemma"], b["oov"], b["upos"], b["tratti"], b["maiuscole"], b["mascherato"])
        return self.bert(inputs_embeds=x, attention_mask=b["attenzione"]).last_hidden_state

    def forward(self, b):
        h = self.codifica(b)
        sel = b["etichetta_lemma"] >= 0
        if not sel.any():
            return h.sum() * 0
        z = self.trasforma(h[sel])
        ce = nn.functional.cross_entropy
        perdita = ce(z @ self.ingresso.lemma.weight.T + self.bias_lemma, b["etichetta_lemma"][sel])
        perdita = perdita + ce(self.testa_upos(z), b["etichetta_upos"][sel])
        logit_tratti = self.testa_tratti(z).split(self.dim_tipi, dim=-1)
        et = b["etichetta_tratti"][sel]
        perdita = perdita + sum(ce(lg, et[:, i]) for i, lg in enumerate(logit_tratti)) / len(logit_tratti)
        return perdita


class ModelloSubwordTeste(BertForMaskedLM):
    """T3a, Unigram + heads: token-based BERT plus the factored variant's part-of-speech and feature heads,
    applied to the first token of each masked word."""

    def __init__(self, n_voci, n_upos, tipi_tratti):
        super().__init__(BertConfig(vocab_size=n_voci, **CORPO))
        d = self.config.hidden_size
        self.trasforma = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.LayerNorm(d, eps=self.config.layer_norm_eps))
        self.testa_upos = nn.Linear(d, n_upos)
        self.dim_tipi = tipi_tratti
        self.testa_tratti = nn.Linear(d, sum(tipi_tratti))
        for m in (self.trasforma, self.testa_upos, self.testa_tratti):
            m.apply(self._init_weights)

    def perdita_grammatica(self, h, et_upos, et_tratti):
        sel = et_upos >= 0
        z = self.trasforma(h[sel])
        ce = nn.functional.cross_entropy
        lg = self.testa_tratti(z).split(self.dim_tipi, dim=-1)
        et = et_tratti[sel]
        return ce(self.testa_upos(z), et_upos[sel]) + sum(ce(x, et[:, i]) for i, x in enumerate(lg)) / len(lg)


def conta_parametri(m):
    return sum(p.numel() for p in m.parameters())
