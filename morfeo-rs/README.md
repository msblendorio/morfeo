# morfeo

**MORFEO** (MORphological FEatures, One word per position) replaces the subword tokenizer of Italian text encoders. Instead of cutting words into fragments chosen by frequency, it gives each syntactic word one position, described by its lemma, part of speech, morphological features and capitalisation. Clitic pronouns are separated from their verbs: *inviarglieli* → *inviar* + *glie* + *li*.

This package is the encoder: Italian text in, input ids out. It is written in Rust and needs no morphological analyzer, only a precompiled table.

## Install

```sh
pip install morfeo huggingface_hub
```

## Use

```python
from huggingface_hub import hf_hub_download
from morfeo import Morfeo

m = Morfeo(hf_hub_download("msblend/morfeo-e5-small-ita", "morfeo-v3.json"))  # table, about 170 MB

for token, start, end, words in m.token("Dobbiamo inviarglieli perché lo stato li ha richiesti."):
    for form, lemma, upos, features in words:
        print(form, lemma, upos, features)

x = m.codifica("Lo stato dice che è stato un errore.")
# x["lemma"], x["upos"], x["tratti"] (10 features per position), x["maiuscole"] (capitalisation), x["parola"] (word index)
# x["oov"]: -1, or the row of m.tabella_oov() with the character n-grams of a lemma outside the vocabulary
```

Out-of-vocabulary lemmas accumulate across calls; `m.azzera_oov()` starts a new batch. Method names are in Italian, as in the research code: *codifica* = encode, *tratti* = features, *maiuscole* = capitals, *parola* = word, *azzera* = reset.

For sentence embeddings, use the model [MORFEO-e5-small-ita](https://huggingface.co/msblend/morfeo-e5-small-ita), which reads this input.

## What to expect

- In small encoders trained from scratch under equal conditions, this input gives better Italian sentence embeddings than BPE and Unigram, by about 2 points on STS-B. The gain comes from using the lemma as the unit of input.
- Grafted onto multilingual-e5-small, it matches the original model on sentence similarity, but is weaker for search.
- The ids only make sense for a model trained on this input: it is not a drop-in tokenizer for existing models.
- The table approximates the Stanza analyzer. Ambiguous words are resolved from the adjacent words only, so some remain wrong.

Method, experiments and limits: [github.com/msblendorio/morfeo](https://github.com/msblendorio/morfeo).

## Licence

Code: Apache License 2.0. The table is distributed with the model under CC BY-SA 4.0.
