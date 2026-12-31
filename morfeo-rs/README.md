# morfeo (Rust, with Python bindings)

The compiled MORFEO encoder: Italian text in, factored input ids out (lemma, part of speech, features, capitalisation, word index), with no morphological analyzer at inference time. It reproduces exactly the Python reference (`t3/morfeo_v2.py` with `t2/prepara.py`): on every test text of the paper the outputs are identical, position by position (`t3/verifica_rust.py`, results in `t3/risultati-verifica-rust.json`).

## Build

```sh
pip install maturin
maturin build --release        # wheel in target/wheels/
pip install target/wheels/morfeo-*.whl
cargo test --release           # Rust self-check
```

The table (`morfeo-v2.json`) is exported from the Python table with `python t3/esporta_tabella.py`.

## Use from Python

```python
import morfeo
m = morfeo.Morfeo("morfeo-v2.json")
x = m.codifica("Lo stato dice che è stato un errore.")
# x["lemma"], x["upos"], x["tratti"] (10 per position), x["maiuscole"], x["parola"], x["oov"]
ngrams = m.tabella_oov()       # n-gram rows of the out-of-vocabulary lemmas seen so far (x["oov"] indexes them)
m.token("darglielo")           # analysis per token, in the Stanza format (text, start, end, words)
```

Out-of-vocabulary lemmas accumulate across calls, as in the reference; call `m.azzera_oov()` to start a new batch.

## Licence

Apache License 2.0.
