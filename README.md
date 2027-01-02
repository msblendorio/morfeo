# MORFEO

![Pencil sketch of Houdon's Morpheus asleep; beside it, MORFEO turns the word mangiavano into one position, the sum of lemma mangiare, VERB, its features and capitalisation, and splits darglielo into dar + glie + lo](docs/morfeo.png)

**MORphological FEatures, One word per position**: an input for Italian text encoders that replaces the subword tokenizer.

A morphological analyzer splits text into syntactic words (clitic pronouns are separated from their verbs), and each word takes one position. Its vector is the sum of a lemma embedding and embeddings for part of speech, morphological features and capitalisation. The vocabulary lists these ingredients (about 32,000 entries), not fragments of text.

This repository contains the research code of the paper *MORFEO: Replacing the Tokenizer for Italian Text Embeddings* (Michele Sblendorio, 2027; [doi:10.5281/zenodo.25893599](https://doi.org/10.5281/zenodo.25893599)), published as it was used for the experiments. File, function and variable names are in Italian; comments and docstrings are in English.

## Layout

Each step has a protocol (`protocollo*.md`), written and approved before its results, with any deviation recorded at the end with date and reason. The protocols are in Italian, the authoritative version; an English translation sits next to each (`protocol*.en.md`).

| Folder | Step | Paper section |
| --- | --- | --- |
| `t0/` | How subword tokenizers segment Italian words, against SIGMORPHON 2022 morpheme boundaries | 3 |
| `t1/` | Choice of the analyzer (Stanza, spaCy) on UD treebanks, and the Morph-it!-based clitic splitter (`clitici.py`, `analizzatore.py`) | 4.1 |
| `t2/` | Corpus, factored encoding (`prepara.py`), BERT encoders with four inputs (`modello.py`, `addestra.py`), contrastive fine-tuning and STS-B (`embedding.py`) | 4.2, 5 |
| `t3/` | Controls (T3a), transfer to multilingual E5 small (`t3c.py`), compiled MORFEO (`t3d.py`, revised tables in `morfeo_v2.py` and `morfeo_v3.py`), Italian WiC (`wic.py`) | 6–8 |
| `fase0/` | Diagnostic triplets and their evaluation (`valuta.py`) | Appendix A |
| `lessico/` | Coverage of Morph-it! on Italian Wikipedia | – |
| `morfeo-rs/` | Compiled encoder in Rust with Python bindings (package `morfeo`, `pip install morfeo`), identical outputs to `t3/morfeo_v3.py`; the v2 checks (`verifica_rust.py`, `velocita_v2.py`) need commit `a1ccbc5` | 8 |
| `paper/` | Generators of every number and table of the paper from the result files | – |

Result files of each step (`risultati*`, `t2/esecuzioni/*/*.json`, `t3/esecuzioni/*/*.json`) are included. `python3 paper/genera_tokenizzatore.py` reads them to regenerate the numbers of the paper; the cost and vocabulary figures also need the encoded data produced by `t2/prepara.py`. Corpora, intermediate data and the weights of the experiments are not included. The released model, MORFEO-e5-small-ita, and the compiled table (`morfeo-v3.json`) are on Hugging Face: https://huggingface.co/msblend/morfeo-e5-small-ita.

## Requirements

Python 3 with the packages in `requirements.txt` (the versions used for the paper), plus the Italian Stanza models (`combined` package) and, for `t1/`, spaCy `it_core_news_lg`.

## Data

The data are not redistributed here. Download them from their sources, under their own licences:

| Resource | Used in | Licence |
| --- | --- | --- |
| Italian Wikipedia, dump 2023-11-01 (`wikimedia/wikipedia`, Hugging Face) | T0, T2 | CC BY-SA 4.0 / GFDL |
| SIGMORPHON 2022 morpheme segmentation, Italian | T0 | see source |
| UD Italian ISDT, VIT, PoSTWITA | T1 | CC BY-NC-SA (VIT, PoSTWITA); see each treebank |
| Morph-it! (University of Bologna) | T1 | LGPL / CC BY-SA |
| mMARCO, Italian | T2, T3 | MS MARCO terms of use |
| STS-B multilingual, Italian (`stsb_multi_mt`) | T2, T3 | see source |
| WiC-ITA (EVALITA 2023, github.com/wic-ita/data) | T3 | no explicit licence: evaluation only, not redistributed |

## Licence

Code: Apache License 2.0 (`LICENSE`, `NOTICE`).

The header image is a pencil-sketch rendering of a photograph of Jean-Antoine Houdon's *Morphée* (1777, Musée du Louvre) by Shonagon, released under CC0 on Wikimedia Commons.

## Citation

If you use this code, please cite the paper (see also `CITATION.cff`):

```bibtex
@misc{sblendorio2027morfeo,
  title     = {MORFEO: Replacing the Tokenizer for Italian Text Embeddings},
  author    = {Sblendorio, Michele},
  year      = {2027},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25893599},
  url       = {https://doi.org/10.5281/zenodo.25893599}
}
```

## Use of generative AI

A large language model (Claude, Anthropic) wrote the experiment code under the direction of the author, who chose the research direction and approved every protocol before its results.
