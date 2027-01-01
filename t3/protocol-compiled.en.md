> English translation of `protocollo-compilato.md`. The Italian original, approved on 29 December 2026 before any result of this step, is the authoritative version and was not modified; this translation was made on 31 December 2026.

# T3d: compiled MORFEO (table instead of the analyser, at use time)

**Status: approved on 29 December 2026.** After approval it is not changed: deviations go at the end, with date and reason. T3a and T3c continue unchanged.

## Why

MORFEO uses Stanza and the clitic splitter at every use. It works, but it is hundreds of times slower than a statistical tokenizer (about 2,400 words/s). The idea of 29 Dec 2026 is to incorporate the analyser into MORFEO, "compiling" it into a form → analysis table.

**What we already know (exploratory measurement of 29 Dec, `t3/tabella_stanza.py`, numbers in `t3/risultati-tabella.json`).** On the T2 validation set the table covers 98.4% of tokens. It gives the same lemmas as Stanza in 97.3% of tokens and the same complete analysis in 93.5%. It runs at 2.5 million words/s. These numbers were seen before writing this protocol, and they only say that the **inputs** are similar. No embedding model has yet been measured with the table: that is the question of T3d.

**Question.** Does a MORFEO model trained with Stanza keep its quality if, at use time, the analysis comes from the table?

## What is done

No training: the already trained MORFEO models are re-measured, with the same weights (`emb.pt`), changing only where the analysis of the test texts comes from.

### The table (fixed now, not modified after approval)

- File: `t2/dati/enc/tabella_morfeo.pkl`, built on 29 Dec 2026 from the T2 **training** analysis (Wikipedia, 50M words). No test text enters its construction.
- For each form (Stanza token, exact text): the most frequent analysis, i.e. the split into words (clitics, articulated prepositions) with lemma, part of speech and features for each.

### The compiled encoder

1. **Pre-tokenization** with a regular expression (`t3/tabella_stanza.py`, `PRE`): numbers, words with a final apostrophe, hyphenated words, single punctuation marks. On the validation set it reproduces 97.4% of Stanza's tokens.
2. **Lookup** of the exact form; if missing, of the lowercase form.
3. **Absent form:** a single unit, lemma = lowercase form, which goes to the fallback n-grams like MORFEO's out-of-vocabulary lemmas. Part of speech `_`, no features.
4. Capitalisation, word membership (index of the space-separated word) and lemma vocabulary are those of MORFEO. Only the source of the analysis changes.

The encoder is first tested on development texts (T2 validation), not on the tests.

### Models

- **Decisive:**
  - E-fatt of T3c (3 seeds);
  - the MORFEO variant of T3a indicated by criterion A (factored or lemma-only factored, 3 seeds).
- **Reported:** all other MORFEO models of T2 and T3a, and E-fatt-lemma if T3c adds it.

### Measures

- **Decisive:** Italian STS-B, test, mean of 3 seeds, with Stanza and with the table on the same weights.
- **Secondary:**
  - MRR@10 on mMARCO dev, as in T3a;
  - WiC-ITA, evaluation only, as in T3c;
  - coverage of the table on each test (STS-B and mMARCO are outside the Wikipedia domain);
  - speed of the complete encoder (pre-tokenization, lookup, identifiers), one process, on the T2 validation set, compared with BPE and Unigram (`t2/risultati-velocita.json`).

## Criterion D (fixed beforehand)

For each of the two decisive models: difference between Stanza and table, mean of 3 seeds.

- **Equivalent:** on STS-B test the table loses at most 1 point, and on MRR@10 at most 1 point.
  → The paper presents compiled MORFEO as the version for use: no analyser at use time, the speed of a tokenizer. Title and abstract may say so. The model for use (MORFEO-e5-small) is distributed with the table.
- **Not equivalent:** it loses more than 1 point on STS-B or on MRR@10.
  → It is reported as such. MORFEO stays tied to the analyser and the table is a partial result. The remedies (ambiguity signal for ambiguous forms, training with the table) are future work, outside the first version.

Why 1 point: it is the threshold of T3a and T3c. Here the comparison is on the same weights, so the variation across seeds matters less; it is reported anyway.

If the two decisive models give different outcomes, both are reported and the version for use follows the outcome of E-fatt.

## Compute

A few minutes per model (encoding on the CPU, measures as in T3a and T3c). It is done as the models become ready, without stopping T3a and T3c.

## Declared risks

- It is agreement with Stanza, not with a hand-corrected analysis: the table inherits Stanza's errors.
- The table always chooses the most frequent analysis: it loses context on ambiguous forms (14% of tokens, complete analysis correct in 70.9% of those cases).
- The model was trained with Stanza and used with the table: any drop also measures this mismatch, not only the quality of the table.
- Domain: table built on Wikipedia. On different texts, such as emails, coverage will be lower and must be measured.
- Novelty: form → analysis tables have existed for a long time (Morph-it! itself is a lexicon of this kind). The contribution is not the table itself, but a factored input that replaces the tokenizer at the same speed. It must be written this way in the paper, citing the previous work.

## Deviations

- **31 Dec 2026, exploratory addition (does not change criterion D).** After the results of table v1 (drop in MRR@10 on the T3a models), it was decided to correct the pre-tokenizer and the homographs before publishing the model. Table v2 (`t3/morfeo_v2.py`): repair of mis-encoded characters, runs of identical symbols as a single unit, homographs with the previous/next token, table also including the analysis of the mMARCO training pairs. Developed only on development texts (T2 validation, first 100 blocks of mMARCO training held out from the table); tests measured only once (`t3/misura_v2.py`, file `v2.json`). Criterion D is computed on table v1 fixed here; v2 is reported as exploratory.

- **1 Jan 2027, second exploratory revision (does not change criterion D).** Written before the results on the models. An example sentence showed errors of v2: homographs decided by a single neighbouring token ("perché lo stato" → pronoun, "richiesti." → adjective) and unseen verbs with clitics left whole (`inviarglieli`). It was decided to correct them before publishing the paper. Table v3 (`t3/morfeo_v3.py`): for homographs, the frequency of the analyses of the form, the previous token and the next token are summed, with a back-off to the class of the neighbour for unseen pairs; unseen forms are split if they are a known truncated infinitive or gerund plus a known clitic group. Variant chosen among six on development data (agreement with Stanza as for v2, plus the development sets of UD ISDT and VIT, annotated by hand; `t3/risultati-taratura-v3.json`). The tests of the models had already been measured with v1 and v2: with v3 they are measured again only once (`t3/misura_v3.py`, file `v3.json`), and the paper must say so. v3 is adopted for the distributed model whatever the outcome on STS-B and MRR@10, provided it does not lose more than 0.5 points with respect to v2 on either measure for MORFEO-e5-small with alignment only.
