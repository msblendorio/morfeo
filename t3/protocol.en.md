> English translation of `protocollo.md`. The Italian original, approved on 28 December 2026 before any result of this step, is the authoritative version and was not modified; this translation was made on 31 December 2026.

# T3: verification of the advantage of the factored input

**Status: approved on 28 December 2026.** After approval it is not changed: every deviation is written at the end, with date and reason. The thresholds are fixed here, before any T3 training.

## Starting point

In T2 the factored variant outperformed all the others on Italian STS-B: 63.3 against 60.9 for the best (Unigram), with 3 seeds each (`t2/risultati-stsb.txt`). The morphological BPE did not do better than BPE.

Before presenting it as a result, T3 must rule out the most obvious alternative explanations and verify that the advantage holds on larger models.

1. **Hidden supervision.** The factored input contains part of speech and features produced by Stanza, which is trained on hand-annotated treebanks. Moreover, the factored variant also learns to predict part of speech and features. The advantage could come from this external information and not from the form of the input.
2. **Learning rate.** In T2 the chosen rate (6e-4) was the highest of the grid for all variants. The references may have been trained below their best rate.
3. **A single test.** Italian STS-B is machine-translated. At least a second measure is needed.
4. **Scale.** At 42M parameters the models do not pass the sanity check of the triplets (46-61%). The advantage could vanish or grow with larger models.

T3 is divided into three parts. Each part is decided on the basis of the previous one.

| Part | What | Compute | Continue if |
| --- | --- | --- | --- |
| **T3a. Controls** | Same scale as T2: ablations on supervision and verification of the rate | small, like T2 (about 25 hours) | the advantage is not explained by external supervision (criterion A) |
| **T3b. Scale** | Base models (768 dimensions, 12 layers), larger corpus | GPU, to be defined | thresholds fixed before T3b, based on T3a |
| **T3c. Transfer** | Factored input grafted onto an already trained model | GPU, to be defined | thresholds fixed before T3c |

This document fixes **T3a** in detail. T3b and T3c are described as a plan: their thresholds are fixed in an addendum to this protocol, approved before launching them.

## T3a. Controls at the T2 scale

Everything is identical to T2 (corpus, analysis, model body, examples, masking, conversion to embedding, measures) except what is written here. The 12 T2 models are reused, except those that may need to be redone for the rate (see below).

### 1. Verification of the learning rate

- Runs of 2,000 steps at **1e-3**, seed 0, for the four T2 variants (4 runs), with the same rule as T2: validation loss of the variant itself.
- If for a variant 1e-3 gives a lower loss than 6e-4, that variant is retrained with 3 seeds at 1e-3. The rate keeps being raised (1.5e-3, then 2e-3) until it stops improving or training diverges. For the comparison the best rate found in this way is used.
- The T2 results at 6e-4 remain reported.

### 2. Two new variants (ablations), 3 seeds each

| Variant | Input | What it predicts | Question |
| --- | --- | --- | --- |
| **Unigram + heads** | T2 Unigram | the tokens of the masked word, **plus** Stanza's part of speech and features, with the same heads and the same sum of losses as the factored variant | does the advantage come from predicting grammar? |
| **Factored, lemma only** | lemma (with the same n-gram fallback) + capitalization; **no** part of speech and features in the input | like the factored variant | does the advantage come from having grammar in the input? |

- In Unigram + heads, the part of speech and features of a multi-token word are those of its syntactic head according to Stanza: the first Stanza word that is not a clitic is taken.
- The parameters stay within 1% of the other models. The feature and part-of-speech rows removed from the factored lemma-only variant are not redistributed.
- The rate is that of the parent variant (Unigram and factored), after the verification of point 1.

### Criterion A (fixed in advance)

Measure: Italian STS-B, test, mean of 3 seeds, as in T2.

- **Advantage not explained by the heads:** the factored variant outperforms Unigram + heads by at least 1 point.
- **Advantage due to the form of the input:** the factored lemma-only variant outperforms the best of BPE and Unigram (at their best rate) by at least 1 point.

Outcomes:
- **Both true:** the advantage belongs to the lemma input itself. Move to T3b with the factored and the factored lemma-only variants.
- **Only the first:** the advantage requires grammar in the input. Move to T3b and state in the paper that the proposal depends on an analyzer trained on annotated data.
- **The first is false:** the advantage is also obtained by giving grammar as an objective to a statistical tokenizer. The proposal is not necessary in this form: it is reported as such, and T3b is reconsidered.
- If the verification of the rate changes the best of BPE and Unigram and the factored variant no longer outperforms that best by at least 1 point, this is stated as the main outcome: the T2 advantage was due to the rate.

Why 1 point: in T2 the standard deviation across seeds was between 0.6 and 0.8 points. An advantage of 1 point on the mean of 3 seeds is at the edge of noise, so it is a minimum threshold. The paper will in any case report all means and individual seeds.

### Second measure (declared now, not decisive in T3a)

- **Retrieval on Italian mMARCO:** MRR@10 on the dev small queries, reranking the top 100 BM25 passages provided with mMARCO (`run.bm25_italian-msmarco.txt`). It is in the same domain as training, but on queries never seen.
- The dev queries are analyzed with the same analyzer. Only what is needed is downloaded: dev queries, qrels and BM25 run.
- In T3a it is reported for all variants; it becomes decisive in T3b together with STS-B.

### Phase 1 benchmark

It is measured on the T2 and T3a models as soon as the review of the 600 groups is closed. It remains exploratory as in T2.

### T3a compute

| Step | Approx. hours |
| --- | --- |
| 4 rate runs at 1e-3 | 1.5 |
| 6 ablation training runs (2 variants × 3 seeds) | 17 |
| Possible retraining for the rate | up to 9 per variant |
| Conversions to embedding and measurements | 4 |

As in T2, work is done at night, under `caffeinate -i`, with checkpoints every 1,000 steps.

## T3b. Scale (plan, thresholds to be fixed after T3a)

- **Model:** base body (768 dimensions, 12 layers, 12 heads, 3072 in the feed-forward, about 85M parameters excluding the input). Proposal: at least 768 dimensions.
- **Corpus:** larger Italian Wikipedia (indicatively 300-500M words), possibly plus an Italian web corpus with a verified licence, to be recorded in `fonti.md`.
- **Variants:** those that T3a leaves in the running, plus Unigram and BPE as references.
- **Seeds:** at least 3, preferably 5.
- **Decisive measures:** Italian STS-B and mMARCO dev; phase 1 benchmark if ready.
- **Character variant:** to be decided here based on the available compute.
- **Analysis with Stanza:** at about 4,000 words per second, 400M words require about 28 hours of CPU. Feasible in blocks, as in T2.
- **Compute:** a GPU is needed. At this scale the Mac would take days for each model.

## T3c. Transfer onto an already trained model (plan)

Idea of 26 Dec 2026.
- Start from a public encoder (IT-ModernBERT or XLM-R base) and replace the input with the factored one.
- The lemma vectors start from the mean of the vectors of the lemma's pieces in the original tokenizer.
- Then continue training on Italian.
- **Mandatory control:** same model, same continued training, original tokenizer.
- **Literature to read and verify first:** WECHSEL, FOCUS, ZeTT, on tokenizer transfer.

## Declared risks

- All variants with factored input depend on Stanza's errors (measured in T1) and on its speed.
- In T3a the models remain small: the controls say *where* the advantage comes from at this scale, not that it holds at a larger scale.
- The 1-point thresholds with 3 seeds are minimal: a positive outcome in T3a is not enough on its own for the paper, T3b is needed.

## Deviations

- **28 Dec 2026, implementation specifications (before any T3a result).** Unigram + heads: the labels are those of the first Stanza word that is neither punctuation nor a pronoun, then the first that is not punctuation, then the first (`t3/prepara_teste.py`); the heads act on the first token of each masked word; parameters 42.34M (+0.7% relative to 42.03M). Factored lemma only: part of speech and features set to "absent" in the input, both in pre-training and in the conversion to embedding; the unused rows remain in the parameter count. mMARCO dev: 6,980 queries, 611,661 candidate passages; for 3,970 queries a relevant passage is among the top 100 of BM25, the others count 0 (`t3/dati_mmarcodev.py`, `t3/misura_mmarcodev.py`).
- **28 Dec 2026, reduced verification of the rate.** The runs at 1e-3 gave a lower loss than 6e-4 for BPE (5.47 against 5.55), Unigram (4.85 against 4.94) and morphological BPE (5.05 against 5.17). Retraining every variant would have brought T3a to about 18 training runs. To contain compute, the raising of the rate (1.5e-3, 2e-3) and the retraining with 3 seeds are done only for the criterion A variants: BPE, Unigram and factored. The morphological BPE remains the T2 one at 6e-4: the paper must say that it is below its best rate, so the comparison with it is to its disadvantage. Criterion and thresholds unchanged. Note on execution: the launcher had started with the previous version a few seconds before the change, so the 1.5e-3 run of the morphological BPE was done anyway (5.10, worse than 1e-3). Its best rate in the grid is therefore 1e-3, but it is not retrained. The launcher was restarted at 14:11 with the corrected version; the unigram_teste seed 0 training resumed from the step 3000 checkpoint. Outcome of the runs at 1.5e-3: worse than 1e-3 for all variants (BPE 5.61, Unigram 5.04, factored 4.31), so the chosen rate is 1e-3 for BPE, Unigram and factored.
