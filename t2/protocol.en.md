> English translation of `protocollo.md`. The Italian original, approved on 26 December 2026 before any result of this step, is the authoritative version and was not modified; this translation was made on 31 December 2026.

# T2: pilot on the Mac

**Status: approved on 26 December 2026.** After approval it is not changed: every deviation is written at the end, with date and reason.

## Question

With the same model body, data, parameters and steps, does a factored input (root + features + clitics) give sentence vectors at least as good as those of statistical tokenizers, in Italian?

T2 is a pilot: it decides whether it is worth spending on T3 (larger models on GPU), not whether the hypothesis is true. Models this small will remain well below BGE-M3 and mE5: the comparison is valid only among the variants.

## Variants

All with 32,000 input entries, trained on the same corpus.

| Variant | Input | What it is for |
| --- | --- | --- |
| **BPE** | 32k BPE, NFC, `Metaspace`, cased | reference |
| **Unigram** | 32k Unigram, same settings | strong reference: in other languages it beats BPE (Vemula et al.) |
| **Morphological BPE** | 32k BPE trained on already split words: clitics separated (Stanza + `t1/clitici.py`) and boundary between stem and ending, where form and lemma diverge (`mangi|avo` from *mangiare*), only for verbs, nouns and adjectives | shows whether splitting better is enough, without factoring |
| **Factored** (the proposal) | one position per Stanza word; vector = root + part of speech + sum of the features + capitalization | the proposal |

**Details of the factored variant.**
- Root: the 24,000 most frequent lemmas of the corpus, in lowercase.
- The other roots go through a fallback: mean of vectors of character n-grams (3-5) of the lemma, in 8,000 buckets (hash).
- One vector for each of the about 150 values of the UD features (`Tense=Fut`, `Number=Plur`, ...), one for the part of speech and one for capitalization (lowercase, initial capital, all caps, mixed). They are summed.
- Total: about 32,150 rows, as many as the 32,000 of BPE.

**Postponed to T3: the character variant.** With the same words per example, sequences become about 5 times longer. It would also need a different architecture (sequence reduction, like CANINE) and on the Mac it alone would cost more than all the others together.

## Data

- **Corpus:** Italian Wikipedia (dump 20231101), 50 million training words and 0.5 million validation words, whole articles chosen at random with a fixed seed. No sentence of the test sets comes from Wikipedia.
- **Analysis:** Stanza + clitic splitter, as chosen in T1, on the whole corpus. About 6 hours, under `caffeinate -i`.
- **Tokenizers:** BPE, Unigram and morphological BPE are retrained on the T2 corpus. Those of T0 are not reused.

## Training (the same for all)

- **Body:** BERT, 8 layers, 512 dimensions, 8 heads, 2048 in the feed-forward, about 25M parameters excluding the input.
- **Examples:** chunks of 96 consecutive words (words separated by spaces in the text). Maximum 256 tokens: the number of examples exceeding the limit is reported.
- **Objective:** masking of 15% of whole words, 80/10/10, in all variants.
  - For BPE, Unigram and morphological BPE the model predicts the tokens of the word.
  - For the factored variant it predicts lemma (24k + unknown), part of speech and each feature. The loss is the sum of three terms: lemma, part of speech and mean over the features.
  - The losses are not comparable across variants: they are not used for the comparison.
- **Optimization:** AdamW (0.9 / 0.98), weight decay 0.01, batches of 128 examples, bf16, 4 passes over the corpus (200M words seen, about 16,000 steps), 6% warmup and linear decay.
- **Learning rate:** for each variant it is chosen between 3e-4 and 6e-4, with runs of 2,000 steps and seed 0, based on the validation loss of the variant itself.
- **Seeds:** 3 per variant. 12 training runs in total.
- **Cost:** time and tokens processed are reported. The factored variant processes fewer positions per word: the main comparison is at equal words seen, not at equal compute.

## From encoder to embedding model (the same for all)

- **Data:** query-passage pairs from Italian mMARCO (Bonifacio et al.). 200,000 fixed pairs, 1 pass, contrastive loss with in-batch negatives, mean of the word vectors, same hyperparameters for all.
- The mMARCO licence must be verified before use: MS MARCO is for non-commercial research only.

## Measures

1. **Main, for the decision:** Spearman correlation on Italian STS-B (test of `stsb_multi_mt`), mean of the 3 seeds. Licence to be verified before use.
2. **Phase 1 benchmark:** the four conditions, as soon as the review is closed and the phase 1 protocol allows it. Conflict and near-tie are reported, for morphology and control. In T2 it is exploratory: the S1 and S2 thresholds apply to the phase 1 models.
3. **Exploratory:**
   - the 100 triplets of v1 of phase 0;
   - probes on UD (part of speech and features from frozen layers). On the factored variant the probe is biased, because the features are in the input: it is reported, but not compared;
   - factored variant with 64,000 entries (48k lemmas + 16k buckets), 1 seed, if time remains.
4. **Always:** for each training run time, loss curve and divergences.

## Criterion for moving to T3, fixed in advance

The factored variant is **not clearly worse** if, on Italian STS-B, the mean of its 3 seeds is at least that of the best of BPE and Unigram minus 2 points. It is also required that none of its training runs diverges.

- If it is not worse: move to T3. The T3 thresholds are fixed before T3, on the basis of T2.
- Otherwise: no T3 in this form. The result is reported and changing the proposal is considered. The change must be justified and the new version tested on new data.
- The morphological BPE is always reported. If it beats the factored variant, this must be said: it would mean that splitting better is enough.

## Estimated times on the Mac (M5 Pro, 64 GB)

| Step | Hours |
| --- | --- |
| Corpus analysis with Stanza | about 6 |
| Choice of the learning rate (8 short runs) | about 3 |
| 12 training runs, from 1.5 to 2.5 hours each | about 25 |
| 12 conversions to embedding model and measurements | about 4 |
| Total | about 38, over several days |

The hours increase if the Mac is used for other things during training. All long processes start under `caffeinate -i`.

The work is split over several nights: each training run is independent, saves a checkpoint every 1,000 steps and resumes from there if interrupted. The corpus analysis proceeds in blocks saved one by one. Resuming from a checkpoint does not change the protocol.

## New sources to record in `fonti.md`

mMARCO, STS-B / `stsb_multi_mt`, BERT (Devlin et al. 2019), whole word masking, CANINE (`clark2022canine`, already in bib), KinyaBERT for factored prediction.

## Deviations

- **26 Dec 2026, analyzer v2 (approved).** The corpus is analyzed with `analizzatore.crea(correzioni=True)` instead of the T1b version. Reason: on the Wikipedia validation set Stanza wrongly split forms such as `diversi` → `diver|si`, and the rule split proper nouns such as `Berti`. Correction and measurements on UD in `t1/protocollo.md`, section T1c. Clitics unchanged, fewer wrong splits.
- **26 Dec 2026, CPU without oneDNN for Stanza.** With oneDNN, Stanza's LSTMs fail on large batches. Without it, the CPU is faster than the Mac's GPU (about 1,800 against 800 words/s per process). The speed changes, not the analysis.
- **26 Dec 2026, clarification of the morphological BPE example.** The rule, "boundary between stem and ending, where form and lemma diverge", applied to *mangiavo* / *mangiare* gives `mangia|vo`, not `mangi|avo` as the example said. The rule remains as written; the example was wrong. Other examples: `Vo|glio` (*volere*), `cas|e` (*casa*).
- **26 Dec 2026, specifications on the conversion to embedding model (before any result).** The protocol said "same hyperparameters for all" without fixing them. Values chosen before the results, the same for all variants (`t2/embedding.py`): Google translation of mMARCO, first positive passage of 200,000 distinct queries drawn with seed 0 from the triples `triples.train.ids.small`; texts truncated to the first 96 words (like the pre-training examples) and to 254 positions; batch 128, AdamW lr 5e-5, weight decay 0.01, 10% warmup and linear decay, scale 20 (temperature 0.05), bf16. Mean over positions with the attention mask, [CLS] and [SEP] included. Seed of the conversion equal to that of pre-training. STS-B is also measured before the conversion (exploratory) and on the dev part; the main measure remains the test after the conversion. mMARCO and STS-B are analyzed with the same analyzer as the corpus, necessary for the factored variant and the morphological BPE.
- **26 Dec 2026, learning rate.** The runs chose 6e-4 for all variants (`t2/risultati-tasso.txt`). It is the highest value of the grid: a higher rate could be better for some of them. The grid is not extended; it is reported as a limitation.
- **28 Dec 2026, specifications on the exploratory measures (before seeing their results).** v1 triplets: the embedding models (`emb.pt`) are used, a win if cos(anchor, positive) > cos(anchor, negative), per group and phenomenon, mean of the 3 seeds. UD probes: frozen pre-trained encoders (`finale.pt`), word vector = mean of its positions, layers 0-8; linear logistic regression trained on ISDT dev and measured on ISDT test (not on train, on which Stanza is trained); attributes UPOS, Number, Gender, Person, Tense, Mood, VerbForm (value or absent); only space-separated words that are a single UD token and a single syntactic word. Last layer, layer 0 and best layer are reported (the latter chosen on the test set, hence optimistic). Code: `t2/dati_esplorative.py`, `t2/esplorative.py`.
