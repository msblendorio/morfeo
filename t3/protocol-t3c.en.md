> English translation of `protocollo-t3c.md`. The Italian original, approved on 28 December 2026 before any result of this step, is the authoritative version and was not modified; this translation was made on 31 December 2026.

# T3c: factored input on an already trained embedding model

**Status: approved on 28 December 2026.** It is the addition foreseen by `t3/protocollo.md` (section T3c): it fixes base, procedure and thresholds before any T3c training. After approval it is not changed: deviations go at the end, with date and reason.

## Why, and what changes with respect to the T3 plan

The goal is to arrive at a usable Italian embedding model, by applying the factored input (lemma + features + clitics) to an already trained model. It is an idea of 26 Dec 2026; on 28 Dec it was decided to give it priority.

Compared with the T3 plan, three things change:

1. **T3c comes before T3b**. T3b, the from-scratch scale, stays in the plan.
2. **The base is no longer IT-ModernBERT or XLM-R, but `intfloat/multilingual-e5-small`.**
   - In the exploratory measurement of 28 Dec (`t3/candidati_stsb.py`, numbers in `t3/risultati-candidati.json`) it scores 78.21 on Italian STS-B, test. IT-ModernBERT embed scores 66.58.
   - It is already an embedding model.
   - MIT licence.
   - Body: 12 layers, 384 dimensions, about 21.6M parameters.
   - Almost all the rest is the table of 250,037 multilingual tokens (about 96M).
3. **The main reference is the same base trimmed to Italian** with "trimming": `alphaedge-ai/multilingual-e5-small-ita-32768`, MIT, 34.2M parameters, 78.26 on STS-B test.
   - Trimming keeps the 32,768 statistical tokens most frequent in Italian, without retraining (HF blog "Introduction to Trimming", Bourdois et al., 2026, to be verified before citing it).
   - It is the cleanest possible comparison: same body, same size, only the **type** of input changes.

## Models

| Name | Input | Parameters, approx. | Training in T3c |
| --- | --- | --- | --- |
| **E-orig** | original e5 tokenizer (250k) | 118M | none: measurement only |
| **E-ridotto** | trimming, 32,768 tokens | 34.2M | phase 2 (below) |
| **E-fatt** | T2 factored: 24,005 lemmas + 8,000 fallback n-grams + 18 UPOS + 46 features + capitalisation, separated clitics | about 34M | phase 1 + phase 2 |

E-fatt and E-ridotto have almost the same number of parameters (about 12.3M against 12.6M in the input). The analyser is the T2 one (Stanza + clitic splitter with Morph-it!, v2), with the same factored vocabulary (`t2/dati/enc/fatt_vocabolario.pkl`).

## Procedure

### Phase 1: input alignment (E-fatt only, frozen body)

- **Initialisation:**
  - the vector of each lemma is the mean of the e5 input vectors for the lemma's tokens (e5 tokenizer, with the leading space);
  - part of speech, features and capitalisation start from zero, so at the start the model sees only the lemmas;
  - the fallback n-grams start random, N(0; 0.02);
  - the positions remain those of e5.
- **Objective: distillation from the original model.** On the same sentence, E-orig with its tokenizer is the teacher, E-fatt is the student. The loss sums two terms:
  - (a) cosine between the sentence embeddings (mean of the states, normalised);
  - (b) squared error between the last-layer states, word by word. For the teacher, the tokens of each word are averaged; for the student, the units of the word are averaged (separated clitics count as units of the same word).
  
  The teacher receives the prefix `query: `; the student does not, and the prefix positions do not enter the loss.
- **Only the input is trained**, with the body frozen.
- **Data:** the T2 training corpus (Wikipedia, 50M words), already analysed with Stanza. No new analysis is needed.
- **Duration:** one pass over the T2 corpus (batches of 128 examples). Validation loss on the T2 validation set every 1,000 steps.
- **Rate:** 1,000-step trials at 1e-3, 3e-3 and 1e-2. The one with the lowest validation loss is chosen.

### Phase 2: contrastive pass (E-fatt and E-ridotto, identical)

- The whole model is unfrozen.
- Same data and hyperparameters as the T2 pass, except the rate:
  - 200,000 mMARCO-it pairs;
  - contrastive loss with in-batch negatives, scale 20;
  - mean of the states, batch 128, one pass.
- **Rate: 2e-5** for both, a typical value for fine-tuning an already trained embedding model. No rate search: it is the same for all.
- E-ridotto uses the prefix `query: ` as in the original. E-fatt does not.

### Seeds

- 3 seeds (0, 1, 2) for E-fatt: phase 1 and phase 2.
- 3 seeds for E-ridotto: phase 2.
- E-orig is deterministic.

## Measures

Decisive measure: Italian STS-B, test (1,379 pairs), mean of 3 seeds. It is the same test as in T2 and T3a.

Secondary measures, declared now and all reported:
1. **MRR@10 on mMARCO dev**, reranking BM25 as in T3a.
2. **Italian WiC** (`sapienzanlp/wic`: 2,805 / 500 / 500), which measures the weak point of the lemma.
   - The vector of the target word is the mean of the last-layer states over the units of the word.
   - Similarity is the cosine; the threshold is fixed on the development part.
   - Accuracy on the test is reported.
   - It is also measured on the T2 and T3a models, as an exploratory test.
   - Licence to be verified before use in the paper.
3. **STS-B after phase 1 only** (E-fatt against E-orig and E-ridotto without training): how much of the original is preserved by changing only the input.
4. UD probes as in T2, only as a reference: E-fatt has the features in the input.
5. Phase 1 benchmark, if the review is closed.

## Criterion C (fixed beforehand)

Comparison of E-fatt against E-ridotto, both after phase 2, on STS-B test, mean of 3 seeds.

- **Advantage:** E-fatt ≥ E-ridotto + 1 point, and on MRR@10 E-fatt loses no more than 1 point.
  → The model is prepared for publication (model + analyser, Hugging Face) and one moves to the second confirmation base (`paraphrase-multilingual-MiniLM-L12-v2`, same architecture).
- **Parity:** difference within ±1 point.
  → The factored input costs no quality but adds none either on STS-B. The paper reports WiC and MRR@10 as elements for or against, without presenting them as proof of the advantage.
- **Disadvantage:** E-fatt < E-ridotto − 1 point.
  → The transfer in this form does not work: it is reported as such. The failure of phase 1 is distinguished from that of the input by looking at measure 3.

Why 1 point: it is the T3a threshold, with the same reasoning about noise across seeds. The deviation across seeds must be reported. If it exceeds 1 point, the threshold is too narrow and this is declared.

### Relation to criterion A of T3a

T3c starts after the outcome of T3a, whatever it is, because it answers a different question: can the input be grafted onto an already trained model?
- If in T3a the lemma-only factored variant wins (first and second conditions true), **E-fatt-lemma** is added (same input without UPOS and features), with 3 seeds.
- If the first condition of T3a is false, T3c is done anyway, but in the paper it remains an experiment on grafting, not a confirmation of the advantage.

## Compute (estimate, to be confirmed with a short trial)

| Step | Mac (hours) | H100 PCIe, RunPod (hours) |
| --- | --- | --- |
| Rate trials, phase 1 (3 × 1,000 steps) | 1.5 | 0.3 |
| Phase 1, 3 seeds | 6-9 | 1.5-2.5 |
| Phase 2, 6 trainings | 3 | 1 |
| Measures (STS-B, WiC, MRR@10 on about 10 models) | 5-8 | 1.5-2.5 |
| **Total** | **about 16-22** | **about 5-6 (about $15-20)** |

Decision of 28 Dec 2026: all compute on the local computer, no rented GPU. It is launched when T3a is finished, so as not to overlap.

## Declared risks

- The e5 body was trained on multilingual tokens: even with the alignment it might not exploit lemmas and features well. Measure 3 shows this.
- The phase 1 teacher is E-orig: the student learns to imitate it, defects included. Surpassing it is possible only thanks to phase 2.
- Phase 2 with 200,000 mMARCO pairs might also **lower** STS-B for both relative to the original. The comparison remains valid because the treatment is identical, but it must be reported.
- E-fatt requires Stanza at every use: the speed cost relative to E-ridotto must be declared.
- WiC and the EVALITA datasets have licences to be verified.

## Deviations

- **29 Dec 2026, UD probes omitted.** Secondary measure 4 (UD probes on E-fatt) is not done in the first version of the paper. Reason: it was foreseen only as a reference and, with part of speech and features in the input, the result would be distorted as in T2. The other measures and criterion C are unchanged. The paper must say that the probes were not measured on T3c.

## Implementation clarifications (28 Dec 2026, before any training)

Code: `t3/t3c.py` (commands `prepara`, `fase1`, `fase2`, `misura`) and `t3/lancia_t3c.py` (everything in sequence, when T3a is finished).
- e5 prefixes as in the original: `query: ` for STS-B and for mMARCO queries, `passage: ` for passages (training and MRR@10). E-fatt has no prefixes.
- Phase 1: loss = (1 − cosine) + mean squared error, without weights; frozen body and no dropout; AdamW (0.9; 0.98), weight decay 0.01, 6% warm-up and linear decay as in T2. Words truncated in either of the two models do not enter term (b). One pass = 4,343 steps.
- Phase 2: as `t2/embedding.py` (10% warm-up, clip 1, bf16), rate 2e-5; texts of the token models truncated to 256 tokens.
- Checks on the short trials: teacher and student have the same words in 100% of the training examples; E-orig measured with this code gives 78.22 on STS-B test (78.21 with sentence-transformers), E-ridotto 78.27 (78.26).
- WiC (29 Dec 2026): licence verified, none explicit; it was decided to use it only for evaluation (`fonti.md`). Code `t3/wic.py`: data from the original repository, target word = space-separated word (in the data the target is always a whole word), e5 token models with prefix `query: `, threshold with the highest accuracy on dev. Tested on 5 models on 29 Dec.
