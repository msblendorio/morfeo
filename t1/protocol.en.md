> English translation of `protocollo.md`. The Italian original, written on 26 December 2026 before any measurement of this step, is the authoritative version and was not modified; this translation was made on 31 December 2026.

# T1: choice of the morphological analyzer

Written on 26 December 2026, before any measurement.

The proposed input (root + features + clitics) depends on an analyzer: its errors pass on to the model. T1 chooses the analyzer and measures how often it is wrong.

## Candidates

- **Stanza** (Stanford), default Italian package. It splits multi-word tokens (clitics, articulated prepositions) and gives lemma and features.
- **spaCy**, `it_core_news_lg`. It is faster, but as far as is known it does not split clitics: to be verified.

## Test data

Universal Dependencies 2.x test sets, annotated by hand:

- ISDT (482 sentences) and VIT (1067 sentences): formal texts, the closest to Wikipedia;
- PoSTWITA (674 sentences): tweets. Reported, but not part of the criterion.

Limitation: the models were trained on the training parts of these same corpora, so the test is in the same domain. On Wikipedia text the error will probably be somewhat higher.

## Measures

With the official CoNLL 2018 script (`conll18_ud_eval.py`), starting from raw text:

- **Words F1:** splitting into words, including multi-word tokens. This is the figure that matters for clitics;
- **Lemmas F1** and **UFeats F1**: root and features;
- **clitics:** share of the annotated verb+clitic forms that the analyzer splits into the same parts;
- **speed:** words per second on the Mac, measured on each test set.

## Criterion, fixed in advance

An analyzer is suitable if on ISDT and on VIT it has:

- Words F1 ≥ 98%;
- Lemmas F1 ≥ 95%;
- UFeats F1 ≥ 95%;
- clitics ≥ 90%.

Among the suitable ones, the one with the highest mean of Lemmas and UFeats is chosen. If none is suitable, T2 does not start with an analyzer as it is: correcting it is considered, or else limiting the factorization to the reliable parts.

Speed is not part of the criterion, but it determines how much text can be analyzed for T2.

## Outcome of the first measurement

Neither of the two is suitable (`risultati-console.txt`). Stanza passes all thresholds except clitics: 76% on ISDT and 60% on VIT. The 44 errors are all forms left joined (`dirlo`, `farne`, `andarsene`). spaCy splits neither clitics nor articulated prepositions. An attempt is therefore made to correct Stanza.

## T1b: correction of clitics with the lexicon

Written on 26 December 2026, after seeing the errors on the test set and before opening the development parts.

**Rule.** Morph-it! 0.48 (CC BY-SA 2.0 and LGPL) is used, which marks verb+clitic forms (`dirlo  dire  VER:inf+pres+lo`). Every token that Stanza leaves as a single word is taken:

- it is split if all analyses of the form (in lowercase) in Morph-it have a final clitic;
- if the form also has an analysis without clitics, it is not split (`porsi`: *porre* + *si*, or passato remoto of *porgere*). The rule favours precision;
- forms absent from Morph-it are not touched;
- the clitic group is split from the left, longest form first (`glie gli me te ce ve se mi ti ci vi si lo la li le ne`): `sene` → `se|ne`, `glielo` → `glie|lo`;
- the parts are written as in UD (`dir|glie|lo`). Lemma and features of the modified sentences are re-analyzed with Stanza on the already split words.

No rule is changed after seeing the development parts.

**Data.** The evaluation applies to the development parts of ISDT and VIT, never seen before. The test set is reported, but the errors there were already known. PoSTWITA is reported as before.

**Criterion.** The same as for the first measurement, on the development parts. In addition, wrong splits are reported: forms split by Stanza + rule where the gold standard does not split.

## T1c: correction after the analysis of Wikipedia (deviation, 26 December 2026)

**Reason.** On the T2 validation set (0.5M words of Wikipedia) two kinds of wrong split emerged:

- Stanza itself splits as verb+clitic forms that are not: `diversi` → `diver|si` (94 times), `Egli`, `nulla`, `parla`. In total 186 cases out of about 600,000 tokens;
- the T1b rule splits proper nouns: `Berti` → `Ber|ti`.

**Correction (`analizzatore.crea(correzioni=True)`).**

- A Stanza split with a final clitic, not preceded by a preposition, is rejoined if Morph-it! knows the whole form only without clitics.
- The T1b rule is not applied to words with an initial capital letter that do not begin the sentence.

**Measurement on UD** (`risultati-console-dev-v2.txt`, `risultati-console-test-v2.txt`; development and test had already been seen).

- Clitics unchanged on ISDT and VIT, both in development and in test.
- Wrong splits down everywhere: development ISDT 15 → 11 and VIT 26 → 22; test ISDT 11 → 7 and VIT 30 → 22.
- Lemmas and features unchanged or slightly up.
- On the PoSTWITA tweets (test) clitics drop from 86% to 78%: 4 cases out of 49.
- The criterion on the development parts remains satisfied. The ISDT test remains at 89% (34/38), as before.

The T1b version remains reproducible with `correzioni=False`.
