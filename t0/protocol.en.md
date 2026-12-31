> English translation of `protocollo.md`. The Italian original, written on 26 December 2026 before any measurement of this step, is the authoritative version and was not modified; this translation was made on 31 December 2026.

# T0: how tokenizers split Italian words

Written on 26 December 2026, before any measurement. T0 is descriptive: it has no thresholds, and it does not say whether a better tokenizer gives better models. Only T2/T3 say that.

## Reference data

1. **SIGMORPHON 2022, Italian** (`ita.word.test.gold.tsv`, CC BY-SA 3.0, from Wiktionary/MorphyNet). The segmentation is canonical (`elargiscono` → `elargire @@ono`), so the boundaries on the actual word are derived as follows:
   - morphemes that appear literally at the end of the word (suffixes) are removed from the right, and those that appear literally at the beginning (prefixes) from the left;
   - what remains is the root. It is accepted if it is a single morpheme, or if the other remaining morphemes are only `are`, `ere` or `ire` (verbalizers that do not appear in the word);
   - the actual root must match the canonical one, except for at most the last 3 characters of the latter (`elargisc` / `elargire`);
   - words that do not satisfy these rules are discarded, and the number of discarded words is reported;
   - only the boundaries between prefix, root and suffix are counted. Splits inside the root are not judged.
2. **Clitics, generated.** Infinitive verbs taken from the SIGMORPHON lemmas, in the infinitive without the final `-e` and in the gerund, with 16 clitic groups (`lo la li le ne mi ti si ci gli me|lo te|lo ce|lo se|ne glie|lo glie|ne`). Verbs that are irregular in the gerund or in the truncated infinitive (`-rre`, `-fare`, `-dire`) are excluded. The boundaries counted are the one between verb and clitics and those between clitics. 2000 words with a fixed seed. Some forms are rare, but all are well formed.

## Tokenizers

- XLM-R (the same vocabulary for BGE-M3, mE5-base and mE5-large: reported only once), IT-ModernBERT, dbmdz Italian BERT, Minerva-7B, Qwen3-Embedding.
- Two references trained here, with 32,000 entries, NFC, `Metaspace`, on the same sample of Italian Wikipedia: BPE and Unigram.

Each word is passed on its own, preceded by a space, and the boundaries are derived from the token offsets.

## Measures, per tokenizer and category

- **Tokens per word.**
- **Boundary recall:** share of the true boundaries at which a token boundary also falls.
- **Random recall:** the recall expected by placing the same number of splits at random in the same word. More tokens automatically give more recall: what matters is the difference between recall and random recall.
- **Respected words:** share of words with all true boundaries respected.
- **Splits inside an affix:** share of words with at least one token boundary inside a prefix, a suffix or a clitic.
- **Whole words:** share of words in a single token. A whole word does not respect the boundaries, but it does not violate them either: it is reported separately.

Categories: inflection (100), derivation (010), inflection and derivation (110), compounds and other, clitics.

## How to read it

T0 only measures whether the splits follow morphology. A tokenizer can split "badly" and still work well, and the literature on other languages finds that morphological alignment predicts little. T0 therefore says whether the defect exists and how large it is, not that it matters.
