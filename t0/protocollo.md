# T0: come i tokenizzatori tagliano le parole italiane

Scritto il 26 dicembre 2026, prima di qualsiasi misura. T0 è descrittivo: non ha soglie, e non dice se un tokenizzatore migliore dà modelli migliori. Questo lo dice solo T2/T3.

## Dati di riferimento

1. **SIGMORPHON 2022, italiano** (`ita.word.test.gold.tsv`, CC BY-SA 3.0, da Wiktionary/MorphyNet). La segmentazione è canonica (`elargiscono` → `elargire @@ono`), quindi i confini sulla parola reale si ricavano così:
   - si tolgono da destra i morfemi che compaiono letteralmente in fondo alla parola (suffissi), e da sinistra quelli che compaiono letteralmente all'inizio (prefissi);
   - quello che resta è la radice. Va bene se è un solo morfema, oppure se gli altri morfemi rimasti sono solo `are`, `ere` o `ire` (verbalizzatori che non compaiono nella parola);
   - la radice reale deve coincidere con quella canonica, a parte al massimo gli ultimi 3 caratteri di quest'ultima (`elargisc` / `elargire`);
   - le parole che non rispettano queste regole si scartano, e il numero di scarti si riporta;
   - si contano solo i confini tra prefisso, radice e suffisso. I tagli dentro la radice non si giudicano.
2. **Clitici, generati.** Verbi all'infinito presi dai lemmi di SIGMORPHON, all'infinito senza la `-e` finale e al gerundio, con 16 gruppi di clitici (`lo la li le ne mi ti si ci gli me|lo te|lo ce|lo se|ne glie|lo glie|ne`). Si escludono i verbi irregolari al gerundio o all'infinito tronco (`-rre`, `-fare`, `-dire`). I confini contati sono quello tra verbo e clitici e quelli tra i clitici. 2000 parole con seme fisso. Alcune forme sono rare, ma tutte sono ben formate.

## Tokenizzatori

- XLM-R (lo stesso vocabolario per BGE-M3, mE5-base e mE5-large: si riporta una volta sola), IT-ModernBERT, dbmdz BERT italiano, Minerva-7B, Qwen3-Embedding.
- Due riferimenti addestrati qui, con 32.000 voci, NFC, `Metaspace`, sullo stesso campione di Wikipedia italiana: BPE e Unigram.

Ogni parola si passa da sola, preceduta da uno spazio, e i confini si ricavano dagli offset dei token.

## Misure, per tokenizzatore e categoria

- **Token per parola.**
- **Recall dei confini:** quota dei confini veri in cui cade anche un confine di token.
- **Recall casuale:** quella attesa mettendo lo stesso numero di tagli a caso nella stessa parola. Più token danno automaticamente più recall: il dato che conta è la differenza tra recall e recall casuale.
- **Parole rispettate:** quota di parole con tutti i confini veri rispettati.
- **Tagli dentro un affisso:** quota di parole con almeno un confine di token dentro un prefisso, un suffisso o un clitico.
- **Parole intere:** quota di parole in un solo token. Una parola intera non rispetta i confini, ma non li viola nemmeno: si riporta a parte.

Categorie: flessione (100), derivazione (010), flessione e derivazione (110), composti e altro, clitici.

## Come leggerlo

T0 misura solo se i tagli seguono la morfologia. Un tokenizzatore può tagliare "male" e funzionare bene lo stesso, e la letteratura su altre lingue trova che l'allineamento morfologico predice poco. T0 dice quindi se il difetto esiste e quanto è grande, non che conta.
