# T1: scelta dell'analizzatore morfologico

Scritto il 26 dicembre 2026, prima di qualsiasi misura.

L'ingresso proposto (radice + tratti + clitici) dipende da un analizzatore: i suoi errori passano al modello. T1 sceglie l'analizzatore e misura quanto sbaglia.

## Candidati

- **Stanza** (Stanford), pacchetto italiano predefinito. Separa le parole composte (clitici, preposizioni articolate) e dà lemma e tratti.
- **spaCy**, `it_core_news_lg`. È più veloce, ma per quanto si sa non separa i clitici: va verificato.

## Dati di prova

Insiemi di test di Universal Dependencies 2.x, annotati a mano:

- ISDT (482 frasi) e VIT (1067 frasi): testi formali, i più vicini a Wikipedia;
- PoSTWITA (674 frasi): tweet. Si riporta, ma non entra nel criterio.

Limite: i modelli sono stati addestrati sulle parti di addestramento di questi stessi corpora, quindi il test è nello stesso dominio. Sul testo di Wikipedia l'errore sarà probabilmente un po' più alto.

## Misure

Con lo script ufficiale CoNLL 2018 (`conll18_ud_eval.py`), partendo dal testo grezzo:

- **Words F1:** divisione in parole, comprese quelle composte. È il dato che conta per i clitici;
- **Lemmas F1** e **UFeats F1**: radice e tratti;
- **clitici:** quota delle forme verbo+clitico annotate che l'analizzatore divide nelle stesse parti;
- **velocità:** parole al secondo sul Mac, misurate su ciascun insieme di test.

## Criterio, fissato prima

Un analizzatore è adatto se su ISDT e su VIT ha:

- Words F1 ≥ 98%;
- Lemmas F1 ≥ 95%;
- UFeats F1 ≥ 95%;
- clitici ≥ 90%.

Tra quelli adatti si sceglie quello con la media più alta di Lemmas e UFeats. Se nessuno è adatto, T2 non parte con un analizzatore così com'è: si valuta di correggerlo, oppure di limitare la fattorizzazione alle parti affidabili.

La velocità non entra nel criterio, ma fissa quanto testo si può analizzare per T2.

## Esito della prima misura

Nessuno dei due è adatto (`risultati-console.txt`). Stanza supera tutte le soglie tranne i clitici: 76% su ISDT e 60% su VIT. I 44 errori sono tutti forme lasciate unite (`dirlo`, `farne`, `andarsene`). spaCy non divide né i clitici né le preposizioni articolate. Si prova quindi a correggere Stanza.

## T1b: correzione dei clitici con il lessico

Scritto il 26 dicembre 2026, dopo aver visto gli errori sul test e prima di aprire le parti di sviluppo.

**Regola.** Si usa Morph-it! 0.48 (CC BY-SA 2.0 e LGPL), che marca le forme verbo+clitico (`dirlo  dire  VER:inf+pres+lo`). Si prende ogni token che Stanza lascia come parola unica:

- si divide se tutte le analisi della forma (in minuscolo) in Morph-it hanno un clitico finale;
- se la forma ha anche un'analisi senza clitici, non si divide (`porsi`: *porre* + *si*, oppure passato remoto di *porgere*). La regola privilegia la precisione;
- le forme assenti da Morph-it non si toccano;
- il gruppo di clitici si divide da sinistra, con la forma più lunga per prima (`glie gli me te ce ve se mi ti ci vi si lo la li le ne`): `sene` → `se|ne`, `glielo` → `glie|lo`;
- le parti si scrivono come in UD (`dir|glie|lo`). Lemma e tratti delle frasi modificate si rianalizzano con Stanza sulle parole già divise.

Nessuna regola si cambia dopo aver visto le parti di sviluppo.

**Dati.** La valutazione vale sulle parti di sviluppo di ISDT e VIT, mai viste prima. Il test si riporta, ma lì gli errori erano già noti. PoSTWITA si riporta come prima.

**Criterio.** Lo stesso della prima misura, sulle parti di sviluppo. In più si riportano le divisioni sbagliate: forme divise da Stanza + regola dove l'oro non divide.

## T1c: correzione dopo l'analisi di Wikipedia (deviazione, 26 dicembre 2026)

**Motivo.** Sulla convalida di T2 (0,5M parole di Wikipedia) sono emersi due tipi di divisione sbagliata:

- Stanza stesso divide come verbo+clitico forme che non lo sono: `diversi` → `diver|si` (94 volte), `Egli`, `nulla`, `parla`. In tutto 186 casi su circa 600.000 token;
- la regola di T1b divide nomi propri: `Berti` → `Ber|ti`.

**Correzione (`analizzatore.crea(correzioni=True)`).**

- Si riunisce una divisione di Stanza con clitico finale, non preceduta da preposizione, se Morph-it! conosce la forma intera solo senza clitici.
- La regola di T1b non si applica alle parole con iniziale maiuscola che non aprono la frase.

**Misura su UD** (`risultati-console-dev-v2.txt`, `risultati-console-test-v2.txt`; sviluppo e test erano già stati visti).

- Clitici invariati su ISDT e VIT, sia in sviluppo sia in test.
- Divisioni sbagliate in calo ovunque: sviluppo ISDT 15 → 11 e VIT 26 → 22; test ISDT 11 → 7 e VIT 30 → 22.
- Lemmi e tratti invariati o in lieve aumento.
- Sui tweet di PoSTWITA (test) i clitici scendono dall'86% al 78%: 4 casi su 49.
- Il criterio sulle parti di sviluppo resta soddisfatto. Il test ISDT resta all'89% (34/38), come prima.

La versione di T1b resta riproducibile con `correzioni=False`.
