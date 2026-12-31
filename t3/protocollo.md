# T3: verifica del vantaggio dell'ingresso fattorizzato

**Stato: approvato il 28 dicembre 2026.** Dopo l'approvazione non si cambia: ogni deviazione si scrive in fondo, con data e motivo. Le soglie sono fissate qui, prima di qualsiasi addestramento di T3.

## Da dove parte

In T2 la variante fattorizzata ha superato tutte le altre su STS-B italiano: 63,3 contro 60,9 della migliore (Unigram), con 3 semi ciascuna (`t2/risultati-stsb.txt`). Il BPE morfologico non ha fatto meglio del BPE.

Prima di presentarlo come risultato, T3 deve escludere le spiegazioni alternative più ovvie e verificare che il vantaggio regga su modelli più grandi.

1. **Supervisione nascosta.** L'ingresso fattorizzato contiene parte del discorso e tratti prodotti da Stanza, che è addestrato su treebank annotati a mano. Inoltre la fattorizzata impara a predire anche parte del discorso e tratti. Il vantaggio potrebbe venire da questa informazione esterna e non dalla forma dell'ingresso.
2. **Tasso di apprendimento.** In T2 il tasso scelto (6e-4) era il più alto della griglia per tutte le varianti. I riferimenti potrebbero essere stati addestrati sotto il loro tasso migliore.
3. **Un solo test.** STS-B italiano è tradotto automaticamente. Serve almeno una seconda misura.
4. **Scala.** A 42M di parametri i modelli non superano il controllo di sanità delle terzine (46-61%). Il vantaggio potrebbe sparire o crescere con modelli più grandi.

T3 si divide in tre parti. Ogni parte si decide in base alla precedente.

| Parte | Cosa | Calcolo | Si prosegue se |
| --- | --- | --- | --- |
| **T3a. Controlli** | Stessa scala di T2: ablazioni sulla supervisione e verifica del tasso | piccolo, come T2 (circa 25 ore) | il vantaggio non è spiegato dalla supervisione esterna (criterio A) |
| **T3b. Scala** | Modelli base (768 dimensioni, 12 strati), corpus più grande | GPU, da definire | soglie fissate prima di T3b, in base a T3a |
| **T3c. Trasferimento** | Ingresso fattorizzato innestato su un modello già addestrato | GPU, da definire | soglie fissate prima di T3c |

Questo documento fissa in dettaglio **T3a**. T3b e T3c sono descritte come piano: le loro soglie si fissano in un'aggiunta a questo protocollo, approvata prima di lanciarle.

## T3a. Controlli alla scala di T2

Tutto è identico a T2 (corpus, analisi, corpo del modello, esempi, mascheramento, passaggio a embedding, misure) tranne quanto scritto qui. I 12 modelli di T2 si riusano, tranne quelli eventualmente da rifare per il tasso (vedi sotto).

### 1. Verifica del tasso di apprendimento

- Prove da 2.000 passi a **1e-3**, seme 0, per le quattro varianti di T2 (4 prove), con la stessa regola di T2: perdita di convalida della variante stessa.
- Se per una variante 1e-3 dà una perdita più bassa di 6e-4, quella variante si riaddestra con 3 semi a 1e-3. Si continua a salire (1,5e-3, poi 2e-3) finché il tasso non smette di migliorare o l'addestramento diverge. Per il confronto si usa il tasso migliore così trovato.
- I risultati di T2 a 6e-4 restano riportati.

### 2. Due varianti nuove (ablazioni), 3 semi ciascuna

| Variante | Ingresso | Cosa predice | Domanda |
| --- | --- | --- | --- |
| **Unigram + teste** | Unigram di T2 | i token della parola mascherata, **più** parte del discorso e tratti di Stanza, con le stesse teste e la stessa somma di perdite della fattorizzata | il vantaggio viene dal predire la grammatica? |
| **Fattorizzata, solo lemma** | lemma (con lo stesso ripiego a n-grammi) + maiuscole; **niente** parte del discorso e tratti nell'ingresso | come la fattorizzata | il vantaggio viene dall'avere la grammatica nell'ingresso? |

- Nell'Unigram + teste, parte del discorso e tratti di una parola di più token sono quelli della sua testa sintattica secondo Stanza: si prende la prima parola di Stanza che non è un clitico.
- I parametri restano entro l'1% degli altri modelli. Le righe dei tratti e della parte del discorso tolte alla fattorizzata solo lemma non si ridistribuiscono.
- Il tasso è quello della variante madre (Unigram e fattorizzata), dopo la verifica del punto 1.

### Criterio A (fissato prima)

Misura: STS-B italiano, test, media di 3 semi, come in T2.

- **Vantaggio non spiegato dalle teste:** la fattorizzata supera l'Unigram + teste di almeno 1 punto.
- **Vantaggio dovuto alla forma dell'ingresso:** la fattorizzata solo lemma supera il migliore tra BPE e Unigram (al loro tasso migliore) di almeno 1 punto.

Esiti:
- **Entrambe vere:** il vantaggio è dell'ingresso a lemmi in sé. Si passa a T3b con la fattorizzata e la fattorizzata solo lemma.
- **Solo la prima:** il vantaggio richiede la grammatica nell'ingresso. Si passa a T3b e nel paper si dichiara che la proposta dipende da un analizzatore addestrato su dati annotati.
- **La prima è falsa:** il vantaggio si ottiene anche dando la grammatica come obiettivo a un tokenizzatore statistico. La proposta non è necessaria in questa forma: si riporta così, e T3b si ridiscute.
- Se la verifica del tasso cambia il migliore tra BPE e Unigram e la fattorizzata non supera più quel migliore di almeno 1 punto, lo si dichiara come esito principale: il vantaggio di T2 era dovuto al tasso.

Perché 1 punto: in T2 la deviazione standard tra semi era tra 0,6 e 0,8 punti. Un vantaggio di 1 punto sulla media di 3 semi è al limite del rumore, quindi è una soglia minima. Il paper riporterà comunque tutte le medie e i singoli semi.

### Seconda misura (dichiarata ora, non decisiva in T3a)

- **Ricerca su mMARCO italiano:** MRR@10 sulle domande dev small, riordinando i primi 100 passaggi di BM25 forniti con mMARCO (`run.bm25_italian-msmarco.txt`). È nello stesso dominio dell'addestramento, ma su domande mai viste.
- Le domande dev si analizzano con lo stesso analizzatore. Si scarica solo quanto serve: domande dev, qrels e corsa BM25.
- In T3a si riporta per tutte le varianti; diventa decisiva in T3b insieme a STS-B.

### Benchmark della fase 1

Si misura sui modelli di T2 e di T3a appena la revisione dei 600 gruppi è chiusa. Resta esplorativo come in T2.

### Calcolo di T3a

| Passo | Ore circa |
| --- | --- |
| 4 prove del tasso a 1e-3 | 1,5 |
| 6 addestramenti delle ablazioni (2 varianti × 3 semi) | 17 |
| Eventuali riaddestramenti per il tasso | fino a 9 per variante |
| Passaggi a embedding e misure | 4 |

Come in T2, si lavora di notte, sotto `caffeinate -i`, con checkpoint ogni 1.000 passi.

## T3b. Scala (piano, soglie da fissare dopo T3a)

- **Modello:** corpo base (768 dimensioni, 12 strati, 12 teste, 3072 nel feed-forward, circa 85M parametri escluso l'ingresso). Proposta: almeno 768 dimensioni.
- **Corpus:** Wikipedia italiana più ampia (indicativamente 300-500M parole), più eventualmente un corpus web italiano con licenza verificata, da registrare in `fonti.md`.
- **Varianti:** quelle che T3a lascia in gara, più Unigram e BPE come riferimenti.
- **Semi:** almeno 3, meglio 5.
- **Misure decisive:** STS-B italiano e mMARCO dev; benchmark della fase 1 se pronto.
- **Variante a caratteri:** da decidere qui in base al calcolo disponibile.
- **Analisi con Stanza:** a circa 4.000 parole al secondo, 400M parole richiedono circa 28 ore di CPU. Fattibile a blocchi, come in T2.
- **Calcolo:** serve una GPU. A questa scala il Mac richiederebbe giorni per ogni modello.

## T3c. Trasferimento su un modello già addestrato (piano)

Idea del 26 dic 2026.
- Si parte da un encoder pubblico (IT-ModernBERT o XLM-R base) e si sostituisce l'ingresso con quello fattorizzato.
- I vettori dei lemmi partono dalla media dei vettori dei pezzi del lemma nel tokenizzatore originale.
- Poi si continua l'addestramento sull'italiano.
- **Controllo obbligatorio:** stesso modello, stesso addestramento continuato, tokenizzatore originale.
- **Letteratura da leggere e verificare prima:** WECHSEL, FOCUS, ZeTT, sul trasferimento del tokenizzatore.

## Rischi dichiarati

- Tutte le varianti con ingresso fattorizzato dipendono dagli errori di Stanza (misurati in T1) e dalla sua velocità.
- In T3a i modelli restano piccoli: i controlli dicono *da dove viene* il vantaggio a questa scala, non che regga a scala più grande.
- Le soglie di 1 punto con 3 semi sono minime: un esito positivo in T3a non basta da solo per il paper, serve T3b.

## Deviazioni

- **28 dic 2026, precisazioni di implementazione (prima di qualsiasi risultato di T3a).** Unigram + teste: le etichette sono quelle della prima parola di Stanza che non è punteggiatura né pronome, poi la prima che non è punteggiatura, poi la prima (`t3/prepara_teste.py`); le teste agiscono sul primo token di ogni parola mascherata; parametri 42,34M (+0,7% rispetto a 42,03M). Fattorizzata solo lemma: parte del discorso e tratti posti a "assente" nell'ingresso, sia in pre-addestramento sia nel passaggio a embedding; le righe inutilizzate restano nel conteggio dei parametri. mMARCO dev: 6.980 domande, 611.661 passaggi candidati; per 3.970 domande un passaggio rilevante è tra i primi 100 di BM25, le altre contano 0 (`t3/dati_mmarcodev.py`, `t3/misura_mmarcodev.py`).
- **28 dic 2026, verifica del tasso ridotta.** Le prove a 1e-3 hanno dato perdita più bassa di 6e-4 per BPE (5,47 contro 5,55), Unigram (4,85 contro 4,94) e BPE morfologico (5,05 contro 5,17). Riaddestrare ogni variante avrebbe portato T3a a circa 18 addestramenti. Per contenere il calcolo, la salita del tasso (1,5e-3, 2e-3) e il riaddestramento con 3 semi si fanno solo per le varianti del criterio A: BPE, Unigram e fattorizzata. Il BPE morfologico resta quello di T2 a 6e-4: nel paper va detto che è sotto il suo tasso migliore, quindi il confronto con lui è a suo sfavore. Criterio e soglie invariati. Nota sull'esecuzione: il lanciatore era partito con la versione precedente pochi secondi prima della modifica, quindi la prova a 1,5e-3 del BPE morfologico è stata fatta comunque (5,10, peggio di 1e-3). Il suo tasso migliore nella griglia è quindi 1e-3, ma non viene riaddestrato. Il lanciatore è stato riavviato alle 14:11 con la versione corretta; l'addestramento unigram_teste seme 0 è ripreso dal checkpoint del passo 3000. Esito delle prove a 1,5e-3: peggio di 1e-3 per tutte le varianti (BPE 5,61, Unigram 5,04, fattorizzata 4,31), quindi il tasso scelto è 1e-3 per BPE, Unigram e fattorizzata.
