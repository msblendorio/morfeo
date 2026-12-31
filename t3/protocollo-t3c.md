# T3c: ingresso fattorizzato su un modello di embedding già addestrato

**Stato: approvato il 28 dicembre 2026.** È l'aggiunta prevista da `t3/protocollo.md` (sezione T3c): fissa base, procedura e soglie prima di qualsiasi addestramento di T3c. Dopo l'approvazione non si cambia: le deviazioni vanno in fondo, con data e motivo.

## Perché e cosa cambia rispetto al piano di T3

L'obiettivo è arrivare a un modello di embedding italiano utilizzabile, applicando l'ingresso fattorizzato (lemma + tratti + clitici) a un modello già addestrato. È un'idea del 26 dic 2026, a cui il 28 dic si è deciso di dare priorità.

Rispetto al piano di T3 cambiano tre cose:

1. **T3c passa prima di T3b**. T3b, la scala da zero, resta in piano.
2. **La base non è più IT-ModernBERT o XLM-R, ma `intfloat/multilingual-e5-small`.**
   - Nella misura esplorativa del 28 dic (`t3/candidati_stsb.py`, numeri in `t3/risultati-candidati.json`) ha 78,21 su STS-B italiano, test. IT-ModernBERT embed ha 66,58.
   - È già un modello di embedding.
   - Licenza MIT.
   - Corpo: 12 strati, 384 dimensioni, circa 21,6M parametri.
   - Quasi tutto il resto è la tabella di 250.037 token multilingui (circa 96M).
3. **Il riferimento principale è la stessa base ridotta all'italiano** con il "trimming": `alphaedge-ai/multilingual-e5-small-ita-32768`, MIT, 34,2M parametri, 78,26 su STS-B test.
   - Il trimming tiene i 32.768 token statistici più frequenti in italiano, senza riaddestrare (blog HF "Introduction to Trimming", Bourdois et al., 2026, da verificare prima di citarlo).
   - È il confronto più pulito possibile: stesso corpo, stessa dimensione, cambia solo il **tipo** di ingresso.

## Modelli

| Nome | Ingresso | Parametri circa | Addestramento in T3c |
| --- | --- | --- | --- |
| **E-orig** | tokenizzatore originale di e5 (250k) | 118M | nessuno: solo misura |
| **E-ridotto** | trimming, 32.768 token | 34,2M | fase 2 (sotto) |
| **E-fatt** | fattorizzato di T2: 24.005 lemmi + 8.000 n-grammi di ripiego + 18 UPOS + 46 tratti + maiuscole, clitici separati | circa 34M | fase 1 + fase 2 |

E-fatt e E-ridotto hanno quasi lo stesso numero di parametri (circa 12,3M contro 12,6M nell'ingresso). L'analizzatore è quello di T2 (Stanza + separatore di clitici con Morph-it!, v2), con lo stesso vocabolario fattorizzato (`t2/dati/enc/fatt_vocabolario.pkl`).

## Procedura

### Fase 1: allineamento dell'ingresso (solo E-fatt, corpo congelato)

- **Inizializzazione:**
  - il vettore di ogni lemma è la media dei vettori di ingresso di e5 per i token del lemma (tokenizzatore di e5, con lo spazio iniziale);
  - parte del discorso, tratti e maiuscole partono da zero, così all'inizio il modello vede solo i lemmi;
  - gli n-grammi di ripiego partono casuali, N(0; 0,02);
  - le posizioni restano quelle di e5.
- **Obiettivo: distillazione dal modello originale.** Sulla stessa frase, E-orig con il suo tokenizzatore è il maestro, E-fatt è lo studente. La perdita somma due termini:
  - (a) coseno tra gli embedding di frase (media degli stati, normalizzata);
  - (b) errore quadratico tra gli stati dell'ultimo strato, parola per parola. Per il maestro si fa la media dei token di ogni parola; per lo studente la media delle unità della parola (i clitici separati contano come unità della stessa parola).
  
  Il maestro riceve il prefisso `query: `; lo studente no, e le posizioni del prefisso non entrano nella perdita.
- **Si addestra solo l'ingresso**, con il corpo congelato.
- **Dati:** il corpus di addestramento di T2 (Wikipedia, 50M parole), già analizzato con Stanza. Non serve una nuova analisi.
- **Durata:** una passata sul corpus di T2 (lotti di 128 esempi). Perdita di convalida sulla convalida di T2 ogni 1.000 passi.
- **Tasso:** prove da 1.000 passi a 1e-3, 3e-3 e 1e-2. Si sceglie quello con la perdita di convalida più bassa.

### Fase 2: passaggio contrastivo (E-fatt e E-ridotto, identico)

- Tutto il modello si sblocca.
- Stessi dati e iperparametri del passaggio di T2, tranne il tasso:
  - 200.000 coppie mMARCO-it;
  - perdita contrastiva con negativi nel lotto, scala 20;
  - media degli stati, lotto 128, una passata.
- **Tasso: 2e-5** per entrambi, valore tipico per affinare un modello di embedding già addestrato. Nessuna ricerca del tasso: è uguale per tutti.
- E-ridotto usa il prefisso `query: ` come nell'originale. E-fatt no.

### Semi

- 3 semi (0, 1, 2) per E-fatt: fase 1 e fase 2.
- 3 semi per E-ridotto: fase 2.
- E-orig è deterministico.

## Misure

Misura decisiva: STS-B italiano, test (1.379 coppie), media di 3 semi. È lo stesso test di T2 e T3a.

Misure secondarie, dichiarate ora e riportate tutte:
1. **MRR@10 su mMARCO dev**, riordinando BM25 come in T3a.
2. **WiC italiano** (`sapienzanlp/wic`: 2.805 / 500 / 500), che misura il punto debole del lemma.
   - Il vettore della parola bersaglio è la media degli stati dell'ultimo strato sulle unità della parola.
   - La similarità è il coseno; la soglia si fissa sulla parte di sviluppo.
   - Si riporta l'accuratezza sul test.
   - Si misura anche sui modelli di T2 e T3a, come prova esplorativa.
   - Licenza da verificare prima dell'uso nel paper.
3. **STS-B dopo la sola fase 1** (E-fatt contro E-orig ed E-ridotto senza addestramento): quanto dell'originale si conserva cambiando solo l'ingresso.
4. Sonde UD come in T2, solo come riferimento: E-fatt ha i tratti nell'ingresso.
5. Benchmark della fase 1, se la revisione è chiusa.

## Criterio C (fissato prima)

Confronto E-fatt contro E-ridotto, entrambi dopo la fase 2, su STS-B test, media di 3 semi.

- **Vantaggio:** E-fatt ≥ E-ridotto + 1 punto, e su MRR@10 E-fatt non perde più di 1 punto.
  → Si prepara il modello per la pubblicazione (modello + analizzatore, Hugging Face) e si passa alla seconda base di conferma (`paraphrase-multilingual-MiniLM-L12-v2`, stessa architettura).
- **Parità:** differenza entro ±1 punto.
  → L'ingresso fattorizzato non costa qualità ma neanche ne aggiunge su STS-B. Il paper riporta WiC e MRR@10 come elementi a favore o contro, senza presentarli come prova del vantaggio.
- **Svantaggio:** E-fatt < E-ridotto − 1 punto.
  → Il trasferimento in questa forma non funziona: si riporta così. Il fallimento della fase 1 si distingue da quello dell'ingresso guardando la misura 3.

Perché 1 punto: è la soglia di T3a, con lo stesso ragionamento sul rumore tra semi. La deviazione tra semi va riportata. Se supera 1 punto, la soglia è troppo stretta e lo si dichiara.

### Rapporto con il criterio A di T3a

T3c parte dopo l'esito di T3a qualunque esso sia, perché risponde a un'altra domanda: l'ingresso si può innestare su un modello già addestrato?
- Se in T3a vince la fattorizzata solo lemma (prima e seconda condizione vere), si aggiunge **E-fatt-lemma** (stesso ingresso senza UPOS e tratti), con 3 semi.
- Se la prima condizione di T3a è falsa, T3c si fa comunque, ma nel paper resta un esperimento sull'innesto, non una conferma del vantaggio.

## Calcolo (stima, da confermare con una prova breve)

| Passo | Mac (ore) | H100 PCIe, RunPod (ore) |
| --- | --- | --- |
| Prove del tasso, fase 1 (3 × 1.000 passi) | 1,5 | 0,3 |
| Fase 1, 3 semi | 6-9 | 1,5-2,5 |
| Fase 2, 6 addestramenti | 3 | 1 |
| Misure (STS-B, WiC, MRR@10 su circa 10 modelli) | 5-8 | 1,5-2,5 |
| **Totale** | **circa 16-22** | **circa 5-6 (circa 15-20 $)** |

Decisione del 28 dic 2026: tutto il calcolo sul computer locale, niente GPU a noleggio. Si lancia a T3a finito, per non sovrapporsi.

## Rischi dichiarati

- Il corpo di e5 è stato addestrato su token multilingui: anche con l'allineamento potrebbe non sfruttare bene lemmi e tratti. La misura 3 lo mostra.
- Il maestro della fase 1 è E-orig: lo studente impara a imitarlo, difetti compresi. Superarlo è possibile solo grazie alla fase 2.
- La fase 2 con 200.000 coppie mMARCO potrebbe anche **abbassare** STS-B per entrambi rispetto all'originale. Il confronto resta valido perché il trattamento è identico, ma va riportato.
- E-fatt richiede Stanza a ogni uso: va dichiarato il costo in velocità rispetto a E-ridotto.
- WiC e i dataset EVALITA hanno licenze da verificare.

## Deviazioni

- **29 dic 2026, sonde UD omesse.** La misura secondaria 4 (sonde UD su E-fatt) non si fa nella prima versione del paper. Motivo: era prevista solo come riferimento e, con parte del discorso e tratti nell'ingresso, il risultato sarebbe falsato come in T2. Le altre misure e il criterio C sono invariati. Nel paper va detto che le sonde non sono state misurate su T3c.

## Precisazioni di implementazione (28 dic 2026, prima di ogni addestramento)

Codice: `t3/t3c.py` (comandi `prepara`, `fase1`, `fase2`, `misura`) e `t3/lancia_t3c.py` (tutto in fila, a T3a finito).
- Prefissi di e5 come nell'originale: `query: ` per STS-B e per le domande di mMARCO, `passage: ` per i passaggi (addestramento e MRR@10). E-fatt non ha prefissi.
- Fase 1: perdita = (1 − coseno) + errore quadratico medio, senza pesi; corpo congelato e senza dropout; AdamW (0,9; 0,98), weight decay 0,01, 6% di riscaldamento e discesa lineare come in T2. Le parole troncate in uno dei due modelli non entrano nel termine (b). Una passata = 4.343 passi.
- Fase 2: come `t2/embedding.py` (10% di riscaldamento, clip 1, bf16), tasso 2e-5; testi dei modelli a token troncati a 256 token.
- Controlli sulle prove brevi: maestro e studente hanno le stesse parole nel 100% degli esempi di addestramento; E-orig misurato con questo codice dà 78,22 su STS-B test (78,21 con sentence-transformers), E-ridotto 78,27 (78,26).
- WiC (29 dic 2026): licenza verificata, nessuna esplicita; si è deciso di usarlo solo per la valutazione (`fonti.md`). Codice `t3/wic.py`: dati dal repository originale, parola bersaglio = parola separata da spazi (nei dati il bersaglio è sempre una parola intera), modelli e5 a token con prefisso `query: `, soglia con l'accuratezza più alta sulla dev. Provato su 5 modelli il 29 dic.
