# T3d: MORFEO compilato (tabella al posto dell'analizzatore, al momento dell'uso)

**Stato: approvato il 29 dicembre 2026.** Dopo l'approvazione non si cambia: le deviazioni vanno in fondo, con data e motivo. T3a e T3c proseguono invariati.

## Perché

MORFEO usa Stanza e il separatore di clitici a ogni uso. Funziona, ma è centinaia di volte più lento di un tokenizzatore statistico (circa 2.400 parole/s). L'idea del 29 dic 2026 è inglobare l'analizzatore in MORFEO, "compilandolo" in una tabella forma → analisi.

**Cosa sappiamo già (misura esplorativa del 29 dic, `t3/tabella_stanza.py`, numeri in `t3/risultati-tabella.json`).** Sulla convalida di T2 la tabella copre il 98,4% dei token. Dà gli stessi lemmi di Stanza nel 97,3% dei token e la stessa analisi completa nel 93,5%. Va a 2,5 milioni di parole/s. Sono numeri visti prima di scrivere questo protocollo, e dicono solo che gli **ingressi** sono simili. Nessun modello di embedding è ancora stato misurato con la tabella: è la domanda di T3d.

**Domanda.** Un modello MORFEO addestrato con Stanza conserva la sua qualità se, al momento dell'uso, l'analisi viene dalla tabella?

## Cosa si fa

Nessun addestramento: si rimisurano i modelli MORFEO già addestrati, con gli stessi pesi (`emb.pt`), cambiando solo da dove viene l'analisi dei testi di prova.

### La tabella (fissata ora, non si modifica dopo l'approvazione)

- File: `t2/dati/enc/tabella_morfeo.pkl`, costruito il 29 dic 2026 dall'analisi di **addestramento** di T2 (Wikipedia, 50M parole). Nessun testo dei test entra nella sua costruzione.
- Per ogni forma (token di Stanza, testo esatto): l'analisi più frequente, cioè la divisione in parole (clitici, preposizioni articolate) con lemma, parte del discorso e tratti per ciascuna.

### Il codificatore compilato

1. **Pre-tokenizzazione** con un'espressione regolare (`t3/tabella_stanza.py`, `PRE`): numeri, parole con apostrofo finale, parole con trattini, singoli segni di punteggiatura. Sulla convalida riproduce il 97,4% dei token di Stanza.
2. **Ricerca** della forma esatta; se manca, della forma in minuscolo.
3. **Forma assente:** una sola unità, lemma = forma in minuscolo, che va agli n-grammi di ripiego come i lemmi fuori vocabolario di MORFEO. Parte del discorso `_`, nessun tratto.
4. Maiuscole, parola di appartenenza (indice della parola separata da spazi) e vocabolario dei lemmi sono quelli di MORFEO. Cambia solo la fonte dell'analisi.

Il codificatore si prova prima su testi di sviluppo (convalida di T2), non sui test.

### Modelli

- **Decisivi:**
  - E-fatt di T3c (3 semi);
  - la variante MORFEO di T3a indicata dal criterio A (fattorizzata o fattorizzata solo lemma, 3 semi).
- **Riportati:** tutti gli altri modelli MORFEO di T2 e T3a, ed E-fatt-lemma se T3c lo aggiunge.

### Misure

- **Decisiva:** STS-B italiano, test, media di 3 semi, con Stanza e con la tabella sugli stessi pesi.
- **Secondarie:**
  - MRR@10 su mMARCO dev, come in T3a;
  - WiC-ITA, solo valutazione, come in T3c;
  - copertura della tabella su ciascun test (STS-B e mMARCO sono fuori dal dominio di Wikipedia);
  - velocità del codificatore completo (pre-tokenizzazione, ricerca, identificatori), un processo, sulla convalida di T2, confrontata con BPE e Unigram (`t2/risultati-velocita.json`).

## Criterio D (fissato prima)

Per ciascuno dei due modelli decisivi: differenza tra Stanza e tabella, media di 3 semi.

- **Equivalente:** su STS-B test la tabella perde al massimo 1 punto, e su MRR@10 al massimo 1 punto.
  → Il paper presenta MORFEO compilato come versione d'uso: nessun analizzatore al momento dell'uso, velocità di un tokenizzatore. Titolo e abstract possono dirlo. Il modello d'uso (MORFEO-e5-small) si distribuisce con la tabella.
- **Non equivalente:** perde più di 1 punto su STS-B o su MRR@10.
  → Si riporta così. MORFEO resta legato all'analizzatore e la tabella è un risultato parziale. I rimedi (segnale di ambiguità per le forme ambigue, addestramento con la tabella) sono lavoro futuro, fuori dalla prima versione.

Perché 1 punto: è la soglia di T3a e T3c. Qui il confronto è sugli stessi pesi, quindi la variazione tra semi pesa meno; si riporta comunque.

Se i due modelli decisivi danno esiti diversi, si riportano entrambi e la versione d'uso segue l'esito di E-fatt.

## Calcolo

Pochi minuti a modello (codifica sulla CPU, misure come in T3a e T3c). Si fa man mano che i modelli sono pronti, senza fermare T3a e T3c.

## Rischi dichiarati

- È un accordo con Stanza, non con un'analisi corretta a mano: la tabella eredita gli errori di Stanza.
- La tabella sceglie sempre l'analisi più frequente: perde il contesto sulle forme ambigue (14% dei token, analisi completa giusta nel 70,9% di quei casi).
- Il modello è stato addestrato con Stanza e usato con la tabella: un eventuale calo misura anche questo disallineamento, non solo la qualità della tabella.
- Dominio: tabella costruita su Wikipedia. Su testi diversi, come le email, la copertura sarà più bassa e va misurata.
- Novità: tabelle forma → analisi esistono da tempo (Morph-it! stesso è un lessico di questo tipo). Il contributo non è la tabella in sé, ma un ingresso fattorizzato che sostituisce il tokenizzatore alla stessa velocità. Va scritto così nel paper, citando il lavoro precedente.

## Deviazioni

- **31 dic 2026, aggiunta esplorativa (non cambia il criterio D).** Dopo i risultati della tabella v1 (calo di MRR@10 sui modelli di T3a), si è deciso di correggere il pre-tokenizzatore e gli omografi prima di pubblicare il modello. Tabella v2 (`t3/morfeo_v2.py`): riparazione dei caratteri mal codificati, serie di simboli uguali come una sola unità, omografi con il token precedente/successivo, tabella con anche l'analisi delle coppie di addestramento di mMARCO. Sviluppata solo su testi di sviluppo (convalida di T2, primi 100 blocchi di mMARCO addestramento tenuti fuori dalla tabella); test misurati una sola volta (`t3/misura_v2.py`, file `v2.json`). Il criterio D si calcola sulla tabella v1 fissata qui; la v2 si riporta come esplorativa.

- **1 gen 2027, seconda revisione esplorativa (non cambia il criterio D).** Scritta prima dei risultati sui modelli. Una frase d'esempio ha mostrato errori della v2: omografi decisi da un solo token vicino ("perché lo stato" → pronome, "richiesti." → aggettivo) e verbi con clitici mai visti lasciati interi (`inviarglieli`). Si è deciso di correggerli prima di pubblicare il paper. Tabella v3 (`t3/morfeo_v3.py`): per gli omografi si sommano la frequenza delle analisi della forma, il token precedente e il successivo, con un ripiego sulla classe del vicino per le coppie mai viste; le forme mai viste si dividono se sono un infinito tronco o un gerundio noto più un gruppo di clitici noto. Variante scelta tra sei sui dati di sviluppo (accordo con Stanza come per la v2, più le parti di sviluppo di UD ISDT e VIT, annotate a mano; `t3/risultati-taratura-v3.json`). I test dei modelli erano già stati misurati con la v1 e la v2: con la v3 si misurano di nuovo una volta sola (`t3/misura_v3.py`, file `v3.json`), e il paper lo deve dire. La v3 si adotta per il modello distribuito qualunque sia l'esito su STS-B e MRR@10, purché non perda più di 0,5 punti rispetto alla v2 su nessuna delle due misure per MORFEO-e5-small con il solo allineamento.
