# T2: pilota sul Mac

**Stato: approvato il 26 dicembre 2026.** Dopo l'approvazione non si cambia: ogni deviazione si scrive in fondo, con data e motivo.

## Domanda

A parità di corpo del modello, dati, parametri e passi, un ingresso fattorizzato (radice + tratti + clitici) dà vettori di frase almeno buoni quanto quelli dei tokenizzatori statistici, in italiano?

T2 è un pilota: decide se vale la pena di spendere per T3 (modelli più grandi su GPU), non se l'ipotesi è vera. Modelli così piccoli resteranno molto sotto BGE-M3 e mE5: il confronto vale solo tra le varianti.

## Varianti

Tutte con 32.000 voci d'ingresso, addestrate sullo stesso corpus.

| Variante | Ingresso | A cosa serve |
| --- | --- | --- |
| **BPE** | BPE da 32k, NFC, `Metaspace`, con maiuscole | riferimento |
| **Unigram** | Unigram da 32k, stesse impostazioni | riferimento forte: in altre lingue batte BPE (Vemula et al.) |
| **BPE morfologico** | BPE da 32k addestrato su parole già divise: clitici separati (Stanza + `t1/clitici.py`) e confine tra tema e desinenza, dove forma e lemma si separano (`mangi|avo` da *mangiare*), solo per verbi, nomi e aggettivi | mostra se basta tagliare meglio, senza fattorizzare |
| **Fattorizzata** (la proposta) | una posizione per parola di Stanza; vettore = radice + parte del discorso + somma dei tratti + maiuscole | la proposta |

**Dettagli della variante fattorizzata.**
- Radice: i 24.000 lemmi più frequenti del corpus, in minuscolo.
- Le altre radici passano da un ripiego: media di vettori di n-grammi di caratteri (3-5) del lemma, in 8.000 contenitori (hash).
- Un vettore per ciascuno dei circa 150 valori dei tratti UD (`Tense=Fut`, `Number=Plur`, ...), uno per la parte del discorso e uno per le maiuscole (minuscolo, iniziale maiuscola, tutto maiuscolo, misto). Si sommano.
- Totale: circa 32.150 righe, quanto le 32.000 di BPE.

**Rimandata a T3: la variante a caratteri.** Con le stesse parole per esempio, le sequenze diventano circa 5 volte più lunghe. Servirebbe anche un'architettura diversa (riduzione della sequenza, come CANINE) e sul Mac costerebbe da sola più di tutte le altre insieme.

## Dati

- **Corpus:** Wikipedia italiana (dump 20231101), 50 milioni di parole di addestramento e 0,5 milioni di convalida, articoli interi scelti a caso con seme fisso. Nessuna frase dei test viene da Wikipedia.
- **Analisi:** Stanza + separatore di clitici, come scelto in T1, su tutto il corpus. Circa 6 ore, sotto `caffeinate -i`.
- **Tokenizzatori:** BPE, Unigram e BPE morfologico si riaddestrano sul corpus di T2. Quelli di T0 non si riusano.

## Addestramento (uguale per tutte)

- **Corpo:** BERT, 8 strati, 512 dimensioni, 8 teste, 2048 nel feed-forward, circa 25M parametri escluso l'ingresso.
- **Esempi:** pezzi di 96 parole consecutive (parole separate da spazi nel testo). Massimo 256 token: si riporta quanti esempi superano il limite.
- **Obiettivo:** mascheramento del 15% delle parole intere, 80/10/10, in tutte le varianti.
  - Per BPE, Unigram e BPE morfologico il modello predice i token della parola.
  - Per la fattorizzata predice lemma (24k + sconosciuto), parte del discorso e ogni tratto. La perdita è la somma di tre termini: lemma, parte del discorso e media sui tratti.
  - Le perdite non sono confrontabili tra varianti: non si usano per il confronto.
- **Ottimizzazione:** AdamW (0,9 / 0,98), weight decay 0,01, lotti di 128 esempi, bf16, 4 passate sul corpus (200M parole viste, circa 16.000 passi), 6% di riscaldamento e discesa lineare.
- **Tasso di apprendimento:** per ogni variante si sceglie tra 3e-4 e 6e-4, con prove di 2.000 passi e seme 0, in base alla perdita di convalida della variante stessa.
- **Semi:** 3 per variante. In tutto 12 addestramenti.
- **Costo:** si riportano tempo e token elaborati. La variante fattorizzata elabora meno posizioni per parola: il confronto principale è a parità di parole viste, non di calcolo.

## Da encoder a modello di embedding (uguale per tutte)

- **Dati:** coppie domanda-passaggio da mMARCO italiano (Bonifacio et al.). 200.000 coppie fisse, 1 passata, perdita contrastiva con negativi nel lotto, media dei vettori delle parole, stessi iperparametri per tutte.
- La licenza di mMARCO va verificata prima dell'uso: MS MARCO è per sola ricerca non commerciale.

## Misure

1. **Principale, per la decisione:** correlazione di Spearman su STS-B italiano (test di `stsb_multi_mt`), media dei 3 semi. Licenza da verificare prima dell'uso.
2. **Benchmark della fase 1:** le quattro condizioni, appena la revisione è chiusa e il protocollo della fase 1 lo permette. Si riportano conflitto e pari-vicino, per morfologia e controllo. In T2 è esplorativo: le soglie di S1 e S2 valgono per i modelli della fase 1.
3. **Esplorative:**
   - le 100 terzine della v1 della fase 0;
   - sonde su UD (parte del discorso e tratti da strati congelati). Sulla fattorizzata la sonda è falsata, perché i tratti sono nell'ingresso: si riporta, ma non si confronta;
   - variante fattorizzata con 64.000 voci (48k lemmi + 16k contenitori), 1 seme, se resta tempo.
4. **Sempre:** per ogni addestramento tempo, curva di perdita e divergenze.

## Criterio per passare a T3, fissato prima

La variante fattorizzata **non è chiaramente peggiore** se, su STS-B italiano, la media dei suoi 3 semi è almeno quella del migliore tra BPE e Unigram meno 2 punti. Serve anche che nessuno dei suoi addestramenti diverga.

- Se è non peggiore: si passa a T3. Le soglie di T3 si fissano prima di T3, sulla base di T2.
- Altrimenti: niente T3 con questa forma. Si riporta il risultato e si valuta se cambiare la proposta. Il cambio va motivato e la nuova versione si prova su dati nuovi.
- Il BPE morfologico si riporta sempre. Se batte la fattorizzata, va detto: vorrebbe dire che basta tagliare meglio.

## Tempi stimati sul Mac (M5 Pro, 64 GB)

| Passo | Ore |
| --- | --- |
| Analisi del corpus con Stanza | circa 6 |
| Scelta del tasso di apprendimento (8 prove brevi) | circa 3 |
| 12 addestramenti, da 1,5 a 2,5 ore ciascuno | circa 25 |
| 12 passaggi a modello di embedding e misure | circa 4 |
| Totale | circa 38, su più giorni |

Le ore crescono se il Mac viene usato per altro durante gli addestramenti. Tutti i processi lunghi partono sotto `caffeinate -i`.

Il lavoro si divide in più notti: ogni addestramento è indipendente, salva un checkpoint ogni 1.000 passi e riprende da lì se si interrompe. L'analisi del corpus procede a blocchi salvati uno per uno. Riprendere da un checkpoint non cambia il protocollo.

## Fonti nuove da registrare in `fonti.md`

mMARCO, STS-B / `stsb_multi_mt`, BERT (Devlin et al. 2019), whole word masking, CANINE (`clark2022canine`, già in bib), KinyaBERT per la predizione fattorizzata.

## Deviazioni

- **26 dic 2026, analizzatore v2 (approvata).** Il corpus si analizza con `analizzatore.crea(correzioni=True)` invece che con la versione T1b. Motivo: sulla convalida di Wikipedia Stanza divideva per errore forme come `diversi` → `diver|si`, e la regola divideva nomi propri come `Berti`. Correzione e misure su UD in `t1/protocollo.md`, sezione T1c. Clitici invariati, meno divisioni sbagliate.
- **26 dic 2026, CPU senza oneDNN per Stanza.** Con oneDNN le LSTM di Stanza falliscono sui lotti grandi. Senza, la CPU è più veloce della GPU del Mac (circa 1.800 contro 800 parole/s per processo). Cambia la velocità, non l'analisi.
- **26 dic 2026, chiarimento dell'esempio del BPE morfologico.** La regola, "confine tra tema e desinenza, dove forma e lemma si separano", applicata a *mangiavo* / *mangiare* dà `mangia|vo`, non `mangi|avo` come diceva l'esempio. La regola resta quella scritta, era sbagliato l'esempio. Altri esempi: `Vo|glio` (*volere*), `cas|e` (*casa*).
- **26 dic 2026, precisazioni sul passaggio a modello di embedding (prima di qualsiasi risultato).** Il protocollo diceva "stessi iperparametri per tutte" senza fissarli. Valori scelti prima dei risultati, uguali per tutte le varianti (`t2/embedding.py`): traduzione Google di mMARCO, primo passaggio positivo di 200.000 domande distinte estratte con seme 0 dalle terne `triples.train.ids.small`; testi troncati alle prime 96 parole (come gli esempi del pre-addestramento) e a 254 posizioni; lotto 128, AdamW lr 5e-5, weight decay 0,01, 10% di riscaldamento e discesa lineare, scala 20 (temperatura 0,05), bf16. Media sulle posizioni con la maschera di attenzione, [CLS] e [SEP] compresi. Seme del passaggio uguale a quello del pre-addestramento. STS-B si misura anche prima del passaggio (esplorativo) e sulla parte dev; la misura principale resta il test dopo il passaggio. mMARCO e STS-B si analizzano con lo stesso analizzatore del corpus, necessario per la fattorizzata e il BPE morfologico.
- **26 dic 2026, tasso di apprendimento.** Le prove hanno scelto 6e-4 per tutte le varianti (`t2/risultati-tasso.txt`). È il valore più alto della griglia: un tasso più alto potrebbe essere migliore per qualcuna. Non si estende la griglia; si riporta come limite.
- **28 dic 2026, precisazioni sulle misure esplorative (prima di vederne i risultati).** Terzine v1: si usano i modelli di embedding (`emb.pt`), vittoria se cos(ancora, positivo) > cos(ancora, negativo), per gruppo e fenomeno, media dei 3 semi. Sonde UD: encoder pre-addestrati congelati (`finale.pt`), vettore di parola = media delle sue posizioni, strati 0-8; regressione logistica lineare addestrata su ISDT dev e misurata su ISDT test (non sul train, su cui è addestrato Stanza); attributi UPOS, Number, Gender, Person, Tense, Mood, VerbForm (valore o assente); solo le parole separate da spazi che sono un unico token UD e una sola parola sintattica. Si riportano ultimo strato, strato 0 e strato migliore (quest'ultimo scelto sul test, quindi ottimistico). Codice: `t2/dati_esplorative.py`, `t2/esplorative.py`.
