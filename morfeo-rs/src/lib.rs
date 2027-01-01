//! Compiled MORFEO v3: from text to the identifiers of the factored input (lemma, UPOS, features, capitalisation).
//! Reproduces t3/morfeo_v3.py (Compilatore.token) and t2/prepara.py (codifica_fatt) exactly: same outputs,
//! verified with t3/verifica_rust_v3.py. Character classes follow Python's definitions (str.isalpha, re \w, \d, \s).

use std::collections::HashMap;
use unicode_general_category::{get_general_category, GeneralCategory as G};
use unicode_normalization::UnicodeNormalization;

pub const N_HASH: u32 = 8_000;
pub const MAX_NGRAMMI: usize = 24;
pub const MAX_TRATTI: usize = 10;

// ------------------------------------------------------------ character classes as in Python

fn py_alpha(c: char) -> bool {
    matches!(get_general_category(c), G::UppercaseLetter | G::LowercaseLetter | G::TitlecaseLetter | G::ModifierLetter | G::OtherLetter)
}
fn py_decimal(c: char) -> bool {
    get_general_category(c) == G::DecimalNumber
}
/// re \w on str: isalnum() or '_'
fn py_word(c: char) -> bool {
    c == '_' || py_alpha(c) || matches!(get_general_category(c), G::DecimalNumber | G::LetterNumber | G::OtherNumber)
}
/// re \s and str.isspace(): White_Space plus the ASCII separators \x1c-\x1f
fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}
fn py_title(c: char) -> bool {
    get_general_category(c) == G::TitlecaseLetter
}
/// str.islower()
fn py_islower(s: impl Iterator<Item = char>) -> bool {
    let mut cased = false;
    for c in s {
        if c.is_uppercase() || py_title(c) {
            return false;
        }
        if c.is_lowercase() {
            cased = true;
        }
    }
    cased
}
/// str.isupper()
fn py_isupper(s: impl Iterator<Item = char>) -> bool {
    let mut cased = false;
    for c in s {
        if c.is_lowercase() || py_title(c) {
            return false;
        }
        if c.is_uppercase() {
            cased = true;
        }
    }
    cased
}

// ------------------------------------------------------------ text repair

fn moji(c: char) -> bool {
    let u = c as u32;
    (0x80..=0xbf).contains(&u)
        || [0x152, 0x153, 0x160, 0x161, 0x178, 0x17d, 0x17e, 0x192, 0x2c6, 0x2dc, 0x20ac, 0x2122].contains(&u)
        || (0x2013..=0x203a).contains(&u)
        || (0xa0..=0xff).contains(&u)
}

fn cp1252(s: &[char]) -> Option<Vec<u8>> {
    const ALTI: [(u32, u8); 27] = [
        (0x20ac, 0x80), (0x201a, 0x82), (0x192, 0x83), (0x201e, 0x84), (0x2026, 0x85), (0x2020, 0x86), (0x2021, 0x87),
        (0x2c6, 0x88), (0x2030, 0x89), (0x160, 0x8a), (0x2039, 0x8b), (0x152, 0x8c), (0x17d, 0x8e), (0x2018, 0x91),
        (0x2019, 0x92), (0x201c, 0x93), (0x201d, 0x94), (0x2022, 0x95), (0x2013, 0x96), (0x2014, 0x97), (0x2dc, 0x98),
        (0x2122, 0x99), (0x161, 0x9a), (0x203a, 0x9b), (0x153, 0x9c), (0x17e, 0x9e), (0x178, 0x9f),
    ];
    s.iter()
        .map(|&c| {
            let u = c as u32;
            if u < 0x80 || (0xa0..=0xff).contains(&u) {
                Some(u as u8)
            } else {
                ALTI.iter().find(|x| x.0 == u).map(|x| x.1)
            }
        })
        .collect()
}

fn latin1(s: &[char]) -> Option<Vec<u8>> {
    s.iter().map(|&c| if (c as u32) < 0x100 { Some(c as u32 as u8) } else { None }).collect()
}

/// UTF-8 read as cp1252 or latin-1 (up to three times): re-decode as long as possible.
fn uno(mut s: Vec<char>) -> Vec<char> {
    for _ in 0..3 {
        let dec = |b: Option<Vec<u8>>| b.and_then(|b| String::from_utf8(b).ok());
        let s2: Vec<char> = match dec(cp1252(&s)).or_else(|| dec(latin1(&s))) {
            Some(x) => x.chars().collect(),
            None => break,
        };
        if s2 == s {
            break;
        }
        s = s2;
    }
    s
}

pub fn ripara(t: &str) -> String {
    let c: Vec<char> = t.chars().collect();
    let mut out: Vec<char> = Vec::with_capacity(c.len());
    let mut i = 0;
    while i < c.len() {
        if matches!(c[i], 'Ã' | 'Â' | 'â') && i + 1 < c.len() && moji(c[i + 1]) {
            let mut j = i + 1;
            while j < c.len() && moji(c[j]) {
                j += 1;
            }
            out.extend(uno(c[i..j].to_vec()));
            i = j;
        } else {
            out.push(c[i]);
            i += 1;
        }
    }
    out.into_iter().filter(|&x| !('\u{80}'..='\u{9f}').contains(&x)).nfc().collect()
}

// ------------------------------------------------------------ pre-tokenizer

/// PRE2 = \d+(?:[.,]\d+)*|\w+['’]|\w+(?:-\w+)*|([^\w\s])\1*  : (start, end) spans in characters
pub fn pre_tokenizza(c: &[char]) -> Vec<(usize, usize)> {
    let n = c.len();
    let corsa = |mut j: usize, f: fn(char) -> bool| {
        while j < n && f(c[j]) {
            j += 1;
        }
        j
    };
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let x = c[i];
        let fine = if py_decimal(x) {
            let mut j = corsa(i, py_decimal);
            while j + 1 < n && (c[j] == '.' || c[j] == ',') && py_decimal(c[j + 1]) {
                j = corsa(j + 1, py_decimal);
            }
            j
        } else if py_word(x) {
            let j = corsa(i, py_word);
            if j < n && (c[j] == '\'' || c[j] == '’') {
                j + 1
            } else {
                let mut j = j;
                while j + 1 < n && c[j] == '-' && py_word(c[j + 1]) {
                    j = corsa(j + 1, py_word);
                }
                j
            }
        } else if !py_space(x) {
            let mut j = i + 1;
            while j < n && c[j] == x {
                j += 1;
            }
            j
        } else {
            i += 1;
            continue;
        };
        out.push((i, fine));
        i = fine;
    }
    out
}

// ------------------------------------------------------------ table

/// lemma, UPOS, features
type Analisi = (String, String, String);

/// Backoff for unseen pairs: class of the neighbour -> type of analysis -> score.
#[derive(serde::Deserialize)]
struct Generici {
    prima: HashMap<String, HashMap<String, i32>>,
    dopo: HashMap<String, HashMap<String, i32>>,
}

#[derive(serde::Deserialize)]
struct FileTabella {
    tabella: HashMap<String, u32>,
    minuscole: HashMap<String, u32>,
    omografi: HashMap<String, (Vec<u32>, Vec<i32>)>,
    prima: Vec<(String, String, Vec<i32>)>,
    dopo: Vec<(String, String, Vec<i32>)>,
    generici: Generici,
    tronchi: HashMap<String, Analisi>,
    code: HashMap<String, (Vec<String>, Vec<Analisi>)>,
    lemmi: Vec<String>,
    tratti: Vec<String>,
    upos: Vec<String>,
    voci: Vec<(Vec<String>, Vec<(String, String, String)>)>,
}

/// A syntactic word: form, lemma, UPOS, features ("A=b|C=d").
pub type Parola = (String, String, String, String);

#[derive(Default, Debug, Clone, PartialEq)]
pub struct Codifica {
    pub lemma: Vec<i64>,
    pub oov: Vec<i64>,
    pub upos: Vec<i64>,
    pub tratti: Vec<[i64; MAX_TRATTI]>,
    pub maiuscole: Vec<i64>,
    pub parola: Vec<i64>,
}

pub struct Morfeo {
    tabella: HashMap<String, u32>,
    minuscole: HashMap<String, u32>,
    omografi: HashMap<String, (Vec<u32>, Vec<i32>)>,
    prima: HashMap<(String, String), Vec<i32>>,
    dopo: HashMap<(String, String), Vec<i32>>,
    generici: Generici,
    tronchi: HashMap<String, Analisi>,
    code: HashMap<String, (Vec<String>, Vec<Analisi>)>,
    voci: Vec<(Vec<String>, Vec<(String, String, String)>)>,
    id_lemma: HashMap<String, i64>,
    id_tratto: HashMap<String, i64>,
    id_upos: HashMap<String, i64>,
    id_oov: HashMap<String, i64>,
    oov: Vec<Vec<u32>>,
}

fn maiuscole(s: &str) -> i64 {
    let lettere: Vec<char> = s.chars().filter(|&c| py_alpha(c)).collect();
    if lettere.is_empty() || py_islower(s.chars()) {
        return 0;
    }
    if lettere.len() > 1 && py_isupper(s.chars()) {
        return 2;
    }
    if py_isupper(std::iter::once(lettere[0])) && (lettere.len() == 1 || py_islower(lettere[1..].iter().copied())) {
        return 1;
    }
    3
}

/// Type of an analysis: UPOS and non-finite verb form of its first word.
fn tipo(a: &Analisi) -> String {
    match a.2.split('|').find(|x| x.starts_with("VerbForm=") && *x != "VerbForm=Fin") {
        Some(x) => format!("{}:{}", a.1, &x[9..]),
        None => a.1.clone(),
    }
}

pub fn ngrammi(lemma: &str) -> Vec<u32> {
    let s: Vec<char> = format!("<{lemma}>").chars().collect();
    let mut g = Vec::new();
    for n in [3, 4, 5] {
        for i in 0..(s.len() + 1).saturating_sub(n) {
            g.push(crc32fast::hash(s[i..i + n].iter().collect::<String>().as_bytes()) % N_HASH);
        }
    }
    g.truncate(MAX_NGRAMMI);
    g
}

impl Morfeo {
    pub fn carica(percorso: &str) -> Result<Self, String> {
        let testo = std::fs::read_to_string(percorso).map_err(|e| format!("{percorso}: {e}"))?;
        let f: FileTabella = serde_json::from_str(&testo).map_err(|e| e.to_string())?;
        let indice = |v: &[String], da: i64| v.iter().enumerate().map(|(i, x)| (x.clone(), i as i64 + da)).collect();
        Ok(Morfeo {
            tabella: f.tabella,
            minuscole: f.minuscole,
            omografi: f.omografi,
            generici: f.generici,
            tronchi: f.tronchi,
            code: f.code,
            prima: f.prima.into_iter().map(|(a, b, v)| ((a, b), v)).collect(),
            dopo: f.dopo.into_iter().map(|(a, b, v)| ((a, b), v)).collect(),
            id_lemma: indice(&f.lemmi, 0),
            id_tratto: indice(&f.tratti, 1),
            id_upos: indice(&f.upos, 0),
            voci: f.voci,
            id_oov: HashMap::new(),
            oov: Vec::new(),
        })
    }

    fn cerca(&self, s: &str) -> Option<u32> {
        if let Some(&v) = self.tabella.get(s).or_else(|| self.minuscole.get(&s.to_lowercase())) {
            return Some(v);
        }
        let mut cs = s.chars();
        let primo = cs.next()?;
        if s.chars().count() > 1 && cs.all(|c| c == primo) {
            return self.tabella.get(&primo.to_string()).copied(); // run of identical symbols
        }
        None
    }

    /// Adds the scores of one neighbour: those of the pair if seen, otherwise those of the neighbour's class.
    fn somma(&self, p: &mut [i32], voci: &[u32], coppia: Option<&Vec<i32>>, gen: &HashMap<String, HashMap<String, i32>>, w: &str, prima: bool) {
        if let Some(x) = coppia {
            p.iter_mut().zip(x).for_each(|(a, b)| *a += b);
            return;
        }
        let classe = match self.minuscole.get(w) {
            None => w.to_string(),
            Some(&k) => {
                let an = &self.voci[k as usize].1;
                let (l, u, _) = if prima { &an[an.len() - 1] } else { &an[0] };
                if ["AUX", "DET", "ADP", "PRON", "SCONJ", "CCONJ", "PUNCT"].contains(&u.as_str()) { format!("{u}:{l}") } else { u.clone() }
            }
        };
        if let Some(g) = gen.get(&classe) {
            for (a, &v) in p.iter_mut().zip(voci) {
                *a += g.get(&tipo(&self.voci[v as usize].1[0])).copied().unwrap_or(0);
            }
        }
    }

    /// Verb with clitics not in the table: known truncated infinitive or gerund + known clitic group.
    fn dividi(&self, s: &str) -> Option<Vec<Parola>> {
        let c: Vec<char> = s.chars().collect();
        let b: Vec<char> = s.to_lowercase().chars().collect();
        if b.len() != c.len() {
            return None;
        }
        for i in (3..(b.len() + 1).saturating_sub(2)).rev() {
            let Some(t) = self.tronchi.get(&b[..i].iter().collect::<String>()) else { continue };
            let Some((forme, an)) = self.code.get(&b[i..].iter().collect::<String>()) else { continue };
            let mut out = vec![(c[..i].iter().collect(), t.0.clone(), t.1.clone(), t.2.clone())];
            let mut j = i;
            for (f, (l, u, t)) in forme.iter().zip(an) {
                let n = f.chars().count();
                out.push((c[j..j + n].iter().collect(), l.clone(), u.clone(), t.clone()));
                j += n;
            }
            return Some(out);
        }
        None
    }

    /// Tokens in Stanza's format (text, start, end, words); the text is repaired here, as in Compilatore.token.
    pub fn token(&self, testo: &str) -> Vec<(String, usize, usize, Vec<Parola>)> {
        let c: Vec<char> = ripara(testo).chars().collect();
        let ss: Vec<(String, usize, usize)> = pre_tokenizza(&c).into_iter().map(|(a, b)| (c[a..b].iter().collect(), a, b)).collect();
        let mut out = Vec::with_capacity(ss.len());
        for (i, (s, a, b)) in ss.iter().enumerate() {
            let v = match self.omografi.get(s) {
                None => self.cerca(s),
                Some((voci, base)) => {
                    let w1 = if i > 0 { ss[i - 1].0.to_lowercase() } else { "<s>".into() };
                    let w2 = if i + 1 < ss.len() { ss[i + 1].0.to_lowercase() } else { "</s>".into() };
                    let mut p = base.clone();
                    self.somma(&mut p, voci, self.prima.get(&(w1.clone(), s.clone())), &self.generici.prima, &w1, true);
                    self.somma(&mut p, voci, self.dopo.get(&(s.clone(), w2.clone())), &self.generici.dopo, &w2, false);
                    let mut k = 0; // first maximum
                    for (q, x) in p.iter().enumerate() {
                        if *x > p[k] {
                            k = q;
                        }
                    }
                    Some(voci[k])
                }
            };
            let ws = match v {
                None => self.dividi(s).unwrap_or_else(|| vec![(s.clone(), s.to_lowercase(), "_".into(), String::new())]),
                Some(k) => {
                    let (forme, an) = &self.voci[k as usize];
                    forme.iter().zip(an).map(|(f, (l, u, t))| (f.clone(), l.clone(), u.clone(), t.clone())).collect()
                }
            };
            out.push((s.clone(), *a, *b, ws));
        }
        out
    }

    /// Like morfeo_v3.codifica for one text: space-separated words on the repaired text, tokens on the text repaired
    /// again (Compilatore.token repairs in turn). New out-of-vocabulary lemmas go into the n-gram table.
    pub fn codifica(&mut self, testo: &str) -> Codifica {
        let t = ripara(testo);
        let c: Vec<char> = t.chars().collect();
        let inizi: Vec<usize> = (0..c.len()).filter(|&i| !py_space(c[i]) && (i == 0 || py_space(c[i - 1]))).collect();
        let mut col = Codifica::default();
        let mut iw = 0usize;
        for (_, a0, _, ws) in self.token(&t) {
            while iw + 1 < inizi.len() && inizi[iw + 1] <= a0 {
                iw += 1;
            }
            for (forma, lemma, up, ft) in ws {
                let l = if lemma.is_empty() { forma.to_lowercase() } else { lemma.to_lowercase() };
                let i = *self.id_lemma.get(&l).unwrap_or(&1);
                let mut o = -1;
                if i == 1 {
                    if !self.id_oov.contains_key(&l) {
                        self.id_oov.insert(l.clone(), self.oov.len() as i64);
                        self.oov.push(ngrammi(&l));
                    }
                    o = self.id_oov[&l];
                }
                let mut fs = [0i64; MAX_TRATTI];
                if !ft.is_empty() {
                    for (k, f) in ft.split('|').take(MAX_TRATTI).enumerate() {
                        fs[k] = *self.id_tratto.get(f).unwrap_or(&0);
                    }
                }
                let up = if up.is_empty() { "_".to_string() } else { up };
                col.lemma.push(i);
                col.oov.push(o);
                col.upos.push(*self.id_upos.get(&up).unwrap_or(&0));
                col.tratti.push(fs);
                col.maiuscole.push(maiuscole(&forma));
                col.parola.push(iw as i64);
            }
        }
        col
    }

    /// N-gram table of out-of-vocabulary lemmas (rows of MAX_NGRAMMI, N_HASH = empty), as in prepara.tabella_oov.
    pub fn tabella_oov(&self) -> Vec<Vec<u32>> {
        let mut t: Vec<Vec<u32>> = self.oov.iter().map(|g| {
            let mut r = g.clone();
            r.resize(MAX_NGRAMMI, N_HASH);
            r
        }).collect();
        if t.is_empty() {
            t.push(vec![N_HASH; MAX_NGRAMMI]);
        }
        t
    }

    pub fn azzera_oov(&mut self) {
        self.id_oov.clear();
        self.oov.clear();
    }
}

// ------------------------------------------------------------ Python module

mod py {
    use super::*;
    use pyo3::exceptions::PyIOError;
    use pyo3::prelude::*;
    use pyo3::types::PyDict;

    #[pyclass(name = "Morfeo")]
    struct PyMorfeo(Morfeo);

    #[pymethods]
    impl PyMorfeo {
        #[new]
        fn new(percorso: &str) -> PyResult<Self> {
            Morfeo::carica(percorso).map(PyMorfeo).map_err(PyIOError::new_err)
        }
        /// dict with the lists lemma, oov, upos, tratti (rows of 10), maiuscole, parola
        fn codifica<'py>(&mut self, py: Python<'py>, testo: &str) -> PyResult<Bound<'py, PyDict>> {
            let c = self.0.codifica(testo);
            let d = PyDict::new(py);
            d.set_item("lemma", c.lemma)?;
            d.set_item("oov", c.oov)?;
            d.set_item("upos", c.upos)?;
            d.set_item("tratti", c.tratti.iter().map(|r| r.to_vec()).collect::<Vec<_>>())?;
            d.set_item("maiuscole", c.maiuscole)?;
            d.set_item("parola", c.parola)?;
            Ok(d)
        }
        fn token(&self, testo: &str) -> Vec<(String, usize, usize, Vec<Parola>)> {
            self.0.token(testo)
        }
        fn tabella_oov(&self) -> Vec<Vec<u32>> {
            self.0.tabella_oov()
        }
        fn azzera_oov(&mut self) {
            self.0.azzera_oov()
        }
    }

    #[pyfunction(name = "ripara")]
    fn py_ripara(t: &str) -> String {
        super::ripara(t)
    }

    #[pymodule]
    fn morfeo(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_class::<PyMorfeo>()?;
        m.add_function(wrap_pyfunction!(py_ripara, m)?)?;
        Ok(())
    }
}

#[cfg(test)]
mod test {
    use super::*;
    #[test]
    fn pre_tokenizzatore_e_riparazione() {
        let c: Vec<char> = "Lo stato, l'anno 1.234,5 ------- e-mail".chars().collect();
        let s: Vec<String> = pre_tokenizza(&c).iter().map(|&(a, b)| c[a..b].iter().collect()).collect();
        assert_eq!(s, ["Lo", "stato", ",", "l'", "anno", "1.234,5", "-------", "e-mail"]);
        assert_eq!(ripara("perchÃ© Ã¨"), "perché è");
        assert_eq!(maiuscole("Roma"), 1);
        assert_eq!(maiuscole("ONU"), 2);
        assert_eq!(maiuscole("iPhone"), 3);
        assert_eq!(maiuscole("casa"), 0);
    }
}
