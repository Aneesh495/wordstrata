//! Irregular English inflection/lemmatization map and neoclassical plural rules.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Morphological inflection relationship between surface token and base citation form.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LemmaMapping {
    pub surface: String,
    pub lemma: String,
    pub pos_class: String,
    pub rule_family: String,
}

const IRREGULAR_VERBS: &[(&str, &str)] = &[
    ("am", "be"),
    ("are", "be"),
    ("is", "be"),
    ("was", "be"),
    ("were", "be"),
    ("been", "be"),
    ("being", "be"),
    ("has", "have"),
    ("had", "have"),
    ("having", "have"),
    ("does", "do"),
    ("did", "do"),
    ("done", "do"),
    ("went", "go"),
    ("gone", "go"),
    ("saw", "see"),
    ("seen", "see"),
    ("took", "take"),
    ("taken", "take"),
    ("came", "come"),
    ("knew", "know"),
    ("known", "know"),
    ("got", "get"),
    ("gotten", "get"),
    ("gave", "give"),
    ("given", "give"),
    ("found", "find"),
    ("thought", "think"),
    ("told", "tell"),
    ("became", "become"),
    ("left", "leave"),
    ("felt", "feel"),
    ("brought", "bring"),
    ("began", "begin"),
    ("begun", "begin"),
    ("kept", "keep"),
    ("held", "hold"),
    ("wrote", "write"),
    ("written", "write"),
    ("stood", "stand"),
    ("heard", "hear"),
    ("let", "let"),
    ("meant", "mean"),
    ("met", "meet"),
    ("ran", "run"),
    ("paid", "pay"),
    ("sat", "sit"),
    ("spoke", "speak"),
    ("spoken", "speak"),
    ("lay", "lie"),
    ("lain", "lie"),
    ("led", "lead"),
    ("grew", "grow"),
    ("grown", "grow"),
    ("lost", "lose"),
    ("fell", "fall"),
    ("fallen", "fall"),
    ("sent", "send"),
    ("built", "build"),
    ("understood", "understand"),
    ("drew", "draw"),
    ("drawn", "draw"),
    ("broke", "break"),
    ("broken", "break"),
    ("spent", "spend"),
    ("cut", "cut"),
    ("rose", "rise"),
    ("risen", "rise"),
    ("drove", "drive"),
    ("driven", "drive"),
    ("bought", "buy"),
    ("wore", "wear"),
    ("worn", "wear"),
    ("chose", "choose"),
    ("chosen", "choose"),
    ("taught", "teach"),
    ("caught", "catch"),
    ("sought", "seek"),
    ("fought", "fight"),
    ("forgot", "forget"),
    ("forgotten", "forget"),
    ("ate", "eat"),
    ("eaten", "eat"),
    ("flew", "fly"),
    ("flown", "fly"),
    ("sang", "sing"),
    ("sung", "sing"),
    ("swam", "swim"),
    ("swum", "swim"),
    ("threw", "throw"),
    ("thrown", "throw"),
    ("shook", "shake"),
    ("shaken", "shake"),
    ("froze", "freeze"),
    ("frozen", "freeze"),
    ("forgave", "forgive"),
    ("forgiven", "forgive"),
    ("stole", "steal"),
    ("stolen", "steal"),
    ("bore", "bear"),
    ("borne", "bear"),
    ("swore", "swear"),
    ("sworn", "swear"),
    ("tore", "tear"),
    ("torn", "tear"),
    ("woke", "wake"),
    ("woken", "wake"),
    ("struck", "strike"),
    ("stricken", "strike"),
];

const IRREGULAR_NOUNS_AND_ADJ: &[(&str, &str, &str)] = &[
    ("children", "child", "noun"),
    ("men", "man", "noun"),
    ("women", "woman", "noun"),
    ("mice", "mouse", "noun"),
    ("geese", "goose", "noun"),
    ("teeth", "tooth", "noun"),
    ("feet", "foot", "noun"),
    ("oxen", "ox", "noun"),
    ("people", "person", "noun"),
    ("indices", "index", "noun"),
    ("matrices", "matrix", "noun"),
    ("vertices", "vertex", "noun"),
    ("appendices", "appendix", "noun"),
    ("analyses", "analysis", "noun"),
    ("bases", "basis", "noun"),
    ("crises", "crisis", "noun"),
    ("diagnoses", "diagnosis", "noun"),
    ("hypotheses", "hypothesis", "noun"),
    ("parentheses", "parenthesis", "noun"),
    ("syntheses", "synthesis", "noun"),
    ("theses", "thesis", "noun"),
    ("phenomena", "phenomenon", "noun"),
    ("criteria", "criterion", "noun"),
    ("automata", "automaton", "noun"),
    ("media", "medium", "noun"),
    ("data", "datum", "noun"),
    ("memoranda", "memorandum", "noun"),
    ("alumni", "alumnus", "noun"),
    ("fungi", "fungus", "noun"),
    ("nuclei", "nucleus", "noun"),
    ("radii", "radius", "noun"),
    ("stimuli", "stimulus", "noun"),
    ("syllabi", "syllabus", "noun"),
    ("vertebrae", "vertebra", "noun"),
    ("antennae", "antenna", "noun"),
    ("better", "good", "adj"),
    ("best", "good", "adj"),
    ("worse", "bad", "adj"),
    ("worst", "bad", "adj"),
    ("further", "far", "adj"),
    ("furthest", "far", "adj"),
    ("elder", "old", "adj"),
    ("eldest", "old", "adj"),
];

/// Resolves an arbitrary single word token via curated irregular morphology and neoclassical plural rules.
pub fn resolve_irregular_or_classical_lemma(surface: &str) -> Option<LemmaMapping> {
    let w = surface.trim().to_ascii_lowercase();
    if w.is_empty() || w.contains(' ') {
        return None;
    }
    for &(form, base) in IRREGULAR_VERBS {
        if form == w {
            return Some(LemmaMapping {
                surface: w,
                lemma: base.to_string(),
                pos_class: "verb".to_string(),
                rule_family: "irregular_verb".to_string(),
            });
        }
    }
    for &(form, base, pos) in IRREGULAR_NOUNS_AND_ADJ {
        if form == w {
            return Some(LemmaMapping {
                surface: w,
                lemma: base.to_string(),
                pos_class: pos.to_string(),
                rule_family: "irregular_or_classical".to_string(),
            });
        }
    }

    // Algorithmic classical plural heuristics when unlisted in static exceptions
    if let Some(stem) = w.strip_suffix("ses") {
        if stem.len() >= 4 && w.ends_with("ises") {
            return Some(LemmaMapping {
                surface: w.clone(),
                lemma: format!("{stem}is"),
                pos_class: "noun".to_string(),
                rule_family: "greek_sis_ses".to_string(),
            });
        }
    }
    if let Some(stem) = w.strip_suffix("ices") {
        if stem.len() >= 3 && (w.ends_with("atrices") || w.ends_with("dices")) {
            return Some(LemmaMapping {
                surface: w.clone(),
                lemma: format!("{stem}ex"),
                pos_class: "noun".to_string(),
                rule_family: "latin_ex_ices".to_string(),
            });
        }
    }
    None
}

/// Splits hyphenated or underscored multi-component compounds and reconstructs equivalent forms.
pub fn expand_compound_forms(term: &str) -> BTreeSet<String> {
    let clean = term.trim().to_ascii_lowercase();
    let mut out = BTreeSet::new();
    if clean.is_empty() {
        return out;
    }
    out.insert(clean.clone());
    if clean.contains('-') {
        out.insert(clean.replace('-', " "));
        out.insert(clean.replace('-', ""));
    } else if clean.contains(' ') {
        let parts: Vec<&str> = clean.split_whitespace().collect();
        if parts.len() == 2 {
            out.insert(parts.join("-"));
            out.insert(parts.join(""));
        }
    }
    out
}

/// Groups an arbitrary slice of surface tokens into equivalence families using irregular + compound maps.
pub fn cluster_lexeme_families(tokens: &[String]) -> BTreeMap<String, Vec<String>> {
    let mut map: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for tok in tokens {
        let norm = tok.trim().to_ascii_lowercase();
        if norm.is_empty() {
            continue;
        }
        let key = resolve_irregular_or_classical_lemma(&norm)
            .map(|m| m.lemma)
            .unwrap_or_else(|| norm.clone());
        map.entry(key).or_default().insert(norm);
    }
    map.into_iter()
        .map(|(k, v)| (k, v.into_iter().collect()))
        .collect()
}
