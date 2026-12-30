use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Historical English orthographic modernization rule applied to pre-1850 text/ngrams.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArchaicRule {
    LongSReplacement,
    InitialUVSwap,
    MedialVUConservation,
    IJCanonicalization,
    EarlyModernVerbEth,
    SilentFinalEDrop,
    LigatureAeOeSplit,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArchaicNormalizationResult {
    pub raw: String,
    pub modernized: String,
    pub applied_rules: Vec<ArchaicRule>,
}

/// Common English abbreviations preserved as single tokens by tokenizer rule tables.
pub const STANDARD_ABBREVIATIONS: &[&str] = &[
    "mr.", "mrs.", "ms.", "dr.", "prof.", "rev.", "hon.", "gen.", "col.", "lt.", "capt.",
    "st.", "vs.", "etc.", "e.g.", "i.e.", "viz.", "vol.", "no.", "fig.", "pp.", "inc.",
    "ltd.", "corp.", "jan.", "feb.", "mar.", "apr.", "aug.", "sept.", "oct.", "nov.", "dec.",
    "u.s.", "u.k.", "a.d.", "b.c.", "ph.d.",
];

pub fn is_standard_abbreviation(token: &str) -> bool {
    let lower = token.trim().to_ascii_lowercase();
    STANDARD_ABBREVIATIONS.contains(&lower.as_str())
}

/// Applies explicit Early Modern and 18th-century orthographic modernization rules
/// while keeping every transformation reversible and enumerated.
pub fn modernize_archaic_orthography(raw: &str) -> ArchaicNormalizationResult {
    let mut rules = Vec::new();
    let mut s = raw.trim().to_lowercase();

    if s.contains('\u{017f}') {
        s = s.replace('\u{017f}', "s");
        rules.push(ArchaicRule::LongSReplacement);
    }
    if s.contains('æ') || s.contains('œ') {
        s = s.replace('æ', "ae").replace('œ', "oe");
        rules.push(ArchaicRule::LigatureAeOeSplit);
    }

    // Early modern u/v typography (e.g. `haue` -> `have`, `vpon` -> `upon`)
    if let Some(m) = match_uv_table(&s) {
        s = m.to_string();
        rules.push(ArchaicRule::InitialUVSwap);
    }

    // Early modern i/j typography (e.g. `iudge` -> `judge`, `iustice` -> `justice`)
    if let Some(m) = match_ij_table(&s) {
        s = m.to_string();
        rules.push(ArchaicRule::IJCanonicalization);
    }

    // Keep the accepted forms explicit: no destructive suffix stripping.
    if let Some((_, modern)) = ARCHAIC_VERBS.iter().find(|(old, _)| *old == s.as_str()) {
        s = (*modern).to_string();
        rules.push(ArchaicRule::EarlyModernVerbEth);
    }

    ArchaicNormalizationResult {
        raw: raw.to_string(),
        modernized: s,
        applied_rules: rules,
    }
}

const ARCHAIC_VERBS: &[(&str, &str)] = &[
    ("hath", "has"),
    ("doth", "does"),
    ("saith", "says"),
    ("maketh", "makes"),
    ("taketh", "takes"),
    ("giveth", "gives"),
    ("liveth", "lives"),
    ("loveth", "loves"),
    ("speaketh", "speaks"),
    ("knoweth", "knows"),
    ("cometh", "comes"),
    ("goeth", "goes"),
    ("seeth", "sees"),
];

fn match_uv_table(s: &str) -> Option<&'static str> {
    match s {
        "vpon" => Some("upon"),
        "vnto" => Some("unto"),
        "vnder" => Some("under"),
        "haue" => Some("have"),
        "giue" => Some("give"),
        "liue" => Some("live"),
        "loue" => Some("love"),
        "aboue" => Some("above"),
        "euery" => Some("every"),
        "euer" => Some("ever"),
        "neuer" => Some("never"),
        "ouer" => Some("over"),
        _ => None,
    }
}

fn match_ij_table(s: &str) -> Option<&'static str> {
    match s {
        "iudge" => Some("judge"),
        "iustice" => Some("justice"),
        "iust" => Some("just"),
        "ioy" => Some("joy"),
        "maiestic" | "maiesty" => Some("majesty"),
        "subiect" => Some("subject"),
        "obiect" => Some("object"),
        _ => None,
    }
}

/// Generates all plausible historical orthographic variants for a canonical modern term
/// (used in `HistoricalOrthography` queries alongside SCOWL dialect variants).
pub fn expand_historical_variants(canonical: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let lower = canonical.trim().to_lowercase();
    out.insert(lower.clone());
    for &(old, modern) in ARCHAIC_VERBS {
        if modern == lower {
            out.insert(old.to_string());
        }
    }
    if lower == "upon" {
        out.insert("vpon".to_string());
    } else if lower == "have" {
        out.insert("haue".to_string());
    } else if lower == "justice" {
        out.insert("iustice".to_string());
    }
    out
}


#[cfg(test)]
mod archaic_verb_tests {
    use super::*;

    #[test]
    fn declared_verb_forms_normalize_and_round_trip_through_variant_expansion() {
        let pairs = [
            ("hath", "has"), ("doth", "does"), ("saith", "says"),
            ("maketh", "makes"), ("taketh", "takes"), ("giveth", "gives"),
            ("liveth", "lives"), ("loveth", "loves"), ("speaketh", "speaks"),
            ("knoweth", "knows"), ("cometh", "comes"), ("goeth", "goes"),
            ("seeth", "sees"),
        ];
        for (old, modern) in pairs {
            let raw = format!(" {old} ");
            let result = modernize_archaic_orthography(&raw);
            assert_eq!(result.raw, raw);
            assert_eq!(result.modernized, modern, "{old}");
            assert_eq!(result.applied_rules, vec![ArchaicRule::EarlyModernVerbEth]);
            assert!(expand_historical_variants(modern).contains(old), "{modern}");
            assert_eq!(modernize_archaic_orthography(modern).modernized, modern);
        }
        for unchanged in ["teeth", "twelfth", "abeth", "unknowneth"] {
            let result = modernize_archaic_orthography(unchanged);
            assert_eq!(result.modernized, unchanged);
            assert!(result.applied_rules.is_empty());
        }
    }
}
