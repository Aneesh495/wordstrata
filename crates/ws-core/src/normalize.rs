use crate::checksum::fnv1a_64;
use crate::types::{LexicalCategory, PosTag, RawSurfaceId};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use unicode_normalization::UnicodeNormalization;

/// Discrete normalization transformation recorded for auditability and reversibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NormalizationStep {
    UnicodeNfc,
    UnicodeNfkc,
    ZeroWidthStripped,
    SmartApostropheMapped,
    UnicodeDashMapped,
    WhitespaceCollapsed,
    CaseFoldedLower,
    HyphenSplitNormalized,
    MedialSLongSCanonicalized,
}

/// Character-script classification of a surface string.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScriptProfile {
    AsciiLatin,
    ExtendedLatin,
    NumericOrSymbol,
    MixedScript,
    NonLatin,
}

/// Output of reversible normalization on an input ngram or lexicon headword.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NormalizationReport {
    pub raw_text: String,
    pub raw_id: RawSurfaceId,
    pub surface_without_pos: String,
    pub pos_tag: Option<PosTag>,
    pub canonical_case_preserved: String,
    pub canonical_folded: String,
    pub canonical_hyphen_space: String,
    pub canonical_id: RawSurfaceId,
    pub script: ScriptProfile,
    pub token_count: usize,
    pub steps: Vec<NormalizationStep>,
}

/// Reversible mapping table linking normalized canonical strings back to all raw variants seen.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct ReversibleSurfaceMap {
    forward: BTreeMap<RawSurfaceId, String>,
    reverse: BTreeMap<String, Vec<(RawSurfaceId, String)>>,
}

impl ReversibleSurfaceMap {
    pub fn record(&mut self, raw: &str, canonical: &str) -> RawSurfaceId {
        let raw_id = RawSurfaceId(fnv1a_64(raw.as_bytes()));
        self.forward
            .entry(raw_id)
            .or_insert_with(|| raw.to_string());
        let list = self.reverse.entry(canonical.to_string()).or_default();
        if !list.iter().any(|(id, _)| *id == raw_id) {
            list.push((raw_id, raw.to_string()));
        }
        raw_id
    }

    pub fn raw_for_id(&self, id: RawSurfaceId) -> Option<&str> {
        self.forward.get(&id).map(String::as_str)
    }

    pub fn variants_for_canonical(&self, canonical: &str) -> &[(RawSurfaceId, String)] {
        self.reverse.get(canonical).map(Vec::as_slice).unwrap_or(&[])
    }

    pub fn len_raw(&self) -> usize {
        self.forward.len()
    }
}

/// Separates Google Books Ngram v3 trailing POS tag (`_NOUN`, `_VERB`, etc.) from surface text.
/// Preserves standalone structural tags (`_START_`, `_END_`, `_ROOT_`) and handles tokens that
/// contain internal underscores such as `foo_bar_NOUN` or bare `_NOUN_`.
pub fn parse_ngram_pos(raw_ngram: &str) -> (String, Option<PosTag>) {
    let trimmed = raw_ngram.trim();
    if let Some(standalone) = PosTag::from_suffix(trimmed) {
        return (trimmed.to_string(), Some(standalone));
    }

    // Multi-word ngrams in v3 can have POS tags on individual tokens; extract trailing tag when
    // examining 1-grams or whole-phrase trailing tags, while leaving interior tags intact.
    if let Some(idx) = trimmed.rfind('_') {
        let suffix = &trimmed[idx..];
        if let Some(tag) = PosTag::from_suffix(suffix) {
            let head = &trimmed[..idx];
            if !head.is_empty() && !head.ends_with(' ') {
                return (head.to_string(), Some(tag));
            }
        }
    }
    (trimmed.to_string(), None)
}

fn map_char(ch: char, steps: &mut Vec<NormalizationStep>) -> Option<char> {
    match ch {
        '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{FEFF}' | '\u{00AD}' => {
            if !steps.contains(&NormalizationStep::ZeroWidthStripped) {
                steps.push(NormalizationStep::ZeroWidthStripped);
            }
            None
        }
        '\u{2018}' | '\u{2019}' | '\u{201B}' | '\u{02BC}' | '\u{FF07}' => {
            if !steps.contains(&NormalizationStep::SmartApostropheMapped) {
                steps.push(NormalizationStep::SmartApostropheMapped);
            }
            Some('\'')
        }
        '\u{2010}' | '\u{2011}' | '\u{2012}' | '\u{2013}' | '\u{2014}' | '\u{2212}' | '\u{FE63}' => {
            if !steps.contains(&NormalizationStep::UnicodeDashMapped) {
                steps.push(NormalizationStep::UnicodeDashMapped);
            }
            Some('-')
        }
        '\u{017F}' => {
            // Long s (ſ) canonicalized to ASCII 's' only in canonical_folded / orthography view,
            // while kept distinguishable in raw_text.
            if !steps.contains(&NormalizationStep::MedialSLongSCanonicalized) {
                steps.push(NormalizationStep::MedialSLongSCanonicalized);
            }
            Some('s')
        }
        _ => Some(ch),
    }
}

fn classify_script(s: &str) -> ScriptProfile {
    let mut ascii_alpha = 0usize;
    let mut ext_latin = 0usize;
    let mut non_latin = 0usize;
    let mut num_sym = 0usize;

    for ch in s.chars() {
        if ch.is_ascii_alphabetic() {
            ascii_alpha += 1;
        } else if ch.is_alphabetic() {
            let cp = ch as u32;
            if cp <= 0x024F || (0x1E00..=0x1EFF).contains(&cp) {
                ext_latin += 1;
            } else {
                non_latin += 1;
            }
        } else if !ch.is_whitespace() {
            num_sym += 1;
        }
    }

    if non_latin > 0 && (ascii_alpha + ext_latin) > 0 {
        ScriptProfile::MixedScript
    } else if non_latin > 0 {
        ScriptProfile::NonLatin
    } else if ext_latin > 0 {
        ScriptProfile::ExtendedLatin
    } else if ascii_alpha > 0 {
        ScriptProfile::AsciiLatin
    } else if num_sym > 0 {
        ScriptProfile::NumericOrSymbol
    } else {
        ScriptProfile::NumericOrSymbol
    }
}

/// Normalize a raw ngram or dictionary headword reversibly.
pub fn normalize_ngram(raw: &str) -> NormalizationReport {
    let raw_id = RawSurfaceId(fnv1a_64(raw.as_bytes()));
    let mut steps = Vec::new();

    let (surface_raw, pos_tag) = parse_ngram_pos(raw);

    let nfc: String = surface_raw.nfc().collect();
    if nfc != surface_raw {
        steps.push(NormalizationStep::UnicodeNfc);
    }

    let nfkc: String = nfc.nfkc().collect();
    if nfkc != nfc {
        steps.push(NormalizationStep::UnicodeNfkc);
    }

    let mut mapped = String::with_capacity(nfkc.len());
    for ch in nfkc.chars() {
        if let Some(c) = map_char(ch, &mut steps) {
            mapped.push(c);
        }
    }

    let collapsed = collapse_whitespace(&mapped);
    if collapsed != mapped {
        steps.push(NormalizationStep::WhitespaceCollapsed);
    }

    let canonical_folded = collapsed.to_lowercase();
    if canonical_folded != collapsed {
        steps.push(NormalizationStep::CaseFoldedLower);
    }

    let canonical_hyphen_space = if canonical_folded.contains('-') {
        steps.push(NormalizationStep::HyphenSplitNormalized);
        collapse_whitespace(&canonical_folded.replace('-', " "))
    } else {
        canonical_folded.clone()
    };

    let canonical_id = RawSurfaceId(fnv1a_64(canonical_folded.as_bytes()));
    let script = classify_script(&collapsed);
    let token_count = split_surface_tokens(&collapsed).len();

    NormalizationReport {
        raw_text: raw.to_string(),
        raw_id,
        surface_without_pos: surface_raw,
        pos_tag,
        canonical_case_preserved: collapsed,
        canonical_folded,
        canonical_hyphen_space,
        canonical_id,
        script,
        token_count,
        steps,
    }
}

pub fn collapse_whitespace(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_space = false;
    for ch in s.trim().chars() {
        if ch.is_whitespace() {
            if !in_space {
                out.push(' ');
                in_space = true;
            }
        } else {
            in_space = false;
            out.push(ch);
        }
    }
    out
}

pub fn split_surface_tokens(s: &str) -> Vec<&str> {
    s.split_whitespace().filter(|t| !t.is_empty()).collect()
}

/// Heuristic structural classifier distinguishing proper names, initials, numbers,
/// abbreviations, compounds, and multiword expressions when no external lexicon tag overrides.
pub fn classify_lexical_category(surface: &str, in_lexicon: bool) -> LexicalCategory {
    if !in_lexicon {
        let trimmed = surface.trim();
        if trimmed.chars().all(|c| c.is_ascii_digit() || c == ',' || c == '.')
            && trimmed.chars().any(|c| c.is_ascii_digit())
        {
            return LexicalCategory::Numeric;
        }
        return LexicalCategory::OutOfLexicon;
    }

    let trimmed = surface.trim();
    let tokens = split_surface_tokens(trimmed);
    if tokens.len() > 1 {
        return LexicalCategory::MultiwordExpression;
    }

    if trimmed.chars().all(|c| c.is_ascii_digit() || c == ',' || c == '.')
        && trimmed.chars().any(|c| c.is_ascii_digit())
    {
        return LexicalCategory::Numeric;
    }

    if trimmed.ends_with('.') && trimmed.len() <= 6 {
        return LexicalCategory::Abbreviation;
    }

    if trimmed.len() >= 2
        && trimmed.len() <= 6
        && trimmed.chars().all(|c| c.is_ascii_uppercase())
    {
        return LexicalCategory::Initialism;
    }

    if trimmed.contains('-') {
        return LexicalCategory::Compound;
    }

    let mut chars = trimmed.chars();
    if let Some(first) = chars.next() {
        if first.is_uppercase() && chars.any(|c| c.is_lowercase()) {
            return LexicalCategory::ProperName;
        }
    }

    LexicalCategory::CommonWord
}
