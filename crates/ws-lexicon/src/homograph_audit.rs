//! Homograph, proper-noun collision, initialism, and capitalization-ambiguity auditing across
//! loaded lexicon entries and morphological families.

use crate::store::{LexiconEntry, LexiconSnapshot};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use ws_core::LexicalCategory;

/// Known high-ambiguity English forms whose capitalized and lowercase usages diverge sharply.
const BUILTIN_CAP_SENSITIVE_HOMOGRAPHS: &[(&str, &str)] = &[
    ("may", "modal verb vs month May / personal surname"),
    ("march", "verb/noun march vs month March"),
    ("august", "adjective august vs month August"),
    ("polish", "verb/noun polish vs nationality/language Polish"),
    ("turkey", "bird turkey vs country Turkey"),
    ("china", "porcelain china vs country China"),
    ("us", "pronoun us vs initialism US"),
    ("aids", "verb/plural aids vs medical acronym AIDS"),
    ("apple", "fruit apple vs corporation Apple"),
    ("bush", "shrub bush vs political surname Bush"),
    ("grant", "verb/noun grant vs surname/proper name Grant"),
    ("brown", "color brown vs proper surname / Brown Corpus"),
    ("bill", "document bill vs proper name Bill"),
    ("grace", "noun grace vs proper name Grace"),
    ("mark", "noun/verb mark vs currency/name Mark"),
    ("job", "occupation job vs biblical Book of Job / Steve Jobs"),
    ("nice", "adjective nice vs city Nice"),
    ("reading", "gerund reading vs city Reading"),
    ("mobile", "adjective mobile vs city Mobile"),
    ("turkey", "common noun vs geopolitical proper name"),
];

/// Risk level characterizing likelihood of capitalization/POS contamination under case folding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HomographRiskLevel {
    Low,
    Moderate,
    HighCaseCollision,
    InitialismOverlap,
}

/// Detailed ambiguity profile for a single canonical form in the lexicon.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HomographRiskProfile {
    pub canonical: String,
    pub risk_level: HomographRiskLevel,
    pub reason: String,
    pub has_strict_case_variants: bool,
    pub category: LexicalCategory,
    pub conflicting_categories: Vec<LexicalCategory>,
    pub recommends_strict_view: bool,
}

/// Aggregate collision audit across the entire [`LexiconSnapshot`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LexiconAmbiguityAudit {
    pub total_entries_scanned: usize,
    pub multi_category_collisions: usize,
    pub high_case_collision_terms: usize,
    pub initialism_overlap_terms: usize,
    pub sample_profiles: Vec<HomographRiskProfile>,
}

fn known_collision_note(canonical_lower: &str) -> Option<&'static str> {
    BUILTIN_CAP_SENSITIVE_HOMOGRAPHS
        .iter()
        .find(|&&(w, _)| w == canonical_lower)
        .map(|&(_, note)| note)
}

/// Evaluates capitalization and multi-category homograph risk for an individual canonical term.
pub fn score_homograph_risk(entry: &LexiconEntry, sibling_categories: &[LexicalCategory]) -> HomographRiskProfile {
    let lower = entry.canonical.to_ascii_lowercase();
    let known = known_collision_note(&lower);
    let mut conflicting: BTreeSet<LexicalCategory> = sibling_categories.iter().copied().collect();
    conflicting.remove(&entry.category);

    let has_mixed_caps_surface = entry.canonical.chars().any(|c| c.is_ascii_uppercase())
        && entry.canonical.chars().any(|c| c.is_ascii_lowercase());
    let is_short_alpha = lower.len() <= 4 && lower.chars().all(|c| c.is_ascii_alphabetic());

    let (risk_level, reason) = if entry.category == LexicalCategory::Initialism
        || conflicting.contains(&LexicalCategory::Initialism)
        || (is_short_alpha && conflicting.contains(&LexicalCategory::ProperName))
    {
        (
            HomographRiskLevel::InitialismOverlap,
            "Short token overlaps with uppercase acronym/initialism; case folding mixes acronym and lowercase usage".to_string(),
        )
    } else if known.is_some() || conflicting.contains(&LexicalCategory::ProperName) {
        (
            HomographRiskLevel::HighCaseCollision,
            known
                .map(|n| format!("Capitonym / Proper-Name collision: {n}"))
                .unwrap_or_else(|| "Lexicon lists both common-word and proper-name senses under same spelling".to_string()),
        )
    } else if !conflicting.is_empty() || has_mixed_caps_surface {
        (
            HomographRiskLevel::Moderate,
            "Multiple lexical categories or mixed casing recorded across WordNet/SCOWL".to_string(),
        )
    } else {
        (
            HomographRiskLevel::Low,
            "Monomorphic lower-case canonical form with no recorded proper-name clash".to_string(),
        )
    };

    let recommends_strict_view = matches!(
        risk_level,
        HomographRiskLevel::HighCaseCollision | HomographRiskLevel::InitialismOverlap
    );

    HomographRiskProfile {
        canonical: entry.canonical.clone(),
        risk_level,
        reason,
        has_strict_case_variants: recommends_strict_view || has_mixed_caps_surface,
        category: entry.category,
        conflicting_categories: conflicting.into_iter().collect(),
        recommends_strict_view,
    }
}

/// Scans an entire [`LexiconSnapshot`] identifying homographs and case-collision risks.
pub fn audit_lexicon_ambiguity(snapshot: &LexiconSnapshot, sample_limit: usize) -> LexiconAmbiguityAudit {
    let mut cats_by_lower: BTreeMap<String, Vec<LexicalCategory>> = BTreeMap::new();
    for entry in &snapshot.entries {
        cats_by_lower
            .entry(entry.canonical.to_ascii_lowercase())
            .or_default()
            .push(entry.category);
    }

    let mut multi_category_collisions = 0usize;
    let mut high_case_collision_terms = 0usize;
    let mut initialism_overlap_terms = 0usize;
    let mut sample_profiles = Vec::new();

    for entry in &snapshot.entries {
        let lower = entry.canonical.to_ascii_lowercase();
        let siblings = cats_by_lower.get(&lower).map(Vec::as_slice).unwrap_or(&[]);
        let prof = score_homograph_risk(entry, siblings);
        if !prof.conflicting_categories.is_empty() {
            multi_category_collisions += 1;
        }
        match prof.risk_level {
            HomographRiskLevel::HighCaseCollision => high_case_collision_terms += 1,
            HomographRiskLevel::InitialismOverlap => initialism_overlap_terms += 1,
            _ => {}
        }
        if prof.recommends_strict_view && sample_profiles.len() < sample_limit {
            sample_profiles.push(prof);
        }
    }

    LexiconAmbiguityAudit {
        total_entries_scanned: snapshot.entries.len(),
        multi_category_collisions,
        high_case_collision_terms,
        initialism_overlap_terms,
        sample_profiles,
    }
}
