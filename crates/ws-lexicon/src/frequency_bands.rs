//! Stratified lexicon sampler across SCOWL frequency tiers, categories, and polysemy bands.

use crate::store::{LexiconEntry, LexiconSnapshot};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use ws_core::LexicalCategory;

/// Discrete register/tier frequency stratum assigned to each LexiconEntry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrequencyStratum {
    CoreHighFreq,
    GeneralStandard,
    ExtendedAcademic,
    MultiwordPhrase,
    VariantOrArchaic,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StratifiedSampleItem {
    pub lexeme_id: u32,
    pub canonical: String,
    pub category: LexicalCategory,
    pub stratum: FrequencyStratum,
    pub scowl_tier: Option<u8>,
    pub word_count: u8,
}

/// Assigns deterministic evaluation stratum for balanced lexical benchmarking.
pub fn classify_frequency_stratum(entry: &LexiconEntry) -> FrequencyStratum {
    if entry.word_count > 1 || entry.category == LexicalCategory::MultiwordExpression {
        return FrequencyStratum::MultiwordPhrase;
    }
    if matches!(
        entry.category,
        LexicalCategory::SpellingVariant | LexicalCategory::ArchaicForm
    ) {
        return FrequencyStratum::VariantOrArchaic;
    }
    match entry.scowl_tier {
        Some(t) if t <= 35 => FrequencyStratum::CoreHighFreq,
        Some(t) if t <= 55 => FrequencyStratum::GeneralStandard,
        _ => FrequencyStratum::ExtendedAcademic,
    }
}

/// Summarizes stratum headcount distribution across the harmonized lexicon.
pub fn count_strata(lexicon: &LexiconSnapshot) -> BTreeMap<FrequencyStratum, usize> {
    let mut counts = BTreeMap::new();
    for e in &lexicon.entries {
        *counts.entry(classify_frequency_stratum(e)).or_insert(0) += 1;
    }
    counts
}

/// Selects deterministic SplitMix64 stratified evaluation sample (up to `per_stratum` per bucket).
pub fn draw_stratified_lexicon_sample(
    lexicon: &LexiconSnapshot,
    per_stratum: usize,
    seed: u64,
) -> Vec<StratifiedSampleItem> {
    let mut buckets: BTreeMap<FrequencyStratum, Vec<(u64, &LexiconEntry)>> = BTreeMap::new();
    for entry in &lexicon.entries {
        let st = classify_frequency_stratum(entry);
        let mut h = seed ^ ((entry.id.0 as u64).wrapping_mul(0x9e3779b97f4a7c15));
        h = (h ^ (h >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94d049bb133111eb);
        h ^= h >> 31;
        buckets.entry(st).or_default().push((h, entry));
    }

    let mut sampled = Vec::new();
    for (stratum, mut items) in buckets {
        items.sort_by_key(|(h, e)| (*h, e.id.0));
        for (_, e) in items.into_iter().take(per_stratum) {
            sampled.push(StratifiedSampleItem {
                lexeme_id: e.id.0,
                canonical: e.canonical.clone(),
                category: e.category,
                stratum,
                scowl_tier: e.scowl_tier,
                word_count: e.word_count,
            });
        }
    }
    sampled
}
