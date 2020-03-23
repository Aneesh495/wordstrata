//! Cross-corpus Rank-Biased Overlap (RBO), weighted Jaccard/Dice similarity,
//! and diachronic lexical turnover velocity (births, deaths, net churn).

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Ranked list similarity metrics between two top-k vocabulary rankings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RankedOverlapReport {
    pub depth_evaluated: usize,
    pub rbo_persistence_p: f64,
    pub rbo_score: f64,
    pub jaccard_overlap: f64,
    pub sorensen_dice: f64,
    pub cosine_weighted: f64,
    pub shared_count: usize,
}

/// Lexical turnover rates between two consecutive era vocabularies.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VocabularyTurnoverSummary {
    pub era_label: String,
    pub prior_vocab_size: usize,
    pub current_vocab_size: usize,
    pub births: usize,
    pub deaths: usize,
    pub retained: usize,
    pub turnover_index: f64,
    pub retention_rate: f64,
}

/// Computes Rank-Biased Overlap (Webber, Moffat & Zobel 2010) on two ranked string slices,
/// alongside top-k Jaccard, Dice, and weighted cosine over rank weights.
pub fn compute_ranked_overlap(
    list_a: &[String],
    list_b: &[String],
    persistence_p: f64,
) -> RankedOverlapReport {
    let p = persistence_p.clamp(0.1, 0.99);
    let max_d = list_a.len().min(list_b.len());
    if max_d == 0 {
        return RankedOverlapReport {
            depth_evaluated: 0,
            rbo_persistence_p: p,
            rbo_score: 0.0,
            jaccard_overlap: 0.0,
            sorensen_dice: 0.0,
            cosine_weighted: 0.0,
            shared_count: 0,
        };
    }

    let mut seen_a = BTreeSet::new();
    let mut seen_b = BTreeSet::new();
    let mut rbo_acc = 0.0_f64;

    for d in 1..=max_d {
        seen_a.insert(&list_a[d - 1]);
        seen_b.insert(&list_b[d - 1]);
        let x_d = seen_a.intersection(&seen_b).count() as f64;
        let a_d = x_d / (d as f64);
        rbo_acc += p.powi((d as i32) - 1) * a_d;
    }

    // Extrapolated tail RBO assuming overlap plateaus at depth max_d
    let x_final = seen_a.intersection(&seen_b).count() as f64;
    let a_final = x_final / (max_d as f64);
    let rbo_ext = (1.0 - p) * rbo_acc + p.powi(max_d as i32) * a_final;

    let set_a: BTreeSet<&String> = list_a.iter().collect();
    let set_b: BTreeSet<&String> = list_b.iter().collect();
    let shared_count = set_a.intersection(&set_b).count();
    let union_count = set_a.union(&set_b).count().max(1);
    let jaccard_overlap = (shared_count as f64) / (union_count as f64);
    let sorensen_dice = (2.0 * shared_count as f64) / ((set_a.len() + set_b.len()).max(1) as f64);

    // Reciprocal rank cosine similarity across union
    let mut map_a = BTreeMap::new();
    for (idx, w) in list_a.iter().enumerate() {
        map_a.entry(w.as_str()).or_insert(1.0 / ((idx + 1) as f64));
    }
    let mut map_b = BTreeMap::new();
    for (idx, w) in list_b.iter().enumerate() {
        map_b.entry(w.as_str()).or_insert(1.0 / ((idx + 1) as f64));
    }
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for v in map_a.values() {
        na += v * v;
    }
    for v in map_b.values() {
        nb += v * v;
    }
    for (k, va) in &map_a {
        if let Some(vb) = map_b.get(k) {
            dot += va * vb;
        }
    }
    let cosine_weighted = if na > 0.0 && nb > 0.0 {
        (dot / (na.sqrt() * nb.sqrt())).clamp(0.0, 1.0)
    } else {
        0.0
    };

    RankedOverlapReport {
        depth_evaluated: max_d,
        rbo_persistence_p: p,
        rbo_score: rbo_ext.clamp(0.0, 1.0),
        jaccard_overlap,
        sorensen_dice,
        cosine_weighted,
        shared_count,
    }
}

/// Computes lexical entry births, deaths, and retention across two consecutive era sets.
pub fn compute_vocabulary_turnover(
    era_label: &str,
    prior_vocab: &BTreeSet<String>,
    current_vocab: &BTreeSet<String>,
) -> VocabularyTurnoverSummary {
    let retained = prior_vocab.intersection(current_vocab).count();
    let births = current_vocab.difference(prior_vocab).count();
    let deaths = prior_vocab.difference(current_vocab).count();
    let denom = (prior_vocab.len() + current_vocab.len()).max(1) as f64;
    let turnover_index = ((births + deaths) as f64) / denom;
    let retention_rate = if prior_vocab.is_empty() {
        0.0
    } else {
        (retained as f64) / (prior_vocab.len() as f64)
    };
    VocabularyTurnoverSummary {
        era_label: era_label.to_string(),
        prior_vocab_size: prior_vocab.len(),
        current_vocab_size: current_vocab.len(),
        births,
        deaths,
        retained,
        turnover_index,
        retention_rate,
    }
}
