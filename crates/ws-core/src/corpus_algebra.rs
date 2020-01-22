//! Native statistical proportion bounds, G^2 likelihood ratio tests, and disjoint cover checks.

use crate::types::{CorpusId, ObservationStatus};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Exact proportion & Wilson score 95% confidence interval (in PPM) for one corpus-year observation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProportionInterval {
    pub year: i16,
    pub ppm: f64,
    pub ci95_low_ppm: f64,
    pub ci95_high_ppm: f64,
    pub se_ppm: f64,
}

/// Contingency table G^2 log-likelihood ratio comparison between two corpora on an overlap window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContingencyComparison {
    pub corpus_a: CorpusId,
    pub corpus_b: CorpusId,
    pub count_a: u64,
    pub denom_a: u64,
    pub count_b: u64,
    pub denom_b: u64,
    pub ppm_a: f64,
    pub ppm_b: f64,
    pub log_odds_ratio: f64,
    pub se_log_odds: f64,
    pub dunning_g2: f64,
}

/// Computes exact Wilson score 95% interval (z = 1.95996) scaled to parts per million (PPM).
pub fn wilson_ppm_interval(year: i16, match_count: u64, denominator: u64) -> Option<ProportionInterval> {
    if denominator == 0 || match_count > denominator {
        return None;
    }
    let n = denominator as f64;
    let p = (match_count as f64) / n;
    let z = 1.95996398454;
    let z2 = z * z;
    let denom = 1.0 + z2 / n;
    let center = (p + z2 / (2.0 * n)) / denom;
    let half = (z * ((p * (1.0 - p) + z2 / (4.0 * n)) / n).max(0.0).sqrt()) / denom;
    let se = ((p * (1.0 - p)) / n).max(0.0).sqrt();

    Some(ProportionInterval {
        year,
        ppm: p * 1e6,
        ci95_low_ppm: ((center - half).max(0.0)) * 1e6,
        ci95_high_ppm: ((center + half).min(1.0)) * 1e6,
        se_ppm: se * 1e6,
    })
}

/// Computes Dunning's G^2 log-likelihood ratio & Haldane-corrected log-odds ratio between two corpora.
pub fn compute_dunning_g2(
    corpus_a: CorpusId,
    count_a: u64,
    denom_a: u64,
    corpus_b: CorpusId,
    count_b: u64,
    denom_b: u64,
) -> Option<ContingencyComparison> {
    if denom_a == 0 || denom_b == 0 || count_a > denom_a || count_b > denom_b {
        return None;
    }
    let a = count_a as f64;
    let b = count_b as f64;
    let na = denom_a as f64;
    let nb = denom_b as f64;
    let c_rest_a = (denom_a - count_a) as f64;
    let c_rest_b = (denom_b - count_b) as f64;
    let total = na + nb;
    let total_hits = a + b;
    let total_rest = c_rest_a + c_rest_b;

    let g_term = |obs: f64, exp: f64| -> f64 {
        if obs > 0.0 && exp > 0.0 {
            obs * (obs / exp).ln()
        } else {
            0.0
        }
    };

    let ea = na * (total_hits / total);
    let eb = nb * (total_hits / total);
    let era = na * (total_rest / total);
    let erb = nb * (total_rest / total);

    let g2 = 2.0 * (g_term(a, ea) + g_term(b, eb) + g_term(c_rest_a, era) + g_term(c_rest_b, erb));

    // Haldane-Anscombe +0.5 continuity correction for log-odds SE
    let a_c = a + 0.5;
    let b_c = b + 0.5;
    let ra_c = c_rest_a + 0.5;
    let rb_c = c_rest_b + 0.5;
    let lor = (a_c / ra_c).ln() - (b_c / rb_c).ln();
    let se_lor = (1.0 / a_c + 1.0 / ra_c + 1.0 / b_c + 1.0 / rb_c).sqrt();

    Some(ContingencyComparison {
        corpus_a,
        corpus_b,
        count_a,
        denom_a,
        count_b,
        denom_b,
        ppm_a: (a / na) * 1e6,
        ppm_b: (b / nb) * 1e6,
        log_odds_ratio: lor,
        se_log_odds: se_lor,
        dunning_g2: g2.max(0.0),
    })
}

/// Validates whether a set of selected corpora constitutes a pairwise disjoint cover
/// (never double-counting `eng-2020` alongside `eng-us-2020` / `eng-gb-2020` / `eng-fiction-2020`).
pub fn find_overlapping_pairs(corpora: &[CorpusId]) -> Vec<(CorpusId, CorpusId)> {
    let mut overlaps = Vec::new();
    for i in 0..corpora.len() {
        for j in (i + 1)..corpora.len() {
            if corpora[i].overlaps_with(corpora[j]) {
                overlaps.push((corpora[i], corpora[j]));
            }
        }
    }
    overlaps
}

/// Returns maximal disjoint subset from ordered preference list (earlier entries take precedence).
pub fn maximal_disjoint_corpus_subset(preferred_order: &[CorpusId]) -> Vec<CorpusId> {
    let mut accepted: Vec<CorpusId> = Vec::new();
    let mut seen = BTreeSet::new();
    for &cid in preferred_order {
        if seen.contains(&cid) {
            continue;
        }
        if accepted.iter().any(|&ex| ex.overlaps_with(cid)) {
            continue;
        }
        accepted.push(cid);
        seen.insert(cid);
    }
    accepted
}

/// Extracts `(observed_count, total_censored, total_unavailable)` telemetry from status slice.
pub fn summarize_status_counts(statuses: &[ObservationStatus]) -> (usize, usize, usize, usize) {
    let mut obs = 0usize;
    let mut cens = 0usize;
    let mut zero = 0usize;
    let mut unavail = 0usize;
    for s in statuses {
        match s {
            ObservationStatus::Observed { .. } => obs += 1,
            ObservationStatus::CensoredBelowThreshold { .. } => cens += 1,
            ObservationStatus::MeasurableZero { .. } => zero += 1,
            ObservationStatus::Unavailable { .. } => unavail += 1,
        }
    }
    (obs, cens, zero, unavail)
}
