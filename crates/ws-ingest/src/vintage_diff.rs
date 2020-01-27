//! Multi-vintage Ngram audit comparing legacy 20090715 vs 20200217 series rows.

use crate::v2_compat::VintageNgramRow;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Per-year alignment between an older corpus vintage (e.g., 2009) and v3 (2020).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VintageYearDelta {
    pub year: i16,
    pub old_match_count: Option<u64>,
    pub new_match_count: Option<u64>,
    pub old_ppm: Option<f64>,
    pub new_ppm: Option<f64>,
    pub ppm_ratio_new_over_old: Option<f64>,
    pub censoring_transition: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VintageComparisonReport {
    pub ngram: String,
    pub overlapping_years: usize,
    pub censoring_gained_in_new: usize,
    pub censoring_lifted_in_new: usize,
    pub median_ppm_ratio: Option<f64>,
    pub year_deltas: Vec<VintageYearDelta>,
}

/// Aligns older v1/v2 `VintageNgramRow` points against v3 `year -> (match, volume)` pairs,
/// normalizing by each vintage's respective annual corpus denominator.
pub fn compare_corpus_vintages(
    ngram: &str,
    old_rows: &[VintageNgramRow],
    old_denoms: &BTreeMap<i16, u64>,
    new_points: &BTreeMap<i16, (u64, u64)>,
    new_denoms: &BTreeMap<i16, u64>,
    censor_floor: u64,
) -> VintageComparisonReport {
    let mut old_by_year: BTreeMap<i16, u64> = BTreeMap::new();
    for r in old_rows {
        let entry = old_by_year.entry(r.year).or_insert(0);
        *entry = entry.saturating_add(r.match_count);
    }

    let mut all_years: BTreeSet<i16> = BTreeSet::new();
    all_years.extend(old_by_year.keys().copied());
    all_years.extend(new_points.keys().copied());

    let mut deltas = Vec::new();
    let mut ratios = Vec::new();
    let mut overlap = 0usize;
    let mut gained_cens = 0usize;
    let mut lifted_cens = 0usize;

    for yr in all_years {
        let old_mc = old_by_year.get(&yr).copied();
        let new_mc = new_points.get(&yr).map(|(m, _)| *m);

        let old_ppm = old_mc.and_then(|m| {
            old_denoms
                .get(&yr)
                .filter(|&&d| d > 0)
                .map(|&d| (m as f64 / d as f64) * 1e6)
        });
        let new_ppm = new_mc.and_then(|m| {
            new_denoms
                .get(&yr)
                .filter(|&&d| d > 0)
                .map(|&d| (m as f64 / d as f64) * 1e6)
        });

        let old_obs = old_mc.map(|m| m > censor_floor).unwrap_or(false);
        let new_obs = new_mc.map(|m| m > censor_floor).unwrap_or(false);

        let trans = match (old_obs, new_obs) {
            (true, true) => {
                overlap += 1;
                "both_observed"
            }
            (true, false) => {
                gained_cens += 1;
                "censored_in_new"
            }
            (false, true) => {
                lifted_cens += 1;
                "newly_observed"
            }
            (false, false) => "both_censored_or_absent",
        };

        let ratio = match (old_ppm, new_ppm) {
            (Some(op), Some(np)) if op > 0.0 => {
                let r = np / op;
                ratios.push(r);
                Some(r)
            }
            _ => None,
        };

        deltas.push(VintageYearDelta {
            year: yr,
            old_match_count: old_mc,
            new_match_count: new_mc,
            old_ppm,
            new_ppm,
            ppm_ratio_new_over_old: ratio,
            censoring_transition: trans.to_string(),
        });
    }

    ratios.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med_ratio = if !ratios.is_empty() {
        Some(ratios[ratios.len() / 2])
    } else {
        None
    };

    VintageComparisonReport {
        ngram: ngram.to_string(),
        overlapping_years: overlap,
        censoring_gained_in_new: gained_cens,
        censoring_lifted_in_new: lifted_cens,
        median_ppm_ratio: med_ratio,
        year_deltas: deltas,
    }
}
