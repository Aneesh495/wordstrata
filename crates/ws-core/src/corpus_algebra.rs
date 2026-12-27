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


/// Matching calendar stratum with explicit denominators for both corpora.
/// Zero denominators are unsupported, never treated as a measured zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalendarRateStratum {
    pub year: i16,
    pub count_a: u64,
    pub denom_a: u64,
    pub count_b: u64,
    pub denom_b: u64,
}

/// Descriptive composition diagnostic; equal-year standardization is a
/// different estimand from pooling observed token denominators.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalendarRateComparison {
    pub shared_years: usize,
    pub overlapping_corpora: bool,
    pub denominator_a: u64,
    pub denominator_b: u64,
    pub pooled_ppm_a: f64,
    pub pooled_ppm_b: f64,
    pub equal_year_ppm_a: f64,
    pub equal_year_ppm_b: f64,
    /// -1: A < B; 0: equal; +1: A > B. None means mixed/tied strata.
    pub unanimous_strict_direction: Option<i8>,
    pub pooled_direction: i8,
    pub composition_reversal: bool,
}

fn compare_proportion(a: u64, na: u64, b: u64, nb: u64) -> i8 {
    use std::cmp::Ordering;
    match (u128::from(a) * u128::from(nb)).cmp(&(u128::from(b) * u128::from(na))) {
        Ordering::Less => -1,
        Ordering::Equal => 0,
        Ordering::Greater => 1,
    }
}

/// Compare supplied paired calendar counts. Requires unique shared years
/// and observed positive denominators for both arms. The reversal flag
/// uses exact cross-products, not rounded displayed PPM. No causal or
/// significance inference is implied, especially for overlapping corpora.
pub fn compare_calendar_rate_mix(
    corpus_a: CorpusId,
    corpus_b: CorpusId,
    strata: &[CalendarRateStratum],
) -> Option<CalendarRateComparison> {
    if strata.is_empty() {
        return None;
    }
    let mut rows = strata.to_vec();
    rows.sort_by_key(|row| row.year);
    if rows.windows(2).any(|w| w[0].year == w[1].year) {
        return None;
    }
    let (mut ca, mut na, mut cb, mut nb) = (0u64, 0u64, 0u64, 0u64);
    let (mut sum_a, mut sum_b) = (0.0, 0.0);
    let mut direction: Option<i8> = None;
    let mut unanimous = true;
    for row in &rows {
        if row.denom_a == 0 || row.denom_b == 0 || row.count_a > row.denom_a || row.count_b > row.denom_b {
            return None;
        }
        ca = ca.checked_add(row.count_a)?;
        na = na.checked_add(row.denom_a)?;
        cb = cb.checked_add(row.count_b)?;
        nb = nb.checked_add(row.denom_b)?;
        sum_a += row.count_a as f64 / row.denom_a as f64;
        sum_b += row.count_b as f64 / row.denom_b as f64;
        let sign = compare_proportion(row.count_a, row.denom_a, row.count_b, row.denom_b);
        if sign == 0 || direction.is_some_and(|d| d != sign) {
            unanimous = false;
        }
        direction = Some(sign);
    }
    let strict = if unanimous { direction } else { None };
    let pooled = compare_proportion(ca, na, cb, nb);
    Some(CalendarRateComparison {
        shared_years: rows.len(),
        overlapping_corpora: corpus_a.overlaps_with(corpus_b),
        denominator_a: na,
        denominator_b: nb,
        pooled_ppm_a: (ca as f64 / na as f64) * 1e6,
        pooled_ppm_b: (cb as f64 / nb as f64) * 1e6,
        equal_year_ppm_a: (sum_a / rows.len() as f64) * 1e6,
        equal_year_ppm_b: (sum_b / rows.len() as f64) * 1e6,
        unanimous_strict_direction: strict,
        pooled_direction: pooled,
        composition_reversal: strict.is_some_and(|d| pooled == -d),
    })
}

#[cfg(test)]
mod composition_tests {
    use super::*;

    #[test]
    fn calendar_mix_reverses_every_shared_year_and_balanced_control_does_not() {
        let rows = [
            CalendarRateStratum { year: 2000, count_a: 99, denom_a: 1100, count_b: 374, denom_b: 3400 },
            CalendarRateStratum { year: 2001, count_a: 2485, denom_a: 3500, count_b: 162, denom_b: 200 },
        ];
        let a = CorpusId::EngUs2020;
        let b = CorpusId::EngGb2020;
        let r = compare_calendar_rate_mix(a, b, &rows).unwrap();
        assert_eq!(r.unanimous_strict_direction, Some(-1));
        assert_eq!(r.pooled_direction, 1);
        assert!(r.composition_reversal);
        assert!((r.equal_year_ppm_a - 400000.0).abs() < 1e-8);
        assert!((r.equal_year_ppm_b - 460000.0).abs() < 1e-8);
        assert_eq!(r, compare_calendar_rate_mix(a, b, &[rows[1], rows[0]]).unwrap());
        let balanced = [CalendarRateStratum { count_b: 121, denom_b: 1100, ..rows[0] },
            CalendarRateStratum { count_b: 2835, denom_b: 3500, ..rows[1] }];
        assert!(!compare_calendar_rate_mix(a, b, &balanced).unwrap().composition_reversal);
        assert!(compare_calendar_rate_mix(a, b, &[rows[0], rows[0]]).is_none());
        assert!(compare_calendar_rate_mix(a, b, &[CalendarRateStratum { count_b: 0, denom_b: 0, ..rows[0] }]).is_none());
    }

    #[test]
    fn exact_strict_direction_survives_binary64_near_ties_and_totals_do_not_wrap() {
        let a = CorpusId::Eng2020;
        let b = CorpusId::EngUs2020;
        let row = CalendarRateStratum { year: 2000, count_a: u64::MAX - 1, denom_a: u64::MAX,
            count_b: u64::MAX, denom_b: u64::MAX };
        let r = compare_calendar_rate_mix(a, b, &[row]).unwrap();
        assert_eq!(r.pooled_direction, -1);
        assert!(r.overlapping_corpora);
        assert!(!r.composition_reversal);
        assert!(compare_calendar_rate_mix(a, b, &[row, CalendarRateStratum { year: 2001, ..row }]).is_none());
    }
}


/// Recover a finite artificial membership histogram from counts of all
/// intersections. Intersection[0] is the universe size. This is the upper
/// Boolean-lattice inverse and does not read real corpus observations.
/// A monotone intersection table alone need not describe a possible family.
pub fn exact_membership_histogram(n: u8, intersections: &[u64]) -> Option<Vec<u64>> {
    if n > 8 || intersections.len() != 1usize << n {
        return None;
    }
    let size = intersections.len();
    // At most 256 signed u64 terms; intermediate exact arithmetic fits i128.
    let mut counts: Vec<i128> = intersections.iter().map(|&x| i128::from(x)).collect();
    for bit in 0..n {
        for mask in 0..size {
            if mask & (1usize << bit) == 0 {
                let upper = counts[mask | (1usize << bit)];
                counts[mask] -= upper;
            }
        }
    }
    counts.into_iter().map(|count| u64::try_from(count).ok()).collect()
}

#[cfg(test)]
mod membership_histogram_tests {
    use super::exact_membership_histogram;

    #[test]
    fn literal_membership_families_roundtrip_and_monotonicity_is_insufficient() {
        // Treat each of eight masks as a possible artificial membership class.
        for pattern in 0..256usize {
            let hist: Vec<u64> = (0..8)
                .map(|mask| ((pattern >> mask) & 1) as u64)
                .collect();
            let intersections: Vec<u64> = (0..8)
                .map(|wanted| {
                    hist.iter().enumerate()
                        .filter(|(actual, _)| *actual & wanted == wanted)
                        .map(|(_, mass)| mass)
                        .sum()
                })
                .collect();
            assert_eq!(exact_membership_histogram(3, &intersections), Some(hist));
        }
        // Each pairwise intersection is monotone, yet the empty exact cell
        // would have count 1-1-1+0=-1; thus no family realizes it.
        assert_eq!(exact_membership_histogram(2, &[1, 1, 1, 0]), None);
        assert_eq!(exact_membership_histogram(2, &[2, 1, 1, 0]), Some(vec![0, 1, 1, 0]));
        assert_eq!(exact_membership_histogram(0, &[u64::MAX]), Some(vec![u64::MAX]));
        assert_eq!(exact_membership_histogram(2, &[1, 0]), None);
        assert_eq!(exact_membership_histogram(9, &[]), None);
    }
}
