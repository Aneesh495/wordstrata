//! Native cross-corpus concordance (Lin's CCC), first-diff Pearson, and JSD comparator.

use crate::engine::SeriesQueryResponse;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use ws_core::{CorpusId, ObservationStatus};

/// Statistical agreement and censoring contingency profile between two corpus trajectories.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossCorpusAlignmentReport {
    pub term: String,
    pub corpus_a: CorpusId,
    pub corpus_b: CorpusId,
    pub overlaps_corpora_flag: bool,
    pub joint_observed_years: usize,
    pub both_censored_years: usize,
    pub discordant_censor_years: usize,
    pub pearson_r_log1p: f64,
    pub pearson_r_diff_log1p: f64,
    pub lins_concordance_ccc: f64,
    pub jensen_shannon_bits: f64,
    pub median_log2_ppm_ratio: Option<f64>,
    pub mean_abs_ppm_diff: f64,
}

fn lins_ccc(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len();
    if n < 3 {
        return 0.0;
    }
    let nf = n as f64;
    let ax = x[0];
    let ay = y[0];
    let mx = x.iter().map(|v| v - ax).sum::<f64>() / nf;
    let my = y.iter().map(|v| v - ay).sum::<f64>() / nf;
    let mut vx = 0.0;
    let mut vy = 0.0;
    let mut cov = 0.0;
    for i in 0..n {
        let dx = (x[i] - ax) - mx;
        let dy = (y[i] - ay) - my;
        vx += dx * dx;
        vy += dy * dy;
        cov += dx * dy;
    }
    vx /= nf;
    vy /= nf;
    cov /= nf;
    // Difference of anchored means: retain sub-ulp shifts in the absolute means.
    let mean_gap = (ax - ay) + (mx - my);
    let den = vx + vy + mean_gap * mean_gap;
    if den > 1e-12 {
        (2.0 * cov) / den
    } else {
        0.0
    }
}

fn pearson_r(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len();
    if n < 3 {
        return 0.0;
    }
    let nf = n as f64;
    let ax = x[0];
    let ay = y[0];
    let mx = x.iter().map(|v| v - ax).sum::<f64>() / nf;
    let my = y.iter().map(|v| v - ay).sum::<f64>() / nf;
    let mut num = 0.0;
    let mut sx = 0.0;
    let mut sy = 0.0;
    for i in 0..n {
        let dx = (x[i] - ax) - mx;
        let dy = (y[i] - ay) - my;
        num += dx * dy;
        sx += dx * dx;
        sy += dy * dy;
    }
    let den = (sx * sy).sqrt();
    if den > 1e-12 {
        num / den
    } else {
        0.0
    }
}

fn js_divergence_bits(a: &[f64], b: &[f64]) -> f64 {
    let sa: f64 = a.iter().copied().map(|v| v.max(0.0)).sum();
    let sb: f64 = b.iter().copied().map(|v| v.max(0.0)).sum();
    if sa <= 0.0 || sb <= 0.0 {
        return 0.0;
    }
    let mut total = 0.0;
    for i in 0..a.len() {
        let p = a[i].max(0.0) / sa;
        let q = b[i].max(0.0) / sb;
        let m = 0.5 * (p + q);
        if p > 0.0 && m > 0.0 {
            total += 0.5 * p * (p / m).log2();
        }
        if q > 0.0 && m > 0.0 {
            total += 0.5 * q * (q / m).log2();
        }
    }
    total.clamp(0.0, 1.0)
}

/// Compares two `SeriesQueryResponse` objects cleanly across shared calendar years
/// while classifying censoring agreement separately from observed concordance.
pub fn compare_cross_corpus_series(
    a: &SeriesQueryResponse,
    b: &SeriesQueryResponse,
) -> CrossCorpusAlignmentReport {
    let map_a: BTreeMap<i16, &ObservationStatus> = a.series.iter().map(|r| (r.year, &r.status)).collect();
    let map_b: BTreeMap<i16, &ObservationStatus> = b.series.iter().map(|r| (r.year, &r.status)).collect();

    let mut both_cens = 0usize;
    let mut disc_cens = 0usize;
    let mut yrs = Vec::new();
    let mut pa = Vec::new();
    let mut pb = Vec::new();
    let mut log_ratios = Vec::new();

    for (&yr, st_a) in &map_a {
        let Some(st_b) = map_b.get(&yr) else {
            continue;
        };
        let extract = |st: &ObservationStatus| -> Option<f64> {
            match st {
                ObservationStatus::Observed { ppm, .. } => Some(*ppm),
                ObservationStatus::MeasurableZero { .. } => Some(0.0),
                _ => None,
            }
        };
        let is_cens = |st: &ObservationStatus| {
            matches!(st, ObservationStatus::CensoredBelowThreshold { .. })
        };

        match (extract(st_a), extract(st_b)) {
            (Some(va), Some(vb)) => {
                yrs.push(yr);
                pa.push(va);
                pb.push(vb);
                if va > 0.0 && vb > 0.0 {
                    log_ratios.push((va / vb).log2());
                }
            }
            _ => {
                if is_cens(st_a) && is_cens(st_b) {
                    both_cens += 1;
                } else if is_cens(st_a) || is_cens(st_b) {
                    disc_cens += 1;
                }
            }
        }
    }

    let la: Vec<f64> = pa.iter().map(|v| (1.0 + v.max(0.0)).ln()).collect();
    let lb: Vec<f64> = pb.iter().map(|v| (1.0 + v.max(0.0)).ln()).collect();

    let mut da = Vec::new();
    let mut db = Vec::new();
    for i in 1..yrs.len() {
        if yrs[i] - yrs[i - 1] == 1 {
            da.push(la[i] - la[i - 1]);
            db.push(lb[i] - lb[i - 1]);
        }
    }

    let mad = if !pa.is_empty() {
        pa.iter()
            .zip(pb.iter())
            .map(|(x, y)| (x - y).abs())
            .sum::<f64>()
            / (pa.len() as f64)
    } else {
        0.0
    };

    log_ratios.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    let med_lr = if !log_ratios.is_empty() {
        Some(log_ratios[log_ratios.len() / 2])
    } else {
        None
    };

    CrossCorpusAlignmentReport {
        term: a.canonical_term.clone(),
        corpus_a: a.corpus,
        corpus_b: b.corpus,
        overlaps_corpora_flag: a.corpus.overlaps_with(b.corpus),
        joint_observed_years: pa.len(),
        both_censored_years: both_cens,
        discordant_censor_years: disc_cens,
        pearson_r_log1p: pearson_r(&la, &lb),
        pearson_r_diff_log1p: pearson_r(&da, &db),
        lins_concordance_ccc: lins_ccc(&la, &lb),
        jensen_shannon_bits: js_divergence_bits(&pa, &pb),
        median_log2_ppm_ratio: med_lr,
        mean_abs_ppm_diff: mad,
    }
}

#[cfg(test)]
mod shifted_agreement_tests {
    use super::{lins_ccc, pearson_r};

    #[test]
    fn synthetic_agreement_is_invariant_under_common_representable_offset() {
        let x = [0.0, 0.0, 1.0];
        let y = [1.0, 1.0, 2.0];
        for offset in [0.0, 2_f64.powi(40), 2_f64.powi(51)] {
            let a = x.map(|v| v + offset);
            let b = y.map(|v| v + offset);
            // Exact variance 2/9 in each vector, covariance 2/9, mean gap 1.
            assert!((lins_ccc(&a, &b) - 4.0 / 13.0).abs() < 1e-12);
            assert!((pearson_r(&a, &b) - 1.0).abs() < 1e-12);
            assert!((pearson_r(&a, &a.map(|v| -v)) + 1.0).abs() < 1e-12);
        }
    }
}
