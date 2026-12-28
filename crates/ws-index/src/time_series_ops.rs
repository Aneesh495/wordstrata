//! Native gap-aware time-series operations over Wordstrata `AnnualObservation` slices.
//!
//! Censored (`<= 40` matches), Unavailable, and MeasurableZero cells are explicitly respected:
//! only `Observed` cells enter point-value regressions unless a censored sensitivity bound is
//! requested, preventing false downward bias in rolling correlation or breakpoint sweeps.

use serde::{Deserialize, Serialize};
use ws_core::{AnnualObservation, ObservationStatus};

/// Rolling Pearson correlation calculated over overlapping `Observed` years in two series.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MovingCorrPoint {
    pub end_year: i16,
    pub start_year: i16,
    pub observed_pairs: usize,
    pub pearson_r: f64,
}

/// Decadal / baseline lift ratio over `Observed` PPM density.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EraLiftSummary {
    pub baseline_mean_ppm: f64,
    pub baseline_observed_years: usize,
    pub post_mean_ppm: f64,
    pub post_observed_years: usize,
    pub lift_ratio: Option<f64>,
    pub post_peak_year: Option<i16>,
    pub post_peak_ppm: Option<f64>,
}

/// Fitted point + forecasted point from Holt double-exponential smoothing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HoltPoint {
    pub year: i16,
    pub observed_ppm: Option<f64>,
    pub level: f64,
    pub trend: f64,
    pub fitted_or_forecast: f64,
    pub is_forecast: bool,
}

/// Result of gap-aware Holt linear exponential smoothing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DoubleExpResult {
    pub alpha: f64,
    pub beta: f64,
    pub observed_count: usize,
    pub rmse: f64,
    pub points: Vec<HoltPoint>,
}

/// Single structural break selected by Schwarz BIC across `Observed` points.
/// Numerically indistinguishable residual minima choose the earliest split.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PiecewiseBicBreak {
    pub break_year: i16,
    pub pre_slope_ppm_per_year: f64,
    pub post_slope_ppm_per_year: f64,
    pub pre_mean_ppm: f64,
    pub post_mean_ppm: f64,
    pub bic_null: f64,
    pub bic_split: f64,
    pub delta_bic: f64,
    pub n_observed: usize,
}

fn extract_observed(series: &[AnnualObservation]) -> Vec<(i16, f64)> {
    series
        .iter()
        .filter_map(|row| match row.status {
            ObservationStatus::Observed { ppm, .. } if ppm.is_finite() => Some((row.year, ppm)),
            ObservationStatus::MeasurableZero { .. } => Some((row.year, 0.0)),
            _ => None,
        })
        .collect()
}

fn pearson_xy(pairs: &[(f64, f64)]) -> Option<f64> {
    if pairs.len() < 3 {
        return None;
    }
    let n = pairs.len() as f64;
    let mean_x = pairs.iter().map(|(x, _)| *x).sum::<f64>() / n;
    let mean_y = pairs.iter().map(|(_, y)| *y).sum::<f64>() / n;
    let mut num = 0.0_f64;
    let mut sx = 0.0_f64;
    let mut sy = 0.0_f64;
    for &(x, y) in pairs {
        let dx = x - mean_x;
        let dy = y - mean_y;
        num += dx * dy;
        sx += dx * dx;
        sy += dy * dy;
    }
    let denom = (sx * sy).sqrt();
    if denom <= 1e-18 {
        None
    } else {
        Some((num / denom).clamp(-1.0, 1.0))
    }
}

/// Computes Pearson correlation over overlapping measurable observations in trailing
/// `window`-calendar-year intervals, ending at each shared observation. A window
/// needs at least four aligned pairs; the reported start is its first measured year.
pub fn moving_pearson_correlation(
    a: &[AnnualObservation],
    b: &[AnnualObservation],
    window: usize,
) -> Vec<MovingCorrPoint> {
    let years = window.clamp(4, usize::from(u16::MAX) + 1) as i32;
    let mut map_b = std::collections::BTreeMap::new();
    for (yr, ppm) in extract_observed(b) {
        map_b.insert(yr, ppm);
    }
    let mut aligned: Vec<(i16, f64, f64)> = extract_observed(a)
        .into_iter()
        .filter_map(|(yr, va)| map_b.get(&yr).map(|&vb| (yr, va, vb)))
        .collect();

    aligned.sort_unstable_by_key(|row| row.0);
    let mut out = Vec::new();
    let mut start_idx = 0;
    for (end_idx, &(end_year, _, _)) in aligned.iter().enumerate() {
        let first_year = i32::from(end_year) - (years - 1);
        while i32::from(aligned[start_idx].0) < first_year {
            start_idx += 1;
        }
        let slice = &aligned[start_idx..=end_idx];
        if slice.len() < 4 {
            continue;
        }
        let pairs: Vec<(f64, f64)> = slice.iter().map(|&(_, x, y)| (x, y)).collect();
        if let Some(r) = pearson_xy(&pairs) {
            out.push(MovingCorrPoint {
                start_year: slice[0].0,
                end_year: slice[slice.len() - 1].0,
                observed_pairs: slice.len(),
                pearson_r: r,
            });
        }
    }
    out
}

/// Summarizes mean PPM and peak behavior inside `[baseline_start, baseline_end]` vs strictly later years.
pub fn era_lift_summary(
    series: &[AnnualObservation],
    baseline_start: i16,
    baseline_end: i16,
) -> Option<EraLiftSummary> {
    let obs = extract_observed(series);
    if obs.is_empty() {
        return None;
    }
    let base: Vec<f64> = obs
        .iter()
        .filter(|&&(yr, _)| yr >= baseline_start && yr <= baseline_end)
        .map(|&(_, ppm)| ppm)
        .collect();
    let post: Vec<(i16, f64)> = obs
        .iter()
        .copied()
        .filter(|&(yr, _)| yr > baseline_end)
        .collect();
    if base.is_empty() || post.is_empty() {
        return None;
    }
    let baseline_mean = base.iter().sum::<f64>() / (base.len() as f64);
    let post_mean = post.iter().map(|&(_, p)| p).sum::<f64>() / (post.len() as f64);
    let peak = post
        .iter()
        .copied()
        .max_by(|a, b| a.1.total_cmp(&b.1));
    let lift_ratio = if baseline_mean > 1e-12 {
        Some(post_mean / baseline_mean)
    } else {
        None
    };

    Some(EraLiftSummary {
        baseline_mean_ppm: baseline_mean,
        baseline_observed_years: base.len(),
        post_mean_ppm: post_mean,
        post_observed_years: post.len(),
        lift_ratio,
        post_peak_year: peak.map(|p| p.0),
        post_peak_ppm: peak.map(|p| p.1),
    })
}

/// Gap-aware Holt linear exponential smoothing with optional multi-year forward extrapolation.
pub fn double_exponential_smooth(
    series: &[AnnualObservation],
    alpha: f64,
    beta: f64,
    horizon: usize,
) -> DoubleExpResult {
    let a = alpha.clamp(0.02, 0.98);
    let b = beta.clamp(0.01, 0.90);
    let obs = extract_observed(series);
    if obs.is_empty() {
        return DoubleExpResult {
            alpha: a,
            beta: b,
            observed_count: 0,
            rmse: 0.0,
            points: Vec::new(),
        };
    }

    let mut level = obs[0].1;
    let mut trend = if obs.len() > 1 {
        let dt = (obs[1].0 - obs[0].0).max(1) as f64;
        (obs[1].1 - obs[0].1) / dt
    } else {
        0.0
    };

    let mut points = Vec::with_capacity(obs.len() + horizon);
    let mut sq_err = 0.0_f64;
    let mut prev_year = obs[0].0;

    for (idx, &(year, val)) in obs.iter().enumerate() {
        if idx == 0 {
            // The initial level and trend already come from this sample and
            // the next observed sample; do not advance time and update twice.
            points.push(HoltPoint {
                year,
                observed_ppm: Some(val),
                level,
                trend,
                fitted_or_forecast: val,
                is_forecast: false,
            });
            continue;
        }
        let dt = (year - prev_year).max(1) as f64;
        let pred = (level + dt * trend).max(0.0);
        if idx > 0 {
            let err = val - pred;
            sq_err += err * err;
        }
        let prev_level = level;
        level = a * val + (1.0 - a) * (level + dt * trend);
        trend = b * ((level - prev_level) / dt) + (1.0 - b) * trend;
        points.push(HoltPoint {
            year,
            observed_ppm: Some(val),
            level,
            trend,
            fitted_or_forecast: pred,
            is_forecast: false,
        });
        prev_year = year;
    }

    for h in 1..=horizon {
        let yr = prev_year.saturating_add(h as i16);
        let fc = (level + (h as f64) * trend).max(0.0);
        points.push(HoltPoint {
            year: yr,
            observed_ppm: None,
            level,
            trend,
            fitted_or_forecast: fc,
            is_forecast: true,
        });
    }

    let denom = obs.len().saturating_sub(1).max(1) as f64;
    DoubleExpResult {
        alpha: a,
        beta: b,
        observed_count: obs.len(),
        rmse: (sq_err / denom).sqrt(),
        points,
    }
}

/// Ordinary least squares slope & residual SSE for slice of `(year, value)` pairs.
fn ols_segment(seg: &[(i16, f64)]) -> (f64, f64, f64) {
    let n = seg.len() as f64;
    let mx = seg.iter().map(|&(yr, _)| yr as f64).sum::<f64>() / n;
    let my = seg.iter().map(|&(_, y)| y).sum::<f64>() / n;
    let mut sxx = 0.0_f64;
    let mut sxy = 0.0_f64;
    for &(yr, y) in seg {
        let dx = (yr as f64) - mx;
        sxx += dx * dx;
        sxy += dx * (y - my);
    }
    let slope = if sxx > 1e-12 { sxy / sxx } else { 0.0 };
    let intercept = my - slope * mx;
    let sse = seg
        .iter()
        .map(|&(yr, y)| {
            let r = y - (intercept + slope * (yr as f64));
            r * r
        })
        .sum::<f64>();
    (slope, my, sse.max(1e-15))
}

/// Sufficient state for adding a point to an ordinary least-squares line.
/// The residual update uses the one-observation innovation, not subtraction
/// of two potentially nearly equal sums of squares.
#[derive(Default)]
struct SegmentMoments {
    n: usize,
    origin_y: f64,
    mean_x: f64,
    mean_y_delta: f64,
    xx: f64,
    xy: f64,
    residual: f64,
}

impl SegmentMoments {
    fn push(&mut self, (year, value): (i16, f64)) {
        let x = f64::from(year);
        if self.n == 0 {
            self.n = 1;
            self.origin_y = value;
            self.mean_x = x;
            return;
        }
        let n = self.n as f64;
        let dx = x - self.mean_x;
        let dy = (value - self.origin_y) - self.mean_y_delta;
        let fraction = n / (n + 1.0);
        if self.xx > 0.0 {
            let innovation = dy - (self.xy / self.xx) * dx;
            self.residual += innovation * innovation / (1.0 + 1.0 / n + dx * dx / self.xx);
        } else if dx == 0.0 {
            // All years still identical: the line is a constant mean.
            self.residual += fraction * dy * dy;
        }
        // If the first distinct year arrives, the existing constant group
        // retains its residual and the new point can be fitted exactly.
        self.xx += fraction * dx * dx;
        self.xy += fraction * dx * dy;
        self.mean_x += dx / (n + 1.0);
        self.mean_y_delta += dy / (n + 1.0);
        self.n += 1;
    }

    fn fit(&self, reference: &[(i16, f64)]) -> (f64, f64, f64) {
        let slope = if self.xx > 1e-12 { self.xy / self.xx } else { 0.0 };
        let mean = self.origin_y + self.mean_y_delta;
        if !slope.is_finite() || !mean.is_finite() || !self.residual.is_finite() {
            // Preserve the previous direct calculation for exceptional inputs.
            return ols_segment(reference);
        }
        (slope, mean, self.residual.max(1e-15))
    }
}

/// Evaluates all candidate single breakpoints with one prefix and one suffix
/// regression pass. For ordinary finite data, time and storage are O(n).
pub fn piecewise_bic_breakpoint(
    series: &[AnnualObservation],
    min_segment: usize,
) -> Option<PiecewiseBicBreak> {
    let obs = extract_observed(series);
    let m = min_segment.max(4);
    if m > obs.len() / 2 {
        return None;
    }
    let n = obs.len();
    let n_f = n as f64;
    let mut prefix = vec![(0.0, 0.0, 0.0); n + 1];
    let mut suffix = prefix.clone();
    let mut moments = SegmentMoments::default();
    for (i, &point) in obs.iter().enumerate() {
        moments.push(point);
        prefix[i + 1] = moments.fit(&obs[..=i]);
    }
    moments = SegmentMoments::default();
    for (i, &point) in obs.iter().enumerate().rev() {
        moments.push(point);
        suffix[i] = moments.fit(&obs[i..]);
    }

    let (_, _, sse_null) = prefix[n];
    let bic_null = n_f * (sse_null / n_f).ln() + 2.0 * n_f.ln();
    // All splits have equal BIC complexity; compare residuals before the
    // logarithm. Use a global minimum so a chain of adjacent near-ties
    // cannot ratchet the threshold. Differences within this relative
    // binary64 resolution are reported consistently at the earliest split,
    // not interpreted as evidence for a later structural break.
    let residual_at = |split: usize| (prefix[split].2 + suffix[split].2).max(1e-15);
    let minimum = (m..=(n - m)).map(residual_at).fold(f64::INFINITY, f64::min);
    let tolerance = 64.0 * f64::EPSILON;
    let mut best: Option<PiecewiseBicBreak> = None;
    for split in m..=(n - m) {
        let (sl_l, mean_l, sse_l) = prefix[split];
        let (sl_r, mean_r, sse_r) = suffix[split];
        let sse_total = (sse_l + sse_r).max(1e-15);
        let bic_split = n_f * (sse_total / n_f).ln() + 5.0 * n_f.ln();
        let candidate = PiecewiseBicBreak {
            break_year: obs[split].0,
            pre_slope_ppm_per_year: sl_l,
            post_slope_ppm_per_year: sl_r,
            pre_mean_ppm: mean_l,
            post_mean_ppm: mean_r,
            bic_null,
            bic_split,
            delta_bic: bic_null - bic_split,
            n_observed: n,
        };
        if minimum.is_finite() {
            if sse_total.is_finite() && sse_total - minimum <= tolerance * minimum.max(sse_total) {
                return Some(candidate);
            }
        } else if best.as_ref().map_or(true, |prev| candidate.bic_split < prev.bic_split) {
            // Preserve the exceptional nonfinite-input fallback.
            best = Some(candidate);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn observed(year: i16, ppm: f64) -> AnnualObservation {
        AnnualObservation {
            year,
            corpus: ws_core::CorpusId::EngUs2020,
            view: ws_core::QueryView::CaseFoldedSurface,
            status: ObservationStatus::Observed {
                ppm,
                match_count: 100,
                volume_count: 1,
                doc_rate_ppm: None,
            },
        }
    }

    #[test]
    fn holt_linear_fixture_starts_at_first_observation_and_preserves_exact_trend() {
        let series = [observed(2000, 2.0), observed(2001, 5.0), observed(2004, 14.0)];
        for (alpha, beta) in [(0.2, 0.3), (0.7, 0.5)] {
            let out = double_exponential_smooth(&series, alpha, beta, 2);
            assert_eq!(out.observed_count, 3);
            assert_eq!(out.points[0].fitted_or_forecast, 2.0);
            assert_eq!(out.points[0].level, 2.0);
            assert!((out.rmse).abs() < 1e-12);
            for (point, expected) in out.points.iter().zip([2.0, 5.0, 14.0, 17.0, 20.0]) {
                assert!((point.fitted_or_forecast - expected).abs() < 1e-12);
                assert!((point.trend - 3.0).abs() < 1e-12);
            }
        }
        let single = double_exponential_smooth(&series[..1], 0.5, 0.5, 1);
        assert_eq!(single.points[0].fitted_or_forecast, 2.0);
        assert_eq!(single.points[1].fitted_or_forecast, 2.0);
    }

    #[test]
    fn rolling_correlation_uses_calendar_years_not_last_observations() {
        let a = [
            observed(1900, 1.0),
            observed(1901, 2.0),
            observed(1908, 3.0),
            observed(1909, 4.0),
            observed(1910, 5.0),
            observed(1911, 6.0),
        ];
        let b = a.clone().map(|row| observed(row.year, f64::from(row.year)));
        let out = moving_pearson_correlation(&a, &b, 4);
        assert_eq!(out.len(), 1);
        assert_eq!((out[0].start_year, out[0].end_year), (1908, 1911));
        assert_eq!(out[0].observed_pairs, 4);
        assert!((out[0].pearson_r - 1.0).abs() < 1e-12);
    }

    #[test]
    fn recursive_ols_matches_literal_integer_residuals_in_both_directions() {
        fn exact(segment: &[(i16, f64)]) -> f64 {
            let n = segment.len() as i128;
            let (mut sx, mut sy, mut xx, mut yy, mut xy) = (0i128, 0i128, 0i128, 0i128, 0i128);
            for &(year, value) in segment {
                let x = i128::from(year);
                let y = value as i128 - 1_000_000_000_000;
                sx += x; sy += y; xx += x*x; yy += y*y; xy += x*y;
            }
            let cxx = n * xx - sx*sx;
            let cyy = n * yy - sy*sy;
            let cxy = n * xy - sx*sy;
            if cxx == 0 { (cyy as f64 / n as f64).max(1e-15) }
            else { ((cyy*cxx-cxy*cxy) as f64 / (n*cxx) as f64).max(1e-15) }
        }
        for code in 0..4usize.pow(6) {
            let mut data = (0..6).map(|i| {
                (1500 + (i*i/2) as i16, 1e12 + ((code >> (2*i)) & 3) as f64)
            }).collect::<Vec<_>>();
            for _ in 0..2 {
                let mut acc = SegmentMoments::default();
                for i in 0..data.len() {
                    acc.push(data[i]);
                    let sse = acc.fit(&data[..=i]).2;
                    assert!((sse - exact(&data[..=i])).abs() < 1e-11);
                }
                data.reverse();
            }
        }
    }

    #[test]
    fn native_breakpoint_matches_literal_refits_and_reports_scaling() {
        use std::io::Write;
        use std::time::Instant;
        fn literal(series: &[AnnualObservation], min: usize) -> (i16, f64) {
            let observations = extract_observed(series);
            let n = observations.len() as f64;
            let mut winner = (0, f64::INFINITY);
            for split in min..=observations.len()-min {
                let a = ols_segment(&observations[..split]).2;
                let b = ols_segment(&observations[split..]).2;
                let bic = n * ((a+b).max(1e-15)/n).ln() + 5.0*n.ln();
                if bic < winner.1 { winner = (observations[split].0, bic); }
            }
            winner
        }
        for size in [64, 256, 4096] {
            let series: Vec<_> = (0..size)
                .filter(|i| i % 13 != 0)
                .map(|i| {
                    let v = if i < size/2 { 2.0 + 0.25*i as f64 }
                        else { 10.0 + 0.75*i as f64 };
                    observed(1500 + i as i16, v + ((i*17)%11) as f64 / 13.0)
                }).collect();
            let t = Instant::now();
            let reference = literal(&series, 4);
            let old_us = t.elapsed().as_micros();
            let t = Instant::now();
            let result = piecewise_bic_breakpoint(&series, 4).unwrap();
            let new_us = t.elapsed().as_micros();
            assert_eq!(result.break_year, reference.0);
            assert!((result.bic_split - reference.1).abs() < 1e-7 * (1.0 + reference.1.abs()));
            assert_eq!(result.n_observed, series.len());
            writeln!(std::io::stderr(), "native-bic points={} literal-us={} recursive-us={}",
                     series.len(), old_us, new_us).unwrap();
        }
        assert!(piecewise_bic_breakpoint(&[observed(1, 1.0)], usize::MAX).is_none());
    }

    #[test]
    fn equal_bic_splits_choose_earliest_without_masking_resolved_perturbations() {
        // Exact integer least-squares residuals: split 4 = 131/42,
        // split 5 = 17/5, split 6 = 131/42. Years are sampled, not filled.
        let values = [2.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        let build = |delta: f64| values.iter().enumerate().map(|(i, &v)|
            observed(1600 + 7*i as i16, v + if i == 0 { delta } else { 0.0 })
        ).collect::<Vec<_>>();
        let tied = piecewise_bic_breakpoint(&build(0.0), 4).unwrap();
        assert_eq!(tied.break_year, 1628, "numerically equal BIC splits choose the earliest");
        assert_eq!(tied.n_observed, 10);
        assert_eq!(piecewise_bic_breakpoint(&build(-0.001), 4).unwrap().break_year, 1642);
        assert_eq!(piecewise_bic_breakpoint(&build(0.001), 4).unwrap().break_year, 1628);

        // A full 400-year grid with ten measured years, and explicit censoring
        // elsewhere, has the same observed evidence as its compact series.
        let sparse: Vec<_> = (0..400).map(|i| {
            let year = 1600 + i as i16;
            if i % 40 == 0 { observed(year, values[i / 40]) }
            else {
                let mut row = observed(year, 0.0);
                row.status = ObservationStatus::CensoredBelowThreshold {
                    upper_bound_corpus_total: 40, upper_bound_ppm: Some(100.0),
                };
                row
            }
        }).collect();
        let compact: Vec<_> = (0..10).map(|i| observed(1600 + 40*i as i16, values[i])).collect();
        let result = piecewise_bic_breakpoint(&sparse, 4).unwrap();
        assert_eq!(result, piecewise_bic_breakpoint(&compact, 4).unwrap());
        assert_eq!(result.n_observed, 10);
        assert_eq!(result.break_year, 1760);
    }
}
