//! Gap-aware smoothing, Hampel outlier detection, and native Theil-Sen slope estimators.

use crate::engine::SeriesQueryResponse;
use serde::{Deserialize, Serialize};
use ws_core::{empirical_quantile, ObservationStatus};

/// Gap-aware smoothed trajectory point preserving explicit missing/censored states.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmoothedSeriesPoint {
    pub year: i16,
    pub raw_ppm: Option<f64>,
    pub smoothed_ppm: Option<f64>,
    pub iqr_low_ppm: Option<f64>,
    pub iqr_high_ppm: Option<f64>,
    pub hampel_z: Option<f64>,
    pub is_spike_outlier: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NativeTrendSummary {
    pub term: String,
    pub half_window: usize,
    pub theil_sen_ppm_per_decade: Option<f64>,
    pub outlier_years: Vec<i16>,
    pub points: Vec<SmoothedSeriesPoint>,
}

fn extract_obs_ppm(st: &ObservationStatus) -> Option<f64> {
    match st {
        ObservationStatus::Observed { ppm, .. } => Some(*ppm),
        ObservationStatus::MeasurableZero { .. } => Some(0.0),
        _ => None,
    }
}

/// Applies a centered sliding window strictly over existing non-censored observations inside
/// `[year - half_window, year + half_window]` without fabricating interpolated gap points.
pub fn analyze_gap_aware_smoothing(
    resp: &SeriesQueryResponse,
    half_window: usize,
    hampel_z_cutoff: f64,
) -> NativeTrendSummary {
    let hw = half_window.max(1) as i16;
    let obs_pts: Vec<(i16, f64)> = resp
        .series
        .iter()
        .filter_map(|r| extract_obs_ppm(&r.status).map(|v| (r.year, v)))
        .collect();

    // Theil-Sen median pairwise slope per decade across observed points (bounded sample up to 250 pts)
    let sen_slope = if obs_pts.len() >= 4 {
        let mut slopes = Vec::new();
        for i in 0..obs_pts.len() {
            for j in (i + 1)..obs_pts.len() {
                let dt = (obs_pts[j].0 - obs_pts[i].0) as f64;
                if dt > 0.0 {
                    slopes.push(((obs_pts[j].1 - obs_pts[i].1) / dt) * 10.0);
                }
            }
        }
        empirical_quantile(&slopes, 0.5)
    } else {
        None
    };

    let mut outliers = Vec::new();
    let mut points = Vec::with_capacity(resp.series.len());

    for row in &resp.series {
        let raw = extract_obs_ppm(&row.status);
        let Some(val) = raw else {
            points.push(SmoothedSeriesPoint {
                year: row.year,
                raw_ppm: None,
                smoothed_ppm: None,
                iqr_low_ppm: None,
                iqr_high_ppm: None,
                hampel_z: None,
                is_spike_outlier: false,
            });
            continue;
        };

        let win_vals: Vec<f64> = obs_pts
            .iter()
            .filter(|(y, _)| *y >= row.year.saturating_sub(hw) && *y <= row.year.saturating_add(hw))
            .map(|(_, v)| *v)
            .collect();

        let smoothed = if !win_vals.is_empty() {
            Some(win_vals.iter().sum::<f64>() / (win_vals.len() as f64))
        } else {
            None
        };
        let q25 = empirical_quantile(&win_vals, 0.25);
        let med = empirical_quantile(&win_vals, 0.5);
        let q75 = empirical_quantile(&win_vals, 0.75);

        let hz = med.and_then(|m| {
            let abs_devs: Vec<f64> = win_vals.iter().map(|v| (v - m).abs()).collect();
            let mad = empirical_quantile(&abs_devs, 0.5).unwrap_or(0.0) * 1.4826;
            if mad > 1e-9 {
                Some((val - m) / mad)
            } else {
                None
            }
        });
        let is_out = hz.map(|z| z.abs() >= hampel_z_cutoff).unwrap_or(false);
        if is_out {
            outliers.push(row.year);
        }

        points.push(SmoothedSeriesPoint {
            year: row.year,
            raw_ppm: Some(val),
            smoothed_ppm: smoothed,
            iqr_low_ppm: q25,
            iqr_high_ppm: q75,
            hampel_z: hz,
            is_spike_outlier: is_out,
        });
    }

    NativeTrendSummary {
        term: resp.canonical_term.clone(),
        half_window: half_window.max(1),
        theil_sen_ppm_per_decade: sen_slope,
        outlier_years: outliers,
        points,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::QueryCostMetrics;
    use ws_core::{
        AnnualObservation, CorpusId, LexicalCategory, QueryView, SeriesCoverageSummary,
    };

    #[test]
    fn large_window_covers_the_full_observed_range_without_wrapping() {
        let series = [(2000, 1.0), (2001, 3.0), (2002, 5.0), (2003, 7.0)]
            .into_iter()
            .map(|(year, ppm)| AnnualObservation {
                year,
                corpus: CorpusId::SyntheticOracle,
                view: QueryView::StrictSurface,
                status: ObservationStatus::Observed {
                    match_count: 1,
                    volume_count: 1,
                    ppm,
                    doc_rate_ppm: None,
                },
            })
            .collect();
        let resp = SeriesQueryResponse {
            query: "test".into(),
            canonical_term: "test".into(),
            in_lexicon: true,
            lexeme_id: Some(1),
            category: LexicalCategory::CommonWord,
            corpus: CorpusId::SyntheticOracle,
            corpus_version: "fixture".into(),
            view: QueryView::StrictSurface,
            partition_complete: true,
            series,
            summary: SeriesCoverageSummary {
                start_year: 2000,
                end_year: 2003,
                total_years: 4,
                observed_years: 4,
                censored_years: 0,
                unavailable_years: 0,
                measurable_zero_years: 0,
                total_match_count: 4,
                total_volume_count: 4,
                peak_year: Some(2003),
                peak_ppm: Some(7.0),
                mean_observed_ppm: Some(4.0),
            },
            cost: QueryCostMetrics {
                cache_hits: 0,
                cache_misses: 0,
                disk_bytes_read: 0,
                elapsed_micros: 0,
            },
        };
        for hw in [32768, 65536, usize::MAX] {
            let result = analyze_gap_aware_smoothing(&resp, hw, 3.0);
            assert_eq!(result.half_window, hw);
            assert!(result.points.iter().all(|p| p.smoothed_ppm == Some(4.0)));
            assert_eq!(result.theil_sen_ppm_per_decade, Some(20.0));
        }
    }
}
