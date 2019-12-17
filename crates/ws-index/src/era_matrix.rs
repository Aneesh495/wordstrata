//! Decade and historical-era cohort summarization over typed 4-state series.

use crate::engine::SeriesQueryResponse;
use serde::{Deserialize, Serialize};
use ws_core::{empirical_quantile, CorpusId, ObservationStatus};

/// Aggregated statistics for one calendar window, strictly segregating observability states.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EraBucket {
    pub label: String,
    pub start_year: i16,
    pub end_year: i16,
    pub observed_years: usize,
    pub censored_years: usize,
    pub unavailable_years: usize,
    pub measurable_zero_years: usize,
    pub total_match_count: u64,
    pub total_volume_count: u64,
    pub mean_observed_ppm: Option<f64>,
    pub median_observed_ppm: Option<f64>,
    pub q90_observed_ppm: Option<f64>,
    pub peak_ppm: Option<f64>,
    pub peak_year: Option<i16>,
}

/// Complete historical-era breakdown for a queried lexical trajectory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EraMatrixReport {
    pub term: String,
    pub corpus: CorpusId,
    pub eras: Vec<EraBucket>,
    pub decades: Vec<EraBucket>,
}

fn summarize_window(
    label: String,
    start: i16,
    end: i16,
    resp: &SeriesQueryResponse,
) -> EraBucket {
    let mut obs_y = 0usize;
    let mut cens_y = 0usize;
    let mut unavail_y = 0usize;
    let mut zero_y = 0usize;
    let mut total_m = 0u64;
    let mut total_v = 0u64;
    let mut ppms = Vec::new();
    let mut peak_ppm: Option<f64> = None;
    let mut peak_year: Option<i16> = None;

    for row in &resp.series {
        if row.year < start || row.year > end {
            continue;
        }
        match &row.status {
            ObservationStatus::Observed {
                match_count,
                volume_count,
                ppm,
                ..
            } => {
                obs_y += 1;
                total_m = total_m.saturating_add(*match_count);
                total_v = total_v.saturating_add(*volume_count);
                ppms.push(*ppm);
                if peak_ppm.map(|p| *ppm > p).unwrap_or(true) {
                    peak_ppm = Some(*ppm);
                    peak_year = Some(row.year);
                }
            }
            ObservationStatus::MeasurableZero { .. } => {
                zero_y += 1;
                ppms.push(0.0);
            }
            ObservationStatus::CensoredBelowThreshold { .. } => {
                cens_y += 1;
            }
            ObservationStatus::Unavailable { .. } => {
                unavail_y += 1;
            }
        }
    }

    let mean = if !ppms.is_empty() {
        Some(ppms.iter().sum::<f64>() / (ppms.len() as f64))
    } else {
        None
    };

    EraBucket {
        label,
        start_year: start,
        end_year: end,
        observed_years: obs_y,
        censored_years: cens_y,
        unavailable_years: unavail_y,
        measurable_zero_years: zero_y,
        total_match_count: total_m,
        total_volume_count: total_v,
        mean_observed_ppm: mean,
        median_observed_ppm: empirical_quantile(&ppms, 0.5),
        q90_observed_ppm: empirical_quantile(&ppms, 0.9),
        peak_ppm,
        peak_year,
    }
}

/// Computes canonical broad historical eras and 10-year decade buckets for `resp`.
pub fn summarize_series_by_era(resp: &SeriesQueryResponse) -> EraMatrixReport {
    let era_defs = [
        ("Early Print (1800-1859)", 1800i16, 1859i16),
        ("Industrialization (1860-1919)", 1860, 1919),
        ("Mid-Century (1920-1969)", 1920, 1969),
        ("Contemporary (1970-2024)", 1970, 2024),
    ];

    let eras = era_defs
        .iter()
        .map(|(lbl, a, b)| summarize_window((*lbl).to_string(), *a, *b, resp))
        .collect();

    let min_yr = resp.summary.start_year;
    let max_yr = resp.summary.end_year;
    let first_dec = (min_yr / 10) * 10;
    let last_dec = (max_yr / 10) * 10;
    let mut decades = Vec::new();
    let mut dec = first_dec;
    while dec <= last_dec {
        let dec_end = (dec + 9).min(max_yr);
        let dec_start = dec.max(min_yr);
        if dec_start <= dec_end {
            decades.push(summarize_window(
                format!("{dec}s"),
                dec_start,
                dec_end,
                resp,
            ));
        }
        dec = dec.saturating_add(10);
    }

    EraMatrixReport {
        term: resp.canonical_term.clone(),
        corpus: resp.corpus,
        eras,
        decades,
    }
}
