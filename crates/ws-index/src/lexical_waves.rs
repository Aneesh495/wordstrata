//! Diachronic lexical diffusion archetype classifier, CAGR pre/post peak velocity,
//! half-life persistence index, and Kleinberg-style burstiness scorer.

use crate::engine::SeriesQueryResponse;
use serde::{Deserialize, Serialize};
use ws_core::{CorpusId, ObservationStatus};

/// Trajectory archetype describing qualitative lexical diffusion dynamics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiffusionArchetype {
    EmergentNeologism,
    SustainedGrowth,
    OscillatingFad,
    SecularDecline,
    DormantRevival,
    PlateauedCore,
    InsufficientSignal,
}

/// Structured trajectory metrics returned by [`classify_lexical_wave`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LexicalWaveReport {
    pub term: String,
    pub corpus: CorpusId,
    pub archetype: DiffusionArchetype,
    pub observed_years: usize,
    pub onset_year: Option<i16>,
    pub peak_year: Option<i16>,
    pub peak_ppm: Option<f64>,
    pub takeoff_cagr_pct: Option<f64>,
    pub post_peak_cagr_pct: Option<f64>,
    pub half_life_after_peak_years: Option<i16>,
    pub burstiness_cv: f64,
    pub local_peaks_count: usize,
}

fn cagr_pct(start_val: f64, end_val: f64, years_span: i16) -> Option<f64> {
    if years_span <= 0 || start_val <= 1e-9 || end_val <= 1e-9 {
        return None;
    }
    let ratio = end_val / start_val;
    let rate = ratio.powf(1.0 / (years_span as f64)) - 1.0;
    Some(rate * 100.0)
}

/// Classifies the empirical trajectory of a queried `SeriesQueryResponse` strictly over
/// `Observed` years without conflating `CensoredBelowThreshold` cells with zero.
pub fn classify_lexical_wave(resp: &SeriesQueryResponse) -> LexicalWaveReport {
    let obs: Vec<(i16, f64)> = resp
        .series
        .iter()
        .filter_map(|r| match r.status {
            ObservationStatus::Observed { ppm, .. } if ppm.is_finite() => Some((r.year, ppm)),
            _ => None,
        })
        .collect();

    if obs.len() < 8 {
        return LexicalWaveReport {
            term: resp.canonical_term.clone(),
            corpus: resp.corpus,
            archetype: DiffusionArchetype::InsufficientSignal,
            observed_years: obs.len(),
            onset_year: obs.first().map(|p| p.0),
            peak_year: None,
            peak_ppm: None,
            takeoff_cagr_pct: None,
            post_peak_cagr_pct: None,
            half_life_after_peak_years: None,
            burstiness_cv: 0.0,
            local_peaks_count: 0,
        };
    }

    let first_yr = obs[0].0;
    let last_yr = obs[obs.len() - 1].0;
    let first_ppm = obs[0].1;
    let last_ppm = obs[obs.len() - 1].1;
    let mean_ppm = obs.iter().map(|p| p.1).sum::<f64>() / (obs.len() as f64);
    let sd_ppm = (obs
        .iter()
        .map(|p| (p.1 - mean_ppm) * (p.1 - mean_ppm))
        .sum::<f64>()
        / (obs.len() as f64))
        .sqrt();
    let burstiness_cv = if mean_ppm > 1e-12 { sd_ppm / mean_ppm } else { 0.0 };

    let (peak_idx, &(peak_yr, peak_val)) = obs
        .iter()
        .enumerate()
        .max_by(|a, b| a.1 .1.total_cmp(&b.1 .1))
        .unwrap();

    // Count local maxima exceeding 65% of global peak and separated by >= 3 steps
    let mut local_peaks = 0usize;
    let mut last_local_idx = 0usize;
    for i in 1..(obs.len() - 1) {
        if obs[i].1 > obs[i - 1].1
            && obs[i].1 >= obs[i + 1].1
            && obs[i].1 >= 0.65 * peak_val
            && (local_peaks == 0 || i - last_local_idx >= 3)
        {
            local_peaks += 1;
            last_local_idx = i;
        }
    }

    let takeoff = cagr_pct(first_ppm.max(1e-4), peak_val, peak_yr - first_yr);
    let post_decay = cagr_pct(peak_val, last_ppm.max(1e-4), last_yr - peak_yr);

    let mut half_life: Option<i16> = None;
    for &(yr, val) in &obs[peak_idx..] {
        if yr > peak_yr && val <= 0.5 * peak_val {
            half_life = Some(yr - peak_yr);
            break;
        }
    }

    // Check dormant gap: long stretch below 15% of peak followed by late revival > 50% of peak
    let min_mid = obs
        .iter()
        .skip(obs.len() / 4)
        .take(obs.len() / 2)
        .map(|p| p.1)
        .fold(f64::INFINITY, f64::min);
    let has_dormant_dip = min_mid < 0.15 * peak_val && first_ppm > 0.3 * peak_val && last_ppm > 0.45 * peak_val;

    let archetype = if first_yr >= 1970 && last_yr - peak_yr <= 12 && last_ppm > 0.6 * peak_val {
        DiffusionArchetype::EmergentNeologism
    } else if has_dormant_dip {
        DiffusionArchetype::DormantRevival
    } else if peak_yr - first_yr <= 15 && last_ppm < 0.35 * peak_val && peak_val > 3.0 * first_ppm {
        DiffusionArchetype::SecularDecline
    } else if local_peaks >= 3 && burstiness_cv > 0.7 {
        DiffusionArchetype::OscillatingFad
    } else if last_ppm > 1.8 * first_ppm && last_ppm >= 0.65 * peak_val {
        DiffusionArchetype::SustainedGrowth
    } else if first_ppm > 1.8 * last_ppm {
        DiffusionArchetype::SecularDecline
    } else {
        DiffusionArchetype::PlateauedCore
    };

    LexicalWaveReport {
        term: resp.canonical_term.clone(),
        corpus: resp.corpus,
        archetype,
        observed_years: obs.len(),
        onset_year: Some(first_yr),
        peak_year: Some(peak_yr),
        peak_ppm: Some(peak_val),
        takeoff_cagr_pct: takeoff,
        post_peak_cagr_pct: post_decay,
        half_life_after_peak_years: half_life,
        burstiness_cv,
        local_peaks_count: local_peaks,
    }
}
