use crate::types::{
    AnnualObservation, CorpusId, DenominatorRow, ObservationStatus, QueryView,
    UnavailabilityReason,
};
use crate::units::{censoring_upper_bound_ppm, compute_doc_rate_ppm, compute_ppm};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Resolved summary statistics across a contiguous requested year range.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeriesCoverageSummary {
    pub start_year: i16,
    pub end_year: i16,
    pub total_years: usize,
    pub observed_years: usize,
    pub censored_years: usize,
    pub unavailable_years: usize,
    pub measurable_zero_years: usize,
    pub total_match_count: u64,
    pub total_volume_count: u64,
    pub peak_year: Option<i16>,
    pub peak_ppm: Option<f64>,
    pub mean_observed_ppm: Option<f64>,
}

/// Resolves the exact observation status for a single `(corpus, view, year)` cell without
/// ever fabricating zero for missing or censored entries.
pub fn resolve_observation_status(
    corpus: CorpusId,
    year: i16,
    denominators: &BTreeMap<i16, DenominatorRow>,
    partition_ingested: bool,
    ngram_order_supported: bool,
    observed: Option<(u64, u64)>,
) -> ObservationStatus {
    if !ngram_order_supported {
        return ObservationStatus::Unavailable {
            reason: UnavailabilityReason::NgramOrderExceedsIngested,
        };
    }
    if !partition_ingested {
        return ObservationStatus::Unavailable {
            reason: UnavailabilityReason::PartitionNotIngested,
        };
    }

    let Some(denom) = denominators.get(&year) else {
        return ObservationStatus::Unavailable {
            reason: UnavailabilityReason::YearOutsideCorpusSpan,
        };
    };

    if denom.match_count == 0 {
        return ObservationStatus::Unavailable {
            reason: UnavailabilityReason::YearZeroDenominator,
        };
    }

    if let Some((match_count, volume_count)) = observed {
        if match_count == 0 && corpus.is_raw_enumerated() {
            return ObservationStatus::MeasurableZero {
                total_tokens: denom.match_count,
                total_docs: denom.volume_count,
            };
        }
        let ppm = compute_ppm(match_count, denom).unwrap_or(0.0);
        let doc_rate_ppm = compute_doc_rate_ppm(volume_count, denom);
        return ObservationStatus::Observed {
            match_count,
            volume_count,
            ppm,
            doc_rate_ppm,
        };
    }

    if let Some(floor) = corpus.censoring_floor() {
        ObservationStatus::CensoredBelowThreshold {
            upper_bound_corpus_total: floor,
            upper_bound_ppm: censoring_upper_bound_ppm(floor, denom),
        }
    } else {
        ObservationStatus::MeasurableZero {
            total_tokens: denom.match_count,
            total_docs: denom.volume_count,
        }
    }
}

/// Resolves a full annual series across `[start_year, end_year]` and computes coverage metrics.
pub fn resolve_annual_series(
    corpus: CorpusId,
    view: QueryView,
    start_year: i16,
    end_year: i16,
    denominators: &BTreeMap<i16, DenominatorRow>,
    partition_ingested: bool,
    ngram_order_supported: bool,
    observed_by_year: &BTreeMap<i16, (u64, u64)>,
) -> (Vec<AnnualObservation>, SeriesCoverageSummary) {
    let mut series = Vec::new();
    let mut observed_years = 0usize;
    let mut censored_years = 0usize;
    let mut unavailable_years = 0usize;
    let mut measurable_zero_years = 0usize;
    let mut total_match_count = 0u64;
    let mut total_volume_count = 0u64;
    let mut peak_year = None;
    let mut peak_ppm: Option<f64> = None;
    let mut ppm_sum = 0.0f64;

    for year in start_year..=end_year {
        let obs = observed_by_year.get(&year).copied();
        let status = resolve_observation_status(
            corpus,
            year,
            denominators,
            partition_ingested,
            ngram_order_supported,
            obs,
        );
        match &status {
            ObservationStatus::Observed {
                match_count,
                volume_count,
                ppm,
                ..
            } => {
                observed_years += 1;
                total_match_count += *match_count;
                total_volume_count += *volume_count;
                ppm_sum += *ppm;
                if peak_ppm.map_or(true, |p| *ppm > p) {
                    peak_ppm = Some(*ppm);
                    peak_year = Some(year);
                }
            }
            ObservationStatus::CensoredBelowThreshold { .. } => censored_years += 1,
            ObservationStatus::Unavailable { .. } => unavailable_years += 1,
            ObservationStatus::MeasurableZero { .. } => measurable_zero_years += 1,
        }
        series.push(AnnualObservation {
            year,
            corpus,
            view,
            status,
        });
    }

    let mean_observed_ppm = if observed_years > 0 {
        Some(ppm_sum / observed_years as f64)
    } else {
        None
    };

    let summary = SeriesCoverageSummary {
        start_year,
        end_year,
        total_years: series.len(),
        observed_years,
        censored_years,
        unavailable_years,
        measurable_zero_years,
        total_match_count,
        total_volume_count,
        peak_year,
        peak_ppm,
        mean_observed_ppm,
    };

    (series, summary)
}
