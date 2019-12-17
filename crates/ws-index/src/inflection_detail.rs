//! Per-inflection family decomposition keeping each form distinct (no silent collapsing).

use crate::engine::{SeriesQueryRequest, WordstrataEngine};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use ws_core::{generate_regular_inflections, CorpusId, QueryView, Result};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InflectionFormSummary {
    pub form: String,
    pub total_match_count: u64,
    pub total_volume_count: u64,
    pub mean_observed_ppm: Option<f64>,
    pub peak_year: Option<i16>,
    pub peak_ppm: Option<f64>,
    pub family_share: f64,
    pub in_lexicon: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InflectionBreakdown {
    pub base_term: String,
    pub corpus: CorpusId,
    pub start_year: i16,
    pub end_year: i16,
    pub combined_family_matches: u64,
    pub forms: Vec<InflectionFormSummary>,
}

/// Breaks down a root lemma's regular morphological inflections and US/GB counterparts
/// across `[start_year, end_year]` so users see which exact forms drive family trends.
pub fn analyze_inflection_family(
    engine: &WordstrataEngine,
    base_term: &str,
    corpus: CorpusId,
    start_year: i16,
    end_year: i16,
) -> Result<InflectionBreakdown> {
    let base = base_term.trim().to_ascii_lowercase();
    let mut forms_set = BTreeSet::new();
    forms_set.insert(base.clone());
    for f in generate_regular_inflections(&base, None) {
        forms_set.insert(f);
    }
    if let Some(entry) = engine.lexicon().lookup_exact(&base) {
        for v in &entry.variant_counterparts {
            forms_set.insert(v.clone());
        }
        for inf in &entry.inflections {
            forms_set.insert(inf.clone());
        }
    }

    let mut rows = Vec::new();
    let mut total_matches = 0u64;
    for form in forms_set {
        let resp = engine.query_series(&SeriesQueryRequest {
            term: form,
            corpus,
            view: QueryView::CaseFoldedSurface,
            start_year,
            end_year,
        })?;
        total_matches = total_matches.saturating_add(resp.summary.total_match_count);
        rows.push(InflectionFormSummary {
            form: resp.canonical_term,
            total_match_count: resp.summary.total_match_count,
            total_volume_count: resp.summary.total_volume_count,
            mean_observed_ppm: resp.summary.mean_observed_ppm,
            peak_year: resp.summary.peak_year,
            peak_ppm: resp.summary.peak_year.and(resp.summary.peak_ppm),
            family_share: 0.0,
            in_lexicon: resp.in_lexicon,
        });
    }

    for r in &mut rows {
        r.family_share = if total_matches > 0 {
            (r.total_match_count as f64) / (total_matches as f64)
        } else {
            0.0
        };
    }
    rows.sort_by(|a, b| {
        b.total_match_count
            .cmp(&a.total_match_count)
            .then_with(|| a.form.cmp(&b.form))
    });

    Ok(InflectionBreakdown {
        base_term: base,
        corpus,
        start_year,
        end_year,
        combined_family_matches: total_matches,
        forms: rows,
    })
}
