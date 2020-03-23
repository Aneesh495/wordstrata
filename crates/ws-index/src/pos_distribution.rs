//! Native Part-of-Speech (POS) distribution, Shannon tag entropy, and nominalization
//! drift analyzer operating strictly on POS-segregated `QueryView::PosTagged` views.

use crate::engine::{SeriesQueryRequest, WordstrataEngine};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use ws_core::{CorpusId, ObservationStatus, PosTag, QueryView, Result};

const CONTENT_POS_TAGS: [PosTag; 5] = [
    PosTag::Noun,
    PosTag::Verb,
    PosTag::Adj,
    PosTag::Adv,
    PosTag::Propn,
];

/// Decade-level POS mass breakdown and functional nominalization index.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecadePosBreakdown {
    pub decade: i16,
    pub total_pos_ppm: f64,
    pub shares: BTreeMap<String, f64>,
    pub shannon_entropy_bits: f64,
    pub noun_to_verb_ratio: Option<f64>,
}

/// Complete POS drift report for one `(term, corpus)` pair.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PosDistributionReport {
    pub term: String,
    pub corpus: CorpusId,
    pub start_year: i16,
    pub end_year: i16,
    pub dominant_pos: Option<String>,
    pub nominalization_shift: Option<f64>,
    pub mean_entropy_bits: f64,
    pub decades: Vec<DecadePosBreakdown>,
}

fn tag_label(tag: PosTag) -> &'static str {
    match tag {
        PosTag::Noun => "NOUN",
        PosTag::Verb => "VERB",
        PosTag::Adj => "ADJ",
        PosTag::Adv => "ADV",
        PosTag::Propn => "PROPN",
        _ => "OTHER",
    }
}

/// Queries segregated POS-tagged views (`NOUN`, `VERB`, `ADJ`, `ADV`, `PROPN`) across `start_year..=end_year`
/// without conflating untagged rows, computing decade shares, entropy, and noun-vs-verb shift.
pub fn analyze_pos_distribution(
    engine: &WordstrataEngine,
    term: &str,
    corpus: CorpusId,
    start_year: i16,
    end_year: i16,
) -> Result<PosDistributionReport> {
    // Decade -> PosLabel -> SumPPM
    let mut bucket_ppm: BTreeMap<i16, BTreeMap<String, f64>> = BTreeMap::new();
    let mut global_totals: BTreeMap<String, f64> = BTreeMap::new();

    for tag in CONTENT_POS_TAGS {
        let lbl = tag_label(tag).to_string();
        let resp = engine.query_series(&SeriesQueryRequest {
            term: term.to_string(),
            corpus,
            view: QueryView::PosTagged(tag),
            start_year,
            end_year,
        })?;
        for row in &resp.series {
            if let ObservationStatus::Observed { ppm, .. } = row.status {
                if ppm.is_finite() && ppm > 0.0 {
                    let dec = (row.year / 10) * 10;
                    let dec_map = bucket_ppm.entry(dec).or_default();
                    *dec_map.entry(lbl.clone()).or_insert(0.0) += ppm;
                    *global_totals.entry(lbl.clone()).or_insert(0.0) += ppm;
                }
            }
        }
    }

    let mut decades = Vec::with_capacity(bucket_ppm.len());
    let mut entropy_acc = 0.0_f64;

    for (dec, counts) in bucket_ppm {
        let total: f64 = counts.values().sum();
        if total <= 0.0 {
            continue;
        }
        let mut shares = BTreeMap::new();
        let mut h = 0.0_f64;
        for tag in CONTENT_POS_TAGS {
            let lbl = tag_label(tag);
            let p = counts.get(lbl).copied().unwrap_or(0.0) / total;
            shares.insert(lbl.to_string(), (p * 10_000.0).round() / 10_000.0);
            if p > 1e-12 {
                h -= p * p.log2();
            }
        }
        let noun_s = shares.get("NOUN").copied().unwrap_or(0.0);
        let verb_s = shares.get("VERB").copied().unwrap_or(0.0);
        let nv_ratio = if verb_s > 1e-6 {
            Some(noun_s / verb_s)
        } else {
            None
        };
        entropy_acc += h;
        decades.push(DecadePosBreakdown {
            decade: dec,
            total_pos_ppm: total,
            shares,
            shannon_entropy_bits: (h * 10_000.0).round() / 10_000.0,
            noun_to_verb_ratio: nv_ratio,
        });
    }

    let dominant_pos = global_totals
        .into_iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(k, _)| k);

    let mean_entropy_bits = if decades.is_empty() {
        0.0
    } else {
        entropy_acc / (decades.len() as f64)
    };

    let nominalization_shift = if decades.len() >= 2 {
        let first_n = decades[0].shares.get("NOUN").copied().unwrap_or(0.0);
        let last_n = decades[decades.len() - 1]
            .shares
            .get("NOUN")
            .copied()
            .unwrap_or(0.0);
        Some(last_n - first_n)
    } else {
        None
    };

    Ok(PosDistributionReport {
        term: term.to_string(),
        corpus,
        start_year,
        end_year,
        dominant_pos,
        nominalization_shift,
        mean_entropy_bits,
        decades,
    })
}
