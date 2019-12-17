//! Bounded wildcard (`*`, `?`) lexicon matcher & ranked corpus frequency explorer.

use crate::engine::{SeriesQueryRequest, WordstrataEngine};
use serde::{Deserialize, Serialize};
use ws_core::{CorpusId, QueryView, Result};

/// Ranked lexicon candidate matching a glob pattern along with corpus prevalence stats.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WildcardMatchRow {
    pub term: String,
    pub total_match_count: u64,
    pub total_volume_count: u64,
    pub mean_observed_ppm: Option<f64>,
    pub peak_ppm: Option<f64>,
    pub peak_year: Option<i16>,
    pub observed_years: usize,
    pub share_of_matched_mass: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WildcardQueryResult {
    pub pattern: String,
    pub corpus: CorpusId,
    pub start_year: i16,
    pub end_year: i16,
    pub candidates_scanned: usize,
    pub total_matched_mass: u64,
    pub matches: Vec<WildcardMatchRow>,
}

/// Deterministic glob matcher supporting `*` (0+ chars) and `?` (single char).
pub fn wildcard_matches(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut match_ti = 0usize;

    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            match_ti = ti;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            match_ti += 1;
            ti = match_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

/// Evaluates up to `max_candidates` lexicon terms matching `pattern` against `corpus`
/// and returns candidates sorted by total observed frequency without double-counting.
pub fn query_wildcard_pattern(
    engine: &WordstrataEngine,
    pattern: &str,
    corpus: CorpusId,
    start_year: i16,
    end_year: i16,
    max_candidates: usize,
) -> Result<WildcardQueryResult> {
    let clean_pat = pattern.trim().to_ascii_lowercase();
    let cap = max_candidates.clamp(1, 60);

    // If pattern starts with a literal prefix before the first wildcard, prune via Trie first.
    let literal_prefix: String = clean_pat
        .chars()
        .take_while(|&c| c != '*' && c != '?')
        .collect();

    let candidate_terms: Vec<String> = if literal_prefix.len() >= 2 {
        let (hits, _) = engine
            .lexicon()
            .trie
            .prefix_search(&literal_prefix, cap * 8, 12_000);
        hits.into_iter()
            .map(|h| h.term)
            .filter(|t| wildcard_matches(&clean_pat, t))
            .take(cap)
            .collect()
    } else {
        engine
            .lexicon()
            .entries
            .iter()
            .map(|e| e.canonical.clone())
            .filter(|t| wildcard_matches(&clean_pat, t))
            .take(cap)
            .collect()
    };

    let scanned = candidate_terms.len();
    let mut rows = Vec::with_capacity(scanned);
    let mut tot_mass = 0u64;

    for term in candidate_terms {
        let resp = engine.query_series(&SeriesQueryRequest {
            term,
            corpus,
            view: QueryView::CaseFoldedSurface,
            start_year,
            end_year,
        })?;
        tot_mass = tot_mass.saturating_add(resp.summary.total_match_count);
        rows.push(WildcardMatchRow {
            term: resp.canonical_term,
            total_match_count: resp.summary.total_match_count,
            total_volume_count: resp.summary.total_volume_count,
            mean_observed_ppm: resp.summary.mean_observed_ppm,
            peak_ppm: resp.summary.peak_ppm,
            peak_year: resp.summary.peak_year,
            observed_years: resp.summary.observed_years,
            share_of_matched_mass: 0.0,
        });
    }

    for r in &mut rows {
        r.share_of_matched_mass = if tot_mass > 0 {
            (r.total_match_count as f64) / (tot_mass as f64)
        } else {
            0.0
        };
    }
    rows.sort_by(|a, b| {
        b.total_match_count
            .cmp(&a.total_match_count)
            .then_with(|| a.term.cmp(&b.term))
    });

    Ok(WildcardQueryResult {
        pattern: clean_pat,
        corpus,
        start_year,
        end_year,
        candidates_scanned: scanned,
        total_matched_mass: tot_mass,
        matches: rows,
    })
}
