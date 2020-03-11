//! CLI subcommands for cross-corpus statistical comparison, phonetic search, and stylometry.

use anyhow::{anyhow, Result};
use std::path::Path;
use ws_core::{
    compute_dunning_g2, match_events_near_year, resolve_irregular_or_classical_lemma, CorpusId,
    ObservationStatus, QueryView,
};
use ws_index::{
    analyze_gap_aware_smoothing, analyze_persistence_survival, compare_cross_corpus_series,
    format_era_latex_table, format_provenance_json_ld, SeriesQueryRequest, WordstrataEngine,
};
use ws_ingest::profile_jsonl_stylometry_by_decade;
use ws_lexicon::{draw_stratified_lexicon_sample, simplified_metaphone, soundex_code};

pub fn run_compare_corpora(
    index_dir: &Path,
    term: &str,
    corpus_a_str: &str,
    corpus_b_str: &str,
    start_year: i16,
    end_year: i16,
) -> Result<()> {
    let engine = WordstrataEngine::open(index_dir, 32 * 1024 * 1024)?;
    let cid_a = CorpusId::parse(corpus_a_str)?;
    let cid_b = CorpusId::parse(corpus_b_str)?;

    let res_a = engine.query_series(&SeriesQueryRequest {
        term: term.to_string(),
        corpus: cid_a,
        view: QueryView::CaseFoldedSurface,
        start_year,
        end_year,
    })?;
    let res_b = engine.query_series(&SeriesQueryRequest {
        term: term.to_string(),
        corpus: cid_b,
        view: QueryView::CaseFoldedSurface,
        start_year,
        end_year,
    })?;

    let alignment = compare_cross_corpus_series(&res_a, &res_b);
    let smooth_a = analyze_gap_aware_smoothing(&res_a, 4, 3.2);
    let surv_a = analyze_persistence_survival(&res_a, 0.5);

    let meta_a = engine
        .get_corpus_meta(cid_a)
        .ok_or_else(|| anyhow!("corpus not loaded: {cid_a}"))?;
    let meta_b = engine
        .get_corpus_meta(cid_b)
        .ok_or_else(|| anyhow!("corpus not loaded: {cid_b}"))?;

    let denom_a: u64 = meta_a
        .denominators
        .iter()
        .filter(|(&y, _)| y >= start_year && y <= end_year)
        .map(|(_, d)| d.match_count)
        .sum();
    let denom_b: u64 = meta_b
        .denominators
        .iter()
        .filter(|(&y, _)| y >= start_year && y <= end_year)
        .map(|(_, d)| d.match_count)
        .sum();

    let count_a: u64 = res_a
        .series
        .iter()
        .filter_map(|r| match r.status {
            ObservationStatus::Observed { match_count, .. } => Some(match_count),
            _ => None,
        })
        .sum();
    let count_b: u64 = res_b
        .series
        .iter()
        .filter_map(|r| match r.status {
            ObservationStatus::Observed { match_count, .. } => Some(match_count),
            _ => None,
        })
        .sum();

    let g2 = compute_dunning_g2(cid_a, count_a, denom_a, cid_b, count_b, denom_b);
    let nearby_events = res_a
        .summary
        .peak_year
        .map(|py| match_events_near_year(py, 5))
        .unwrap_or_default();

    let report = serde_json::json!({
        "term": term,
        "alignment": alignment,
        "dunning_g2": g2,
        "theil_sen_a_ppm_per_decade": smooth_a.theil_sen_ppm_per_decade,
        "outlier_years_a": smooth_a.outlier_years,
        "survival_a_longest_spell": surv_a.longest_active_spell_years,
        "peak_nearby_print_events": nearby_events,
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

pub fn run_phonetics_probe(index_dir: &Path, term: &str, limit: usize) -> Result<()> {
    let engine = WordstrataEngine::open(index_dir, 8 * 1024 * 1024)?;
    let target_sdx = soundex_code(term);
    let target_mph = simplified_metaphone(term);

    let mut matches = Vec::new();
    for entry in &engine.lexicon().entries {
        if entry.canonical.contains(' ') {
            continue;
        }
        let m_code = simplified_metaphone(&entry.canonical);
        let s_code = soundex_code(&entry.canonical);
        if m_code == target_mph || s_code == target_sdx {
            matches.push(serde_json::json!({
                "term": entry.canonical,
                "category": entry.category,
                "soundex": s_code,
                "metaphone": m_code,
                "exact_metaphone": m_code == target_mph,
            }));
            if matches.len() >= limit {
                break;
            }
        }
    }

    let irr = resolve_irregular_or_classical_lemma(term);
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "query": term,
            "soundex": target_sdx,
            "metaphone": target_mph,
            "irregular_lemma": irr,
            "neighbors": matches,
        }))?
    );
    Ok(())
}

pub fn run_stylometry_profile(jsonl_path: &Path) -> Result<()> {
    let stats = profile_jsonl_stylometry_by_decade(jsonl_path)?;
    println!("{}", serde_json::to_string_pretty(&stats)?);
    Ok(())
}

pub fn run_export_latex(
    index_dir: &Path,
    term: &str,
    corpus: &str,
    start_year: i16,
    end_year: i16,
    json_ld: bool,
) -> Result<()> {
    let engine = WordstrataEngine::open(index_dir, 32 * 1024 * 1024)?;
    let cid = CorpusId::parse(corpus)?;
    let resp = engine.query_series(&SeriesQueryRequest {
        term: term.to_string(),
        corpus: cid,
        view: QueryView::CaseFoldedSurface,
        start_year,
        end_year,
    })?;
    let sha = &engine.lexicon().manifest.lexicon_sha256;
    if json_ld {
        println!("{}", serde_json::to_string_pretty(&format_provenance_json_ld(&resp, sha))?);
    } else {
        println!("{}", format_era_latex_table(&resp, sha));
    }
    Ok(())
}

pub fn run_stratified_sample(index_dir: &Path, per_stratum: usize, seed: u64) -> Result<()> {
    let engine = WordstrataEngine::open(index_dir, 8 * 1024 * 1024)?;
    let sample = draw_stratified_lexicon_sample(engine.lexicon(), per_stratum, seed);
    println!("{}", serde_json::to_string_pretty(&sample)?);
    Ok(())
}
