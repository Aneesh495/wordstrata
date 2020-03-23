//! CLI handlers for native cohort hypothesis testing, index shard verification, and batch export.

use crate::commands::query_ops::parse_view;
use anyhow::{anyhow, Result};
use std::path::Path;
use ws_core::{
    kolmogorov_smirnov_two_sample, kruskal_wallis_h, mann_whitney_u, spearman_rank_correlation,
    CorpusId, ObservationStatus,
};
use ws_index::{
    double_exponential_smooth, era_lift_summary, moving_pearson_correlation,
    piecewise_bic_breakpoint, stream_batch_export, verify_all_corpus_partitions, BatchExportFormat,
    SeriesQueryRequest, WordstrataEngine,
};

fn observed_ppm_vec(series: &[ws_core::AnnualObservation]) -> Vec<f64> {
    series
        .iter()
        .filter_map(|r| match r.status {
            ObservationStatus::Observed { ppm, .. } => Some(ppm),
            ObservationStatus::MeasurableZero { .. } => Some(0.0),
            _ => None,
        })
        .collect()
}

pub fn run_cohort_stats(
    index_dir: &Path,
    terms_csv: &str,
    corpus_a_str: &str,
    corpus_b_str: &str,
    start_year: i16,
    end_year: i16,
) -> Result<()> {
    let engine = WordstrataEngine::open(index_dir, 32 * 1024 * 1024)?;
    let cid_a = CorpusId::parse(corpus_a_str)?;
    let cid_b = CorpusId::parse(corpus_b_str)?;
    let view = parse_view("case_folded")?;
    let mut reports = Vec::new();

    for raw in terms_csv.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let ra = engine.query_series(&SeriesQueryRequest {
            term: raw.to_string(),
            corpus: cid_a,
            view,
            start_year,
            end_year,
        })?;
        let rb = engine.query_series(&SeriesQueryRequest {
            term: raw.to_string(),
            corpus: cid_b,
            view,
            start_year,
            end_year,
        })?;
        let va = observed_ppm_vec(&ra.series);
        let vb = observed_ppm_vec(&rb.series);
        let mw = mann_whitney_u(&va, &vb);
        let ks = kolmogorov_smirnov_two_sample(&va, &vb);
        let bic_a = piecewise_bic_breakpoint(&ra.series, 5);
        let mid_year = start_year + (end_year - start_year) / 2;
        let lift_a = era_lift_summary(&ra.series, start_year, mid_year);
        let holt_a = double_exponential_smooth(&ra.series, 0.35, 0.15, 3);
        let rolling = moving_pearson_correlation(&ra.series, &rb.series, 10);
        let sp = if va.len() >= 3 && vb.len() >= 3 {
            let n = va.len().min(vb.len());
            spearman_rank_correlation(&va[..n], &vb[..n])
        } else {
            None
        };
        let kw = if !va.is_empty() && !vb.is_empty() {
            kruskal_wallis_h(&[&va, &vb])
        } else {
            None
        };
        reports.push(serde_json::json!({
            "term": raw,
            "corpus_a": cid_a.as_str(),
            "corpus_b": cid_b.as_str(),
            "mann_whitney": mw,
            "kolmogorov_smirnov": ks,
            "kruskal_wallis": kw,
            "spearman_aligned_prefix": sp,
            "piecewise_bic_a": bic_a,
            "era_lift_a": lift_a,
            "holt_rmse_a": holt_a.rmse,
            "rolling_corr_windows": rolling.len(),
        }));
    }

    println!("{}", serde_json::to_string_pretty(&reports)?);
    Ok(())
}

pub fn run_verify_index(index_dir: &Path, out: Option<&Path>) -> Result<()> {
    let summary = verify_all_corpus_partitions(index_dir)?;
    let encoded = serde_json::to_string_pretty(&summary)?;
    if let Some(p) = out {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(p, &encoded)?;
    }
    println!("{encoded}");
    if !summary.all_clean {
        return Err(anyhow!("index verification detected structural issues"));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_batch_export(
    index_dir: &Path,
    terms_csv: &str,
    corpora_csv: &str,
    view_str: &str,
    start_year: i16,
    end_year: i16,
    format_str: &str,
    out_path: &Path,
) -> Result<()> {
    let engine = WordstrataEngine::open(index_dir, 32 * 1024 * 1024)?;
    let view = parse_view(view_str)?;
    let terms: Vec<String> = terms_csv
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let mut corpora = Vec::new();
    for raw in corpora_csv.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        corpora.push(CorpusId::parse(raw)?);
    }
    let fmt = match format_str.to_ascii_lowercase().as_str() {
        "csv" => BatchExportFormat::Csv,
        "tsv" => BatchExportFormat::Tsv,
        "jsonl" => BatchExportFormat::Jsonl,
        other => return Err(anyhow!("unsupported batch export format: {other}")),
    };
    let manifest = stream_batch_export(
        &engine, &terms, &corpora, view, start_year, end_year, fmt, out_path,
    )?;
    println!("{}", serde_json::to_string_pretty(&manifest)?);
    Ok(())
}
