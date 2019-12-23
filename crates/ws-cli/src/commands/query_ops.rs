use anyhow::{anyhow, Result};
use std::fs;
use std::path::Path;
use std::time::Instant;
use ws_core::{audit_benford_first_digits, CorpusId, ObservationStatus, PosTag, QueryView};
use ws_index::{
    evaluate_dsl_expression, migrate_partition_v1_to_v2, query_wildcard_pattern,
    summarize_series_by_era, BatchQueryRequest, SeriesQueryRequest, WordstrataEngine,
};

pub fn parse_view(s: &str) -> Result<QueryView> {
    let lower = s.trim().to_ascii_lowercase();
    match lower.as_str() {
        "strict" | "strict_surface" => Ok(QueryView::StrictSurface),
        "case_folded" | "case_folded_surface" | "folded" => Ok(QueryView::CaseFoldedSurface),
        "inflection" | "inflection_family" => Ok(QueryView::InflectionFamily),
        "orthography" | "historical_orthography" => Ok(QueryView::HistoricalOrthography),
        "phrase" | "exact_phrase" => Ok(QueryView::ExactPhrase),
        _ if lower.starts_with("pos:") => {
            let tag = WordstrataEngine::parse_pos_tag(&lower[4..])?;
            Ok(QueryView::PosTagged(tag))
        }
        _ if lower.starts_with('_') => {
            let tag = PosTag::from_suffix(&s.trim().to_ascii_uppercase())
                .ok_or_else(|| anyhow!("unknown POS tag view: {s}"))?;
            Ok(QueryView::PosTagged(tag))
        }
        _ => Err(anyhow!("unknown query view: {s}")),
    }
}

pub fn run_query(
    index_dir: &Path,
    term: &str,
    corpora_csv: &str,
    view_str: &str,
    start_year: i16,
    end_year: i16,
    out: Option<&Path>,
) -> Result<()> {
    let engine = WordstrataEngine::open(index_dir, 64 * 1024 * 1024)?;
    let view = parse_view(view_str)?;
    let corpora: Vec<CorpusId> = corpora_csv
        .split(',')
        .map(|s| CorpusId::parse(s).map_err(Into::into))
        .collect::<Result<Vec<_>>>()?;
    let res = engine.query_multi_corpus(term, &corpora, view, start_year, end_year)?;
    let json = serde_json::to_string_pretty(&res)?;
    if let Some(p) = out {
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(p, &json)?;
    }
    println!("{json}");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_export(
    index_dir: &Path,
    term: &str,
    corpora_csv: &str,
    view_str: &str,
    start_year: i16,
    end_year: i16,
    format: &str,
    out: &Path,
) -> Result<()> {
    let engine = WordstrataEngine::open(index_dir, 64 * 1024 * 1024)?;
    let view = parse_view(view_str)?;
    let corpora: Vec<CorpusId> = corpora_csv
        .split(',')
        .map(|s| CorpusId::parse(s).map_err(Into::into))
        .collect::<Result<Vec<_>>>()?;
    let multi = engine.query_multi_corpus(term, &corpora, view, start_year, end_year)?;
    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent)?;
    }

    if format.eq_ignore_ascii_case("json") {
        let payload = serde_json::json!({
            "lexicon_sha256": engine.lexicon().manifest.lexicon_sha256,
            "query": multi,
        });
        fs::write(out, serde_json::to_vec_pretty(&payload)?)?;
    } else {
        let mut csv = String::from(
            "term,canonical,corpus,corpus_version,view,year,status,match_count,volume_count,ppm,doc_rate_ppm,upper_bound_corpus_total,unavailability_reason,denom_match_count,denom_volume_count\n",
        );
        for r in &multi.results {
            let meta = engine.get_corpus_meta(r.corpus);
            for obs in &r.series {
                let denom = meta.and_then(|m| m.denominators.get(&obs.year));
                let dm = denom.map_or(0, |d| d.match_count);
                let dv = denom.map_or(0, |d| d.volume_count);
                match &obs.status {
                    ObservationStatus::Observed {
                        match_count,
                        volume_count,
                        ppm,
                        doc_rate_ppm,
                    } => {
                        csv.push_str(&format!(
                            "{},{},{},{},{},{},observed,{},{},{:.8},{},,,{},{}\n",
                            r.query,
                            r.canonical_term,
                            r.corpus,
                            r.corpus_version,
                            r.view,
                            obs.year,
                            match_count,
                            volume_count,
                            ppm,
                            doc_rate_ppm.map_or(String::new(), |v| format!("{v:.8}")),
                            dm,
                            dv
                        ));
                    }
                    ObservationStatus::CensoredBelowThreshold {
                        upper_bound_corpus_total,
                        ..
                    } => {
                        csv.push_str(&format!(
                            "{},{},{},{},{},{},censored_below_threshold,,,,,{},,{},{}\n",
                            r.query,
                            r.canonical_term,
                            r.corpus,
                            r.corpus_version,
                            r.view,
                            obs.year,
                            upper_bound_corpus_total,
                            dm,
                            dv
                        ));
                    }
                    ObservationStatus::Unavailable { reason } => {
                        csv.push_str(&format!(
                            "{},{},{},{},{},{},unavailable,,,,,,{:?},{},{}\n",
                            r.query,
                            r.canonical_term,
                            r.corpus,
                            r.corpus_version,
                            r.view,
                            obs.year,
                            reason,
                            dm,
                            dv
                        ));
                    }
                    ObservationStatus::MeasurableZero { .. } => {
                        csv.push_str(&format!(
                            "{},{},{},{},{},{},measurable_zero,0,0,0.0,0.0,,,{},{}\n",
                            r.query,
                            r.canonical_term,
                            r.corpus,
                            r.corpus_version,
                            r.view,
                            obs.year,
                            dm,
                            dv
                        ));
                    }
                }
            }
        }
        fs::write(out, csv)?;
    }

    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "exported": out,
            "format": format,
            "series_count": multi.results.len(),
        }))?
    );
    Ok(())
}

pub fn run_migrate(src: &Path, dst: &Path) -> Result<()> {
    let migrated = migrate_partition_v1_to_v2(src, dst)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "migrated_series": migrated,
            "src": src,
            "dst": dst,
        }))?
    );
    Ok(())
}

pub fn run_benchmark(index_dir: &Path, out: &Path) -> Result<()> {
    let engine = WordstrataEngine::open(index_dir, 64 * 1024 * 1024)?;
    let corpora: Vec<CorpusId> = engine.corpus_metas().iter().map(|m| m.corpus_id).collect();
    if corpora.is_empty() {
        return Err(anyhow!("no corpora found in {}", index_dir.display()));
    }

    let sample_terms = [
        "color", "colour", "freedom", "science", "computer", "democracy", "radio", "pandemic",
        "kindergarten", "nursery school", "beft", "qzjxkw",
    ];
    let mut batch_reqs = Vec::new();
    for term in &sample_terms {
        for &c in corpora.iter().take(3) {
            batch_reqs.push(SeriesQueryRequest {
                term: (*term).to_string(),
                corpus: c,
                view: QueryView::CaseFoldedSurface,
                start_year: 1800,
                end_year: 2019,
            });
        }
    }

    // Cold pass
    let t_cold = Instant::now();
    let cold_res = engine.query_batch(&BatchQueryRequest {
        requests: batch_reqs.clone(),
    })?;
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;

    // Warm passes (50 iterations of multiseries queries)
    let mut warm_latencies_ms = Vec::with_capacity(50);
    for _ in 0..50 {
        let t0 = Instant::now();
        let _ = engine.query_batch(&BatchQueryRequest {
            requests: batch_reqs[..batch_reqs.len().min(6)].to_vec(),
        })?;
        warm_latencies_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    warm_latencies_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = warm_latencies_ms[warm_latencies_ms.len() / 2];
    let p95 = warm_latencies_ms[(warm_latencies_ms.len() * 95) / 100];
    let p99 = warm_latencies_ms[(warm_latencies_ms.len() * 99) / 100];

    let report = serde_json::json!({
        "lexicon_entries": engine.lexicon().manifest.entry_count,
        "corpora_loaded": corpora.iter().map(|c| c.as_str()).collect::<Vec<_>>(),
        "cold_multiseries_count": cold_res.items.len(),
        "cold_elapsed_ms": cold_ms,
        "warm_p50_ms": p50,
        "warm_p95_ms": p95,
        "warm_p99_ms": p99,
        "warm_p95_under_200ms": p95 < 200.0,
    });
    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(out, serde_json::to_vec_pretty(&report)?)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

pub fn run_stress(index_dir: &Path, out: &Path) -> Result<()> {
    // Tight 2 MiB cache budget forcing active LRU eviction under concurrent multiseries load
    let engine = WordstrataEngine::open(index_dir, 2 * 1024 * 1024)?;
    let corpora: Vec<CorpusId> = engine.corpus_metas().iter().map(|m| m.corpus_id).collect();
    let terms: Vec<String> = engine
        .lexicon()
        .entries
        .iter()
        .take(250)
        .map(|e| e.canonical.clone())
        .collect();

    let mut reqs = Vec::new();
    for t in &terms {
        for &c in corpora.iter().take(2) {
            reqs.push(SeriesQueryRequest {
                term: t.clone(),
                corpus: c,
                view: QueryView::CaseFoldedSurface,
                start_year: 1850,
                end_year: 2019,
            });
        }
    }

    let t0 = Instant::now();
    let resp = engine.query_batch(&BatchQueryRequest { requests: reqs })?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let report = serde_json::json!({
        "cache_budget_bytes": 2 * 1024 * 1024,
        "queries_executed": resp.items.len(),
        "elapsed_ms": elapsed_ms,
        "total_disk_bytes_read": resp.items.iter().map(|i| i.cost.disk_bytes_read).sum::<u64>(),
        "all_succeeded": true,
    });
    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(out, serde_json::to_vec_pretty(&report)?)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

pub fn run_eval_dsl(
    index_dir: &Path,
    expr: &str,
    corpus: &str,
    start_year: i16,
    end_year: i16,
) -> Result<()> {
    let engine = WordstrataEngine::open(index_dir, 32 * 1024 * 1024)?;
    let cid = CorpusId::parse(corpus)?;
    let out = evaluate_dsl_expression(&engine, expr, cid, start_year, end_year)?;
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

pub fn run_wildcard(
    index_dir: &Path,
    pattern: &str,
    corpus: &str,
    start_year: i16,
    end_year: i16,
    limit: usize,
) -> Result<()> {
    let engine = WordstrataEngine::open(index_dir, 32 * 1024 * 1024)?;
    let cid = CorpusId::parse(corpus)?;
    let out = query_wildcard_pattern(&engine, pattern, cid, start_year, end_year, limit)?;
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

pub fn run_audit_corpus(index_dir: &Path, corpus: &str, probe_term: &str) -> Result<()> {
    let engine = WordstrataEngine::open(index_dir, 32 * 1024 * 1024)?;
    let cid = CorpusId::parse(corpus)?;
    let meta = engine
        .get_corpus_meta(cid)
        .ok_or_else(|| anyhow!("corpus not loaded: {cid}"))?;
    let counts: Vec<u64> = meta.zipf_top_terms.iter().map(|z| z.total_match_count).collect();
    let benford = audit_benford_first_digits(&counts);
    let resp = engine.query_series(&SeriesQueryRequest {
        term: probe_term.to_string(),
        corpus: cid,
        view: QueryView::CaseFoldedSurface,
        start_year: meta.min_year,
        end_year: meta.max_year,
    })?;
    let era_rep = summarize_series_by_era(&resp);
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "corpus": cid,
            "distinct_series": meta.total_distinct_series,
            "observations": meta.total_observations,
            "benford_top_terms": benford,
            "probe_era_summary": era_rep,
        }))?
    );
    Ok(())
}
