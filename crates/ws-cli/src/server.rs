use crate::commands::query_ops::parse_view;
use anyhow::Result;
use axum::{
    extract::{Query, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::Arc;
use tower_http::cors::CorsLayer;
use tower_http::services::ServeDir;
use ws_core::{
    audit_benford_first_digits, compute_dunning_g2, compute_register_richness,
    kolmogorov_smirnov_two_sample, mann_whitney_u, spearman_rank_correlation, CorpusId,
    ObservationStatus, QueryView,
};
use ws_index::{
    analyze_gap_aware_smoothing, analyze_inflection_family, analyze_persistence_survival,
    analyze_pos_distribution, classify_lexical_wave, compare_cross_corpus_series,
    double_exponential_smooth, era_lift_summary, evaluate_dsl_expression,
    moving_pearson_correlation, piecewise_bic_breakpoint, query_wildcard_pattern,
    summarize_series_by_era, BatchQueryRequest, SeriesQueryRequest, WordstrataEngine,
};
use ws_lexicon::{simplified_metaphone, soundex_code};

#[derive(Clone)]
struct AppState {
    engine: Arc<WordstrataEngine>,
    reference_dir: PathBuf,
}

#[derive(Deserialize)]
struct QueryParams {
    term: String,
    #[serde(default = "default_corpora")]
    corpora: String,
    #[serde(default = "default_view")]
    view: String,
    #[serde(default = "default_start")]
    start: i16,
    #[serde(default = "default_end")]
    end: i16,
}

fn default_corpora() -> String {
    "eng-us-2020,eng-gb-2020".to_string()
}
fn default_view() -> String {
    "case_folded".to_string()
}
fn default_start() -> i16 {
    1800
}
fn default_end() -> i16 {
    2019
}

#[derive(Deserialize)]
struct SearchParams {
    q: String,
    #[serde(default = "default_mode")]
    mode: String,
    #[serde(default = "default_limit")]
    limit: usize,
}
fn default_mode() -> String {
    "prefix".to_string()
}
fn default_limit() -> usize {
    25
}

#[derive(Deserialize)]
struct CorpusParam {
    corpus: String,
    #[serde(default = "default_zipf_limit")]
    limit: usize,
}
fn default_zipf_limit() -> usize {
    200
}

#[derive(Deserialize)]
struct VariantParam {
    term: String,
}

#[derive(Deserialize)]
struct ComposeParams {
    expr: String,
    #[serde(default = "default_compose_corpus")]
    corpus: String,
    #[serde(default = "default_start")]
    start: i16,
    #[serde(default = "default_end")]
    end: i16,
}
fn default_compose_corpus() -> String {
    "eng-gb-2020".to_string()
}

#[derive(Deserialize)]
struct WildcardParams {
    pattern: String,
    #[serde(default = "default_compose_corpus")]
    corpus: String,
    #[serde(default = "default_start")]
    start: i16,
    #[serde(default = "default_end")]
    end: i16,
    #[serde(default = "default_wildcard_limit")]
    limit: usize,
}
fn default_wildcard_limit() -> usize {
    25
}

#[derive(Deserialize)]
struct InflectionParams {
    term: String,
    #[serde(default = "default_compose_corpus")]
    corpus: String,
    #[serde(default = "default_start")]
    start: i16,
    #[serde(default = "default_end")]
    end: i16,
}

#[derive(Deserialize)]
struct EraSummaryParams {
    term: String,
    #[serde(default = "default_compose_corpus")]
    corpus: String,
    #[serde(default = "default_view")]
    view: String,
    #[serde(default = "default_start")]
    start: i16,
    #[serde(default = "default_end")]
    end: i16,
}

#[derive(Deserialize)]
struct CompareParams {
    term: String,
    #[serde(default = "default_comp_a")]
    corpus_a: String,
    #[serde(default = "default_compose_corpus")]
    corpus_b: String,
    #[serde(default = "default_start")]
    start: i16,
    #[serde(default = "default_end")]
    end: i16,
}
fn default_comp_a() -> String {
    "eng-us-2020".to_string()
}

#[derive(Deserialize)]
struct PhoneticsParams {
    term: String,
    #[serde(default = "default_wildcard_limit")]
    limit: usize,
}

#[derive(Serialize)]
struct ErrorBody {
    error: String,
}

struct ApiError(anyhow::Error);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (
            StatusCode::BAD_REQUEST,
            Json(ErrorBody {
                error: self.0.to_string(),
            }),
        )
            .into_response()
    }
}

impl<E: Into<anyhow::Error>> From<E> for ApiError {
    fn from(e: E) -> Self {
        Self(e.into())
    }
}

pub async fn serve(
    index_dir: PathBuf,
    reference_dir: PathBuf,
    web_dir: PathBuf,
    port: u16,
) -> Result<()> {
    let engine = Arc::new(WordstrataEngine::open(&index_dir, 128 * 1024 * 1024)?);
    let state = AppState {
        engine,
        reference_dir,
    };

    let api = Router::new()
        .route("/api/v1/health", get(health))
        .route("/api/v1/corpora", get(list_corpora))
        .route("/api/v1/denominators", get(get_denominators))
        .route("/api/v1/lexicon/search", get(search_lexicon))
        .route("/api/v1/lexicon/variants", get(get_variants))
        .route("/api/v1/query", get(query_series))
        .route("/api/v1/compose", get(compose_dsl))
        .route("/api/v1/batch", post(query_batch))
        .route("/api/v1/categories", get(get_categories))
        .route("/api/v1/zipf", get(get_zipf))
        .route("/api/v1/wildcard", get(get_wildcard))
        .route("/api/v1/inflections", get(get_inflections))
        .route("/api/v1/era-summary", get(get_era_summary))
        .route("/api/v1/audit", get(get_corpus_audit))
        .route("/api/v1/compare", get(get_compare))
        .route("/api/v1/phonetics", get(get_phonetics))
        .route("/api/v1/pos-drift", get(get_pos_drift))
        .route("/api/v1/lexical-wave", get(get_lexical_wave))
        .route("/api/v1/register-stats", get(get_register_stats))
        .route("/api/v1/series-analytics", get(get_series_analytics))
        .route("/api/v1/studies", get(get_studies))
        .with_state(state);

    let app = if web_dir.exists() {
        api.fallback_service(ServeDir::new(web_dir))
    } else {
        api
    }
    .layer(CorsLayer::permissive());

    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    tracing::info!(%addr, "wordstrata server listening");
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

async fn health(State(st): State<AppState>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "status": "ok",
        "lexicon_entries": st.engine.lexicon().manifest.entry_count,
        "lexicon_sha256": st.engine.lexicon().manifest.lexicon_sha256,
        "corpora_count": st.engine.corpus_metas().len(),
    }))
}

async fn list_corpora(State(st): State<AppState>) -> Json<serde_json::Value> {
    let items: Vec<serde_json::Value> = st
        .engine
        .corpus_metas()
        .into_iter()
        .map(|m| {
            serde_json::json!({
                "corpus_id": m.corpus_id,
                "persistent_version": m.persistent_version,
                "license": m.license,
                "min_year": m.min_year,
                "max_year": m.max_year,
                "ingested_orders": m.ingested_orders,
                "order_partition_complete": m.order_partition_complete,
                "total_distinct_series": m.total_distinct_series,
                "total_observations": m.total_observations,
            })
        })
        .collect();
    Json(serde_json::json!({ "corpora": items }))
}

async fn get_denominators(
    State(st): State<AppState>,
    Query(params): Query<CorpusParam>,
) -> std::result::Result<Json<serde_json::Value>, ApiError> {
    let cid = CorpusId::parse(&params.corpus)?;
    let meta = st
        .engine
        .get_corpus_meta(cid)
        .ok_or_else(|| anyhow::anyhow!("corpus not loaded: {cid}"))?;
    let rows: Vec<_> = meta.denominators.values().copied().collect();
    Ok(Json(serde_json::json!({
        "corpus": cid,
        "persistent_version": meta.persistent_version,
        "rows": rows,
    })))
}

async fn search_lexicon(
    State(st): State<AppState>,
    Query(params): Query<SearchParams>,
) -> Json<serde_json::Value> {
    let q = params.q.trim().to_lowercase();
    let limit = params.limit.min(100);
    let lex = st.engine.lexicon();
    match params.mode.as_str() {
        "fuzzy" => {
            let (cands, stats) = lex.trie.fuzzy_search(&q, 1, limit, 5000);
            let enriched: Vec<_> = cands
                .into_iter()
                .filter_map(|c| {
                    let e = lex.entries.get(c.lexeme_id.0 as usize)?;
                    Some(serde_json::json!({
                        "term": c.term,
                        "edit_distance": c.edit_distance,
                        "category": e.category,
                        "word_count": e.word_count,
                        "poses": e.wordnet_poses,
                    }))
                })
                .collect();
            Json(serde_json::json!({ "mode": "fuzzy", "results": enriched, "stats": stats }))
        }
        _ => {
            let (cands, stats) = lex.trie.prefix_search(&q, limit, 5000);
            let enriched: Vec<_> = cands
                .into_iter()
                .filter_map(|c| {
                    let e = lex.entries.get(c.lexeme_id.0 as usize)?;
                    Some(serde_json::json!({
                        "term": c.term,
                        "edit_distance": 0,
                        "category": e.category,
                        "word_count": e.word_count,
                        "poses": e.wordnet_poses,
                    }))
                })
                .collect();
            Json(serde_json::json!({ "mode": "prefix", "results": enriched, "stats": stats }))
        }
    }
}

async fn get_variants(
    State(st): State<AppState>,
    Query(params): Query<VariantParam>,
) -> Json<serde_json::Value> {
    let lex = st.engine.lexicon();
    let entry = lex.lookup_exact(&params.term);
    let pairs: Vec<_> = lex
        .variant_pairs
        .iter()
        .filter(|p| {
            p.us_form == params.term.to_lowercase() || p.gb_form == params.term.to_lowercase()
        })
        .cloned()
        .collect();
    Json(serde_json::json!({
        "query": params.term,
        "entry": entry,
        "variant_pairs": pairs,
    }))
}

async fn query_series(
    State(st): State<AppState>,
    Query(params): Query<QueryParams>,
) -> std::result::Result<Json<serde_json::Value>, ApiError> {
    let view = parse_view(&params.view)?;
    let corpora: Vec<CorpusId> = params
        .corpora
        .split(',')
        .map(|s| CorpusId::parse(s).map_err(Into::into))
        .collect::<Result<Vec<_>>>()?;
    let res = st
        .engine
        .query_multi_corpus(&params.term, &corpora, view, params.start, params.end)?;
    Ok(Json(serde_json::json!({
        "lexicon_sha256": st.engine.lexicon().manifest.lexicon_sha256,
        "data": res,
    })))
}

async fn compose_dsl(
    State(st): State<AppState>,
    Query(params): Query<ComposeParams>,
) -> std::result::Result<Json<serde_json::Value>, ApiError> {
    let cid = CorpusId::parse(&params.corpus)?;
    let res = evaluate_dsl_expression(&st.engine, &params.expr, cid, params.start, params.end)?;
    Ok(Json(serde_json::to_value(res)?))
}

async fn query_batch(
    State(st): State<AppState>,
    Json(req): Json<BatchQueryRequest>,
) -> std::result::Result<Json<serde_json::Value>, ApiError> {
    let res = st.engine.query_batch(&req)?;
    Ok(Json(serde_json::to_value(res)?))
}

async fn get_categories(
    State(st): State<AppState>,
    Query(params): Query<CorpusParam>,
) -> std::result::Result<Json<serde_json::Value>, ApiError> {
    let cid = CorpusId::parse(&params.corpus)?;
    let meta = st
        .engine
        .get_corpus_meta(cid)
        .ok_or_else(|| anyhow::anyhow!("corpus not loaded: {cid}"))?;
    Ok(Json(serde_json::json!({
        "corpus": cid,
        "category_annual_mass": meta.category_annual_mass,
    })))
}

async fn get_zipf(
    State(st): State<AppState>,
    Query(params): Query<CorpusParam>,
) -> std::result::Result<Json<serde_json::Value>, ApiError> {
    let cid = CorpusId::parse(&params.corpus)?;
    let meta = st
        .engine
        .get_corpus_meta(cid)
        .ok_or_else(|| anyhow::anyhow!("corpus not loaded: {cid}"))?;
    let limit = params.limit.min(2000);
    let rows: Vec<_> = meta.zipf_top_terms.iter().take(limit).cloned().collect();
    Ok(Json(serde_json::json!({
        "corpus": cid,
        "rows": rows,
    })))
}

async fn get_studies(State(st): State<AppState>) -> Json<serde_json::Value> {
    let candidates = [
        std::path::PathBuf::from("evidence/runs/latest/studies_summary.json"),
        std::path::PathBuf::from("evidence/studies/studies_summary.json"),
        st.reference_dir
            .parent()
            .and_then(|p| p.parent())
            .unwrap_or(&st.reference_dir)
            .join("evidence/runs/latest/studies_summary.json"),
        st.reference_dir
            .parent()
            .and_then(|p| p.parent())
            .unwrap_or(&st.reference_dir)
            .join("evidence/studies/studies_summary.json"),
    ];
    for p in &candidates {
        if let Ok(bytes) = std::fs::read(p) {
            if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&bytes) {
                return Json(val);
            }
        }
    }
    Json(serde_json::json!({ "studies": [], "note": "run `make study` to populate studies_summary.json" }))
}

async fn get_wildcard(
    State(st): State<AppState>,
    Query(params): Query<WildcardParams>,
) -> std::result::Result<Json<serde_json::Value>, ApiError> {
    let cid = CorpusId::parse(&params.corpus)?;
    let res = query_wildcard_pattern(
        &st.engine,
        &params.pattern,
        cid,
        params.start,
        params.end,
        params.limit,
    )?;
    Ok(Json(serde_json::to_value(res)?))
}

async fn get_inflections(
    State(st): State<AppState>,
    Query(params): Query<InflectionParams>,
) -> std::result::Result<Json<serde_json::Value>, ApiError> {
    let cid = CorpusId::parse(&params.corpus)?;
    let res = analyze_inflection_family(&st.engine, &params.term, cid, params.start, params.end)?;
    Ok(Json(serde_json::to_value(res)?))
}

async fn get_era_summary(
    State(st): State<AppState>,
    Query(params): Query<EraSummaryParams>,
) -> std::result::Result<Json<serde_json::Value>, ApiError> {
    let cid = CorpusId::parse(&params.corpus)?;
    let view = parse_view(&params.view)?;
    let resp = st.engine.query_series(&SeriesQueryRequest {
        term: params.term,
        corpus: cid,
        view,
        start_year: params.start,
        end_year: params.end,
    })?;
    let report = summarize_series_by_era(&resp);
    Ok(Json(serde_json::to_value(report)?))
}

async fn get_corpus_audit(
    State(st): State<AppState>,
    Query(params): Query<CorpusParam>,
) -> std::result::Result<Json<serde_json::Value>, ApiError> {
    let cid = CorpusId::parse(&params.corpus)?;
    let meta = st
        .engine
        .get_corpus_meta(cid)
        .ok_or_else(|| anyhow::anyhow!("corpus not loaded: {cid}"))?;
    let top_counts: Vec<u64> = meta
        .zipf_top_terms
        .iter()
        .map(|z| z.total_match_count)
        .collect();
    let benford = audit_benford_first_digits(&top_counts);
    Ok(Json(serde_json::json!({
        "corpus": cid,
        "distinct_series": meta.total_distinct_series,
        "observations": meta.total_observations,
        "benford_top_terms": benford,
        "denominator_years": meta.denominators.len(),
    })))
}

async fn get_compare(
    State(st): State<AppState>,
    Query(params): Query<CompareParams>,
) -> std::result::Result<Json<serde_json::Value>, ApiError> {
    let cid_a = CorpusId::parse(&params.corpus_a)?;
    let cid_b = CorpusId::parse(&params.corpus_b)?;
    let ra = st.engine.query_series(&SeriesQueryRequest {
        term: params.term.clone(),
        corpus: cid_a,
        view: QueryView::CaseFoldedSurface,
        start_year: params.start,
        end_year: params.end,
    })?;
    let rb = st.engine.query_series(&SeriesQueryRequest {
        term: params.term,
        corpus: cid_b,
        view: QueryView::CaseFoldedSurface,
        start_year: params.start,
        end_year: params.end,
    })?;
    let alignment = compare_cross_corpus_series(&ra, &rb);
    let smooth_a = analyze_gap_aware_smoothing(&ra, 4, 3.2);
    let survival_a = analyze_persistence_survival(&ra, 0.5);

    let meta_a = st.engine.get_corpus_meta(cid_a);
    let meta_b = st.engine.get_corpus_meta(cid_b);
    let dunning_g2 = match (meta_a, meta_b) {
        (Some(ma), Some(mb)) => {
            let da: u64 = ma
                .denominators
                .iter()
                .filter(|(&y, _)| y >= params.start && y <= params.end)
                .map(|(_, d)| d.match_count)
                .sum();
            let db: u64 = mb
                .denominators
                .iter()
                .filter(|(&y, _)| y >= params.start && y <= params.end)
                .map(|(_, d)| d.match_count)
                .sum();
            let ca: u64 = ra
                .series
                .iter()
                .filter_map(|r| match r.status {
                    ObservationStatus::Observed { match_count, .. } => Some(match_count),
                    _ => None,
                })
                .sum();
            let cb: u64 = rb
                .series
                .iter()
                .filter_map(|r| match r.status {
                    ObservationStatus::Observed { match_count, .. } => Some(match_count),
                    _ => None,
                })
                .sum();
            compute_dunning_g2(cid_a, ca, da, cid_b, cb, db)
        }
        _ => None,
    };

    Ok(Json(serde_json::json!({
        "alignment": alignment,
        "dunning_g2": dunning_g2,
        "smoothing_a": smooth_a,
        "survival_a_longest_spell": survival_a.longest_active_spell_years,
    })))
}

async fn get_phonetics(
    State(st): State<AppState>,
    Query(params): Query<PhoneticsParams>,
) -> Json<serde_json::Value> {
    let sdx = soundex_code(&params.term);
    let mph = simplified_metaphone(&params.term);
    let cap = params.limit.clamp(1, 50);
    let mut hits = Vec::new();
    for e in &st.engine.lexicon().entries {
        if e.canonical.contains(' ') {
            continue;
        }
        let mc = simplified_metaphone(&e.canonical);
        let sc = soundex_code(&e.canonical);
        if mc == mph || sc == sdx {
            hits.push(serde_json::json!({
                "term": e.canonical,
                "category": e.category,
                "soundex": sc,
                "metaphone": mc,
                "exact_metaphone": mc == mph,
            }));
            if hits.len() >= cap {
                break;
            }
        }
    }
    Json(serde_json::json!({
        "query": params.term,
        "soundex": sdx,
        "metaphone": mph,
        "matches": hits,
    }))
}

#[derive(Deserialize)]
struct SeriesAnalyticsParams {
    term: String,
    #[serde(default = "default_compose_corpus")]
    corpus_a: String,
    #[serde(default = "default_analytics_b")]
    corpus_b: String,
    #[serde(default = "default_start")]
    start: i16,
    #[serde(default = "default_end")]
    end: i16,
}
fn default_analytics_b() -> String {
    "eng-us-2020".to_string()
}

async fn get_series_analytics(
    State(st): State<AppState>,
    Query(params): Query<SeriesAnalyticsParams>,
) -> std::result::Result<Json<serde_json::Value>, ApiError> {
    let cid_a = CorpusId::parse(&params.corpus_a)?;
    let cid_b = CorpusId::parse(&params.corpus_b)?;
    let ra = st.engine.query_series(&SeriesQueryRequest {
        term: params.term.clone(),
        corpus: cid_a,
        view: QueryView::CaseFoldedSurface,
        start_year: params.start,
        end_year: params.end,
    })?;
    let rb = st.engine.query_series(&SeriesQueryRequest {
        term: params.term.clone(),
        corpus: cid_b,
        view: QueryView::CaseFoldedSurface,
        start_year: params.start,
        end_year: params.end,
    })?;
    let extract = |res: &ws_index::SeriesQueryResponse| -> Vec<f64> {
        res.series
            .iter()
            .filter_map(|r| match r.status {
                ObservationStatus::Observed { ppm, .. } => Some(ppm),
                ObservationStatus::MeasurableZero { .. } => Some(0.0),
                _ => None,
            })
            .collect()
    };
    let va = extract(&ra);
    let vb = extract(&rb);
    let holt = double_exponential_smooth(&ra.series, 0.35, 0.15, 5);
    let bic = piecewise_bic_breakpoint(&ra.series, 5);
    let mid = params.start + (params.end - params.start) / 2;
    let lift = era_lift_summary(&ra.series, params.start, mid);
    let rolling = moving_pearson_correlation(&ra.series, &rb.series, 10);
    let mw = mann_whitney_u(&va, &vb);
    let ks = kolmogorov_smirnov_two_sample(&va, &vb);
    let n_common = va.len().min(vb.len());
    let spearman = if n_common >= 3 {
        spearman_rank_correlation(&va[..n_common], &vb[..n_common])
    } else {
        None
    };

    Ok(Json(serde_json::json!({
        "term": params.term,
        "corpus_a": params.corpus_a,
        "corpus_b": params.corpus_b,
        "holt": holt,
        "bic_breakpoint": bic,
        "era_lift": lift,
        "rolling_corr": rolling,
        "mann_whitney": mw,
        "kolmogorov_smirnov": ks,
        "spearman": spearman,
    })))
}

#[derive(Deserialize)]
struct PosDriftParams {
    term: String,
    #[serde(default = "default_compose_corpus")]
    corpus: String,
    #[serde(default = "default_start")]
    start: i16,
    #[serde(default = "default_end")]
    end: i16,
}

async fn get_pos_drift(
    State(st): State<AppState>,
    Query(params): Query<PosDriftParams>,
) -> std::result::Result<Json<serde_json::Value>, ApiError> {
    let cid = CorpusId::parse(&params.corpus)?;
    let report = analyze_pos_distribution(&st.engine, &params.term, cid, params.start, params.end)?;
    Ok(Json(serde_json::to_value(report)?))
}

async fn get_lexical_wave(
    State(st): State<AppState>,
    Query(params): Query<PosDriftParams>,
) -> std::result::Result<Json<serde_json::Value>, ApiError> {
    let cid = CorpusId::parse(&params.corpus)?;
    let resp = st.engine.query_series(&SeriesQueryRequest {
        term: params.term.clone(),
        corpus: cid,
        view: QueryView::CaseFoldedSurface,
        start_year: params.start,
        end_year: params.end,
    })?;
    let wave = classify_lexical_wave(&resp);
    Ok(Json(serde_json::to_value(wave)?))
}

async fn get_register_stats(
    State(st): State<AppState>,
    Query(params): Query<CorpusParam>,
) -> std::result::Result<Json<serde_json::Value>, ApiError> {
    let cid = CorpusId::parse(&params.corpus)?;
    let meta = st
        .engine
        .get_corpus_meta(cid)
        .ok_or_else(|| anyhow::anyhow!("corpus not loaded: {cid}"))?;
    let mut counts = std::collections::BTreeMap::new();
    for entry in meta.zipf_top_terms.iter().take(params.limit.clamp(10, 500)) {
        counts.insert(entry.canonical.clone(), entry.total_match_count);
    }
    let profile = compute_register_richness(&counts);
    Ok(Json(serde_json::json!({
        "corpus": cid.as_str(),
        "head_terms_sampled": counts.len(),
        "richness": profile,
    })))
}
