use crate::engine::{SeriesQueryRequest, SeriesQueryResponse, WordstrataEngine};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use ws_core::{
    parse_dsl_expr, view_for_dsl_term, BinaryOp, CorpusId, DslExpr, ObservationStatus, Result,
    UnavailabilityReason,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CompositeCellStatus {
    Value { value: f64 },
    Censored { note: String },
    Unavailable { reason: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompositeYearPoint {
    pub year: i16,
    pub status: CompositeCellStatus,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DslEvalResult {
    pub expression: String,
    pub normalized_ast: String,
    pub default_corpus: CorpusId,
    pub start_year: i16,
    pub end_year: i16,
    pub observed_years: usize,
    pub censored_years: usize,
    pub unavailable_years: usize,
    pub series: Vec<CompositeYearPoint>,
}

/// Evaluates an Ngram composition expression (`(color + colour)`, `(applesauce / (apple sauce + applesauce))`,
/// etc.) across `[start_year, end_year]` while strictly propagating censoring and unavailability
/// without zero-filling or double-counting POS tags.
pub fn evaluate_dsl_expression(
    engine: &WordstrataEngine,
    expr_str: &str,
    default_corpus: CorpusId,
    start_year: i16,
    end_year: i16,
) -> Result<DslEvalResult> {
    let ast = parse_dsl_expr(expr_str)?;
    ast.validate_semantics(default_corpus)?;

    let mut leaf_specs = Vec::new();
    ast.collect_terms(&mut leaf_specs);

    let mut fetched: BTreeMap<String, SeriesQueryResponse> = BTreeMap::new();
    for spec in leaf_specs {
        let corpus = spec.corpus_override.unwrap_or(default_corpus);
        let view = view_for_dsl_term(&spec);
        let key = format!("{}|{}|{}", spec.surface, corpus.as_str(), view);
        if !fetched.contains_key(&key) {
            let resp = engine.query_series(&SeriesQueryRequest {
                term: spec.surface.clone(),
                corpus,
                view,
                start_year,
                end_year,
            })?;
            fetched.insert(key, resp);
        }
    }

    let mut series = Vec::with_capacity((end_year - start_year + 1).max(0) as usize);
    let mut observed_years = 0usize;
    let mut censored_years = 0usize;
    let mut unavailable_years = 0usize;

    for (idx, year) in (start_year..=end_year).enumerate() {
        let status = eval_node_at_year(&ast, default_corpus, idx, &fetched);
        match &status {
            CompositeCellStatus::Value { .. } => observed_years += 1,
            CompositeCellStatus::Censored { .. } => censored_years += 1,
            CompositeCellStatus::Unavailable { .. } => unavailable_years += 1,
        }
        series.push(CompositeYearPoint { year, status });
    }

    Ok(DslEvalResult {
        expression: expr_str.to_string(),
        normalized_ast: ast.to_string(),
        default_corpus,
        start_year,
        end_year,
        observed_years,
        censored_years,
        unavailable_years,
        series,
    })
}

fn eval_node_at_year(
    node: &DslExpr,
    default_corpus: CorpusId,
    year_idx: usize,
    fetched: &BTreeMap<String, SeriesQueryResponse>,
) -> CompositeCellStatus {
    match node {
        DslExpr::Scalar(v) => CompositeCellStatus::Value { value: *v },
        DslExpr::Term(spec) => {
            let corpus = spec.corpus_override.unwrap_or(default_corpus);
            let view = view_for_dsl_term(spec);
            let key = format!("{}|{}|{}", spec.surface, corpus.as_str(), view);
            let Some(resp) = fetched.get(&key) else {
                return CompositeCellStatus::Unavailable {
                    reason: "missing_leaf_response".to_string(),
                };
            };
            let Some(obs) = resp.series.get(year_idx) else {
                return CompositeCellStatus::Unavailable {
                    reason: format!("{:?}", UnavailabilityReason::YearOutsideCorpusSpan),
                };
            };
            match &obs.status {
                ObservationStatus::Observed { ppm, .. } => CompositeCellStatus::Value { value: *ppm },
                ObservationStatus::MeasurableZero { .. } => CompositeCellStatus::Value { value: 0.0 },
                ObservationStatus::CensoredBelowThreshold {
                    upper_bound_corpus_total,
                    ..
                } => CompositeCellStatus::Censored {
                    note: format!("<= {upper_bound_corpus_total} corpus total"),
                },
                ObservationStatus::Unavailable { reason } => CompositeCellStatus::Unavailable {
                    reason: format!("{reason:?}"),
                },
            }
        }
        DslExpr::Binary { op, left, right } => {
            let lv = eval_node_at_year(left, default_corpus, year_idx, fetched);
            let rv = eval_node_at_year(right, default_corpus, year_idx, fetched);
            match (lv, rv) {
                (CompositeCellStatus::Value { value: a }, CompositeCellStatus::Value { value: b }) => {
                    match op {
                        BinaryOp::Add => CompositeCellStatus::Value { value: a + b },
                        BinaryOp::Sub => CompositeCellStatus::Value { value: a - b },
                        BinaryOp::Mul => CompositeCellStatus::Value { value: a * b },
                        BinaryOp::Div => {
                            if b.abs() <= 1e-18 {
                                CompositeCellStatus::Unavailable {
                                    reason: "division_by_zero_denominator".to_string(),
                                }
                            } else {
                                CompositeCellStatus::Value { value: a / b }
                            }
                        }
                    }
                }
                (CompositeCellStatus::Unavailable { reason }, _)
                | (_, CompositeCellStatus::Unavailable { reason }) => {
                    CompositeCellStatus::Unavailable { reason }
                }
                (CompositeCellStatus::Censored { note }, _)
                | (_, CompositeCellStatus::Censored { note }) => {
                    CompositeCellStatus::Censored { note }
                }
            }
        }
    }
}
