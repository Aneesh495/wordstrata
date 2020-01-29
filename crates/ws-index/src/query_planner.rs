//! Partition-affinity batch query optimizer and execution plan telemetry.

use crate::codec::SERIES_PARTITION_COUNT;
use crate::engine::{BatchQueryRequest, SeriesQueryRequest, SeriesQueryResponse, WordstrataEngine};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::Instant;
use ws_core::{normalize_ngram, CorpusId, Result};

/// Scheduled partition-ordered query plan eliminating duplicate `(term, corpus, view, span)` work.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryExecutionPlan {
    pub original_request_count: usize,
    pub deduplicated_count: usize,
    pub distinct_partitions_touched: usize,
    pub ordered_indices: Vec<usize>,
    pub dedup_mapping: Vec<usize>,
}

/// Complete planned batch output preserving caller index order plus scheduling savings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlannedBatchResult {
    pub plan: QueryExecutionPlan,
    pub responses: Vec<SeriesQueryResponse>,
    pub wall_elapsed_micros: u64,
}

#[derive(Hash, PartialEq, Eq, PartialOrd, Ord, Clone)]
struct DedupKey {
    corpus: CorpusId,
    canonical: String,
    view_debug: String,
    start_year: i16,
    end_year: i16,
}

/// Inspects a batch of requests, merges duplicates, and orders unique partition scans by
/// `(corpus, partition_id)` so sequential OS page-cache hits maximize throughput.
pub fn build_query_execution_plan(
    engine: &WordstrataEngine,
    requests: &[SeriesQueryRequest],
) -> QueryExecutionPlan {
    let mut unique_reqs: Vec<usize> = Vec::new();
    let mut key_to_unique_idx: BTreeMap<DedupKey, usize> = BTreeMap::new();
    let mut dedup_mapping = Vec::with_capacity(requests.len());

    for (orig_idx, req) in requests.iter().enumerate() {
        let norm = normalize_ngram(&req.term);
        let k = DedupKey {
            corpus: req.corpus,
            canonical: norm.canonical_folded,
            view_debug: format!("{:?}", req.view),
            start_year: req.start_year,
            end_year: req.end_year,
        };
        if let Some(&u_idx) = key_to_unique_idx.get(&k) {
            dedup_mapping.push(u_idx);
        } else {
            let u_idx = unique_reqs.len();
            key_to_unique_idx.insert(k, u_idx);
            unique_reqs.push(orig_idx);
            dedup_mapping.push(u_idx);
        }
    }

    let mut partition_buckets: BTreeMap<(String, usize), Vec<usize>> = BTreeMap::new();
    for (u_idx, &orig_idx) in unique_reqs.iter().enumerate() {
        let req = &requests[orig_idx];
        let norm = normalize_ngram(&req.term);
        let lex_id = engine
            .lexicon()
            .trie
            .get_exact(&norm.canonical_folded)
            .map(|id| id.0)
            .unwrap_or(0);
        let part_id = (lex_id as usize) % SERIES_PARTITION_COUNT;
        partition_buckets
            .entry((req.corpus.as_str().to_string(), part_id))
            .or_default()
            .push(u_idx);
    }

    let distinct_parts = partition_buckets.len();
    let mut ordered_indices = Vec::with_capacity(unique_reqs.len());
    for (_key, u_indices) in partition_buckets {
        ordered_indices.extend(u_indices);
    }

    // `ordered_indices` contains unique-slot indices sorted by partition locality; map to orig slots when executing
    let unique_orig_order: Vec<usize> = ordered_indices.iter().map(|&u| unique_reqs[u]).collect();

    QueryExecutionPlan {
        original_request_count: requests.len(),
        deduplicated_count: unique_reqs.len(),
        distinct_partitions_touched: distinct_parts,
        ordered_indices: unique_orig_order,
        dedup_mapping,
    }
}

/// Executes a batch using partition-locality planning and restores caller ordering seamlessly.
pub fn execute_planned_batch(
    engine: &WordstrataEngine,
    req: &BatchQueryRequest,
) -> Result<PlannedBatchResult> {
    let t0 = Instant::now();
    let plan = build_query_execution_plan(engine, &req.requests);

    // Map each unique key -> computed SeriesQueryResponse
    let mut by_key: BTreeMap<DedupKey, SeriesQueryResponse> = BTreeMap::new();
    for &orig_idx in &plan.ordered_indices {
        let item = &req.requests[orig_idx];
        let norm = normalize_ngram(&item.term);
        let key = DedupKey {
            corpus: item.corpus,
            canonical: norm.canonical_folded,
            view_debug: format!("{:?}", item.view),
            start_year: item.start_year,
            end_year: item.end_year,
        };
        let resp = engine.query_series(item)?;
        by_key.insert(key, resp);
    }

    let mut responses = Vec::with_capacity(req.requests.len());
    for item in &req.requests {
        let norm = normalize_ngram(&item.term);
        let key = DedupKey {
            corpus: item.corpus,
            canonical: norm.canonical_folded,
            view_debug: format!("{:?}", item.view),
            start_year: item.start_year,
            end_year: item.end_year,
        };
        if let Some(r) = by_key.get(&key) {
            responses.push(r.clone());
        }
    }

    Ok(PlannedBatchResult {
        plan,
        responses,
        wall_elapsed_micros: t0.elapsed().as_micros() as u64,
    })
}
