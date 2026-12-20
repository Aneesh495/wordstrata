use crate::codec::{lookup_series_in_partition, SeriesPoint, SERIES_PARTITION_COUNT};
use crate::corpus_meta::CorpusIndexMeta;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use ws_core::{
    ensure_no_pos_double_count, normalize_ngram, resolve_annual_series, AnnualObservation,
    CorpusId, LexicalCategory, ObservationStatus, PosTag, QueryView, Result, SeriesCoverageSummary,
    UnavailabilityReason, WordstrataError,
};
use ws_lexicon::LexiconSnapshot;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeriesQueryRequest {
    pub term: String,
    pub corpus: CorpusId,
    pub view: QueryView,
    pub start_year: i16,
    pub end_year: i16,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryCostMetrics {
    pub cache_hits: usize,
    pub cache_misses: usize,
    pub disk_bytes_read: u64,
    pub elapsed_micros: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeriesQueryResponse {
    pub query: String,
    pub canonical_term: String,
    pub in_lexicon: bool,
    pub lexeme_id: Option<u32>,
    pub category: LexicalCategory,
    pub corpus: CorpusId,
    pub corpus_version: String,
    pub view: QueryView,
    pub partition_complete: bool,
    pub series: Vec<AnnualObservation>,
    pub summary: SeriesCoverageSummary,
    pub cost: QueryCostMetrics,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiCorpusSeriesResult {
    pub term: String,
    pub results: Vec<SeriesQueryResponse>,
    pub overlapping_warning: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchQueryRequest {
    pub requests: Vec<SeriesQueryRequest>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchQueryResponse {
    pub items: Vec<SeriesQueryResponse>,
    pub total_elapsed_micros: u64,
}

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
struct CacheKey {
    corpus: CorpusId,
    lexeme_id: u32,
    pos_code: u8,
    case_exact: u8,
}

/// Budget-aware LRU cache bounding memory footprint of cached `SeriesPoint` vectors.
struct BoundedSeriesCache {
    max_bytes: usize,
    used_bytes: usize,
    order: VecDeque<CacheKey>,
    entries: HashMap<CacheKey, Arc<Vec<SeriesPoint>>>,
}

impl BoundedSeriesCache {
    fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes: max_bytes.max(1024 * 1024),
            used_bytes: 0,
            order: VecDeque::new(),
            entries: HashMap::new(),
        }
    }

    fn get(&mut self, key: &CacheKey) -> Option<Arc<Vec<SeriesPoint>>> {
        if let Some(val) = self.entries.get(key).cloned() {
            self.order.retain(|k| k != key);
            self.order.push_back(key.clone());
            return Some(val);
        }
        None
    }

    fn insert(&mut self, key: CacheKey, val: Vec<SeriesPoint>) {
        let entry_bytes = 64 + val.len() * std::mem::size_of::<SeriesPoint>();
        if entry_bytes > self.max_bytes {
            return;
        }
        if let Some(old) = self.entries.remove(&key) {
            self.used_bytes = self
                .used_bytes
                .saturating_sub(64 + old.len() * std::mem::size_of::<SeriesPoint>());
            self.order.retain(|k| k != &key);
        }
        while self.used_bytes + entry_bytes > self.max_bytes {
            if let Some(evicted) = self.order.pop_front() {
                if let Some(old) = self.entries.remove(&evicted) {
                    self.used_bytes = self
                        .used_bytes
                        .saturating_sub(64 + old.len() * std::mem::size_of::<SeriesPoint>());
                }
            } else {
                break;
            }
        }
        self.used_bytes += entry_bytes;
        self.order.push_back(key.clone());
        self.entries.insert(key, Arc::new(val));
    }
}

struct LoadedCorpus {
    dir: PathBuf,
    meta: CorpusIndexMeta,
}

/// Primary Wordstrata query engine executing exact, variant, inflection, POS, and batch queries
/// over versioned `.wsi`/`.wsp` shards with bounded LRU caching and strict provenance invariants.
pub struct WordstrataEngine {
    lexicon: Arc<LexiconSnapshot>,
    corpora: HashMap<CorpusId, LoadedCorpus>,
    cache: Mutex<BoundedSeriesCache>,
}

impl WordstrataEngine {
    pub fn open(index_root: &Path, cache_budget_bytes: usize) -> Result<Self> {
        if !index_root.is_dir() {
            return Err(WordstrataError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("index directory missing: {}", index_root.display()),
            )));
        }
        let lex_path = index_root.join("lexicon.wslx");
        if !lex_path.is_file() {
            return Err(WordstrataError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("lexicon missing: {}", lex_path.display()),
            )));
        }
        let lexicon = Arc::new(LexiconSnapshot::load_wslx(&lex_path)?);
        let mut corpora = HashMap::new();

        if let Ok(rd) = std::fs::read_dir(index_root) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    let wsi = p.join("corpus.wsi");
                    if wsi.exists() {
                        let meta = CorpusIndexMeta::load_wsi(&wsi)?;
                        if meta.lexicon_sha256 != lexicon.manifest.lexicon_sha256 {
                            return Err(WordstrataError::LexiconHashMismatch {
                                expected: lexicon.manifest.lexicon_sha256.clone(),
                                actual: meta.lexicon_sha256,
                            });
                        }
                        corpora.insert(meta.corpus_id, LoadedCorpus { dir: p, meta });
                    }
                }
            }
        }

        Ok(Self {
            lexicon,
            corpora,
            cache: Mutex::new(BoundedSeriesCache::new(cache_budget_bytes)),
        })
    }

    pub fn from_parts(
        lexicon: LexiconSnapshot,
        corpus_dirs: Vec<(CorpusId, PathBuf)>,
        cache_budget_bytes: usize,
    ) -> Result<Self> {
        let mut corpora = HashMap::new();
        for (cid, dir) in corpus_dirs {
            let meta = CorpusIndexMeta::load_wsi(&dir.join("corpus.wsi"))?;
            if meta.lexicon_sha256 != lexicon.manifest.lexicon_sha256 {
                return Err(WordstrataError::LexiconHashMismatch {
                    expected: lexicon.manifest.lexicon_sha256.clone(),
                    actual: meta.lexicon_sha256,
                });
            }
            corpora.insert(cid, LoadedCorpus { dir, meta });
        }
        Ok(Self {
            lexicon: Arc::new(lexicon),
            corpora,
            cache: Mutex::new(BoundedSeriesCache::new(cache_budget_bytes)),
        })
    }

    pub fn lexicon(&self) -> &LexiconSnapshot {
        &self.lexicon
    }

    pub fn corpus_metas(&self) -> Vec<&CorpusIndexMeta> {
        let mut v: Vec<&CorpusIndexMeta> = self.corpora.values().map(|c| &c.meta).collect();
        v.sort_by_key(|m| m.corpus_id);
        v
    }

    pub fn get_corpus_meta(&self, corpus: CorpusId) -> Option<&CorpusIndexMeta> {
        self.corpora.get(&corpus).map(|c| &c.meta)
    }

    /// Queries a single term-corpus-view over `[start_year, end_year]` with exact observability status.
    pub fn query_series(&self, req: &SeriesQueryRequest) -> Result<SeriesQueryResponse> {
        let t0 = Instant::now();
        let norm = normalize_ngram(&req.term);
        let canonical = norm.canonical_folded.clone();

        let lex_entry = self.lexicon.lookup_exact(&req.term);
        let Some(corpus_handle) = self.corpora.get(&req.corpus) else {
            return Err(WordstrataError::UnknownCorpus(req.corpus.as_str().to_string()));
        };

        let probe_id = corpus_handle.meta.extra_probe_ids.get(&canonical).copied();
        let (lexeme_id, in_lexicon, category, word_count) = if let Some(entry) = lex_entry {
            (Some(entry.id.0), true, entry.category, entry.word_count)
        } else if let Some(pid) = probe_id {
            (Some(pid), false, LexicalCategory::OutOfLexicon, norm.token_count.max(1) as u8)
        } else {
            (None, false, LexicalCategory::OutOfLexicon, norm.token_count.max(1) as u8)
        };

        let ngram_order_supported = corpus_handle.meta.ingested_orders.contains(&word_count);
        let partition_complete = corpus_handle
            .meta
            .order_partition_complete
            .get(&word_count)
            .copied()
            .unwrap_or(false);

        let mut cost = QueryCostMetrics {
            cache_hits: 0,
            cache_misses: 0,
            disk_bytes_read: 0,
            elapsed_micros: 0,
        };

        // If out-of-lexicon and not in tracked probes, every year resolves to Unavailable(OutOfLexiconUnindexed).
        let Some(lid) = lexeme_id else {
            let mut series = Vec::new();
            for yr in req.start_year..=req.end_year {
                series.push(AnnualObservation {
                    year: yr,
                    corpus: req.corpus,
                    view: req.view,
                    status: ObservationStatus::Unavailable {
                        reason: UnavailabilityReason::OutOfLexiconUnindexed,
                    },
                });
            }
            let summary = SeriesCoverageSummary {
                start_year: req.start_year,
                end_year: req.end_year,
                total_years: series.len(),
                observed_years: 0,
                censored_years: 0,
                unavailable_years: series.len(),
                measurable_zero_years: 0,
                total_match_count: 0,
                total_volume_count: 0,
                peak_year: None,
                peak_ppm: None,
                mean_observed_ppm: None,
            };
            cost.elapsed_micros = t0.elapsed().as_micros() as u64;
            return Ok(SeriesQueryResponse {
                query: req.term.clone(),
                canonical_term: canonical,
                in_lexicon,
                lexeme_id: None,
                category,
                corpus: req.corpus,
                corpus_version: corpus_handle.meta.persistent_version.clone(),
                view: req.view,
                partition_complete,
                series,
                summary,
                cost,
            });
        };

        let mut observed_by_year: BTreeMap<i16, (u64, u64)> = BTreeMap::new();
        match req.view {
            QueryView::StrictSurface => {
                let pts = self.load_points(corpus_handle, lid, 0, 1, &mut cost)?;
                for pt in pts.iter() {
                    observed_by_year.insert(pt.year, (pt.match_count, pt.volume_count));
                }
            }
            QueryView::CaseFoldedSurface | QueryView::ExactPhrase => {
                let pts = self.load_points(corpus_handle, lid, 0, 0, &mut cost)?;
                for pt in pts.iter() {
                    observed_by_year.insert(pt.year, (pt.match_count, pt.volume_count));
                }
            }
            QueryView::PosTagged(tag) => {
                if corpus_handle.meta.corpus_id.is_raw_enumerated() {
                    return Err(WordstrataError::UnsupportedView {
                        view: req.view.to_string(),
                        corpus: req.corpus.as_str().to_string(),
                    });
                }
                let pts = self.load_points(corpus_handle, lid, tag.code(), 0, &mut cost)?;
                for pt in pts.iter() {
                    observed_by_year.insert(pt.year, (pt.match_count, pt.volume_count));
                }
            }
            QueryView::InflectionFamily => {
                // Strictly sums untagged (`pos_code = 0`) forms across unique family lexeme IDs
                // so POS-tagged rows are never double-counted with untagged rows.
                ensure_no_pos_double_count(&[QueryView::InflectionFamily])?;
                let mut ids = vec![lid];
                if let Some(entry) = lex_entry {
                    for inf in &entry.inflections {
                        if let Some(inf_entry) = self.lexicon.lookup_exact(inf) {
                            if !ids.contains(&inf_entry.id.0) {
                                ids.push(inf_entry.id.0);
                            }
                        }
                    }
                }
                for id in ids {
                    let pts = self.load_points(corpus_handle, id, 0, 0, &mut cost)?;
                    for pt in pts.iter() {
                        let slot = observed_by_year.entry(pt.year).or_insert((0, 0));
                        slot.0 = slot.0.saturating_add(pt.match_count);
                        slot.1 = slot.1.saturating_add(pt.volume_count);
                    }
                }
            }
            QueryView::HistoricalOrthography => {
                let mut ids = vec![lid];
                if let Some(entry) = lex_entry {
                    for var in &entry.variant_counterparts {
                        if let Some(v_entry) = self.lexicon.lookup_exact(var) {
                            if !ids.contains(&v_entry.id.0) {
                                ids.push(v_entry.id.0);
                            }
                        }
                    }
                }
                for id in ids {
                    let pts = self.load_points(corpus_handle, id, 0, 0, &mut cost)?;
                    for pt in pts.iter() {
                        let slot = observed_by_year.entry(pt.year).or_insert((0, 0));
                        slot.0 = slot.0.saturating_add(pt.match_count);
                        slot.1 = slot.1.saturating_add(pt.volume_count);
                    }
                }
            }
        }

        // Note: if observed_by_year has hits on a partially-ingested 2-gram slice, treat that
        // term as observed for its seen years, while missing years are Unavailable(PartitionNotIngested)
        // when `partition_complete == false`!
        let (series, summary) = if partition_complete {
            resolve_annual_series(
                req.corpus,
                req.view,
                req.start_year,
                req.end_year,
                &corpus_handle.meta.denominators,
                true,
                ngram_order_supported,
                &observed_by_year,
            )
        } else {
            resolve_partial_partition_series(
                req.corpus,
                req.view,
                req.start_year,
                req.end_year,
                &corpus_handle.meta.denominators,
                ngram_order_supported,
                &observed_by_year,
            )
        };

        cost.elapsed_micros = t0.elapsed().as_micros() as u64;
        Ok(SeriesQueryResponse {
            query: req.term.clone(),
            canonical_term: canonical,
            in_lexicon,
            lexeme_id: Some(lid),
            category,
            corpus: req.corpus,
            corpus_version: corpus_handle.meta.persistent_version.clone(),
            view: req.view,
            partition_complete,
            series,
            summary,
            cost,
        })
    }

    /// Vectorized parallel multi-series query across independent requests.
    pub fn query_batch(&self, batch: &BatchQueryRequest) -> Result<BatchQueryResponse> {
        let t0 = Instant::now();
        let items: Result<Vec<SeriesQueryResponse>> = batch
            .requests
            .par_iter()
            .map(|r| self.query_series(r))
            .collect();
        Ok(BatchQueryResponse {
            items: items?,
            total_elapsed_micros: t0.elapsed().as_micros() as u64,
        })
    }

    /// Queries the same term across multiple corpora and flags overlapping corpus subsets.
    pub fn query_multi_corpus(
        &self,
        term: &str,
        corpora: &[CorpusId],
        view: QueryView,
        start_year: i16,
        end_year: i16,
    ) -> Result<MultiCorpusSeriesResult> {
        let mut warning = None;
        for (i, a) in corpora.iter().enumerate() {
            for b in corpora.iter().skip(i + 1) {
                if a.overlaps_with(*b) {
                    warning = Some(format!(
                        "corpora {} and {} overlap in underlying Google Books volumes and are not statistically independent",
                        a.as_str(),
                        b.as_str()
                    ));
                }
            }
        }
        let reqs: Vec<SeriesQueryRequest> = corpora
            .iter()
            .map(|&corpus| SeriesQueryRequest {
                term: term.to_string(),
                corpus,
                view,
                start_year,
                end_year,
            })
            .collect();
        let batch = self.query_batch(&BatchQueryRequest { requests: reqs })?;
        Ok(MultiCorpusSeriesResult {
            term: term.to_string(),
            results: batch.items,
            overlapping_warning: warning,
        })
    }

    fn load_points(
        &self,
        corpus_handle: &LoadedCorpus,
        lexeme_id: u32,
        pos_code: u8,
        case_exact: u8,
        cost: &mut QueryCostMetrics,
    ) -> Result<Arc<Vec<SeriesPoint>>> {
        let key = CacheKey {
            corpus: corpus_handle.meta.corpus_id,
            lexeme_id,
            pos_code,
            case_exact,
        };
        if let Some(hit) = self.cache.lock().unwrap().get(&key) {
            cost.cache_hits += 1;
            return Ok(hit);
        }
        cost.cache_misses += 1;

        let part = (lexeme_id as usize) % SERIES_PARTITION_COUNT;
        let part_path = corpus_handle.dir.join(format!("part_{part:03}.wsp"));
        let pts = if part_path.exists() {
            let (maybe_pts, bytes_read) =
                lookup_series_in_partition(&part_path, lexeme_id, pos_code, case_exact, false)?;
            cost.disk_bytes_read += bytes_read;
            maybe_pts.unwrap_or_default()
        } else {
            Vec::new()
        };

        let arc = Arc::new(pts.clone());
        self.cache.lock().unwrap().insert(key, pts);
        Ok(arc)
    }

    pub fn parse_pos_tag(s: &str) -> Result<PosTag> {
        let up = format!("_{}", s.trim().trim_start_matches('_').to_ascii_uppercase());
        PosTag::from_suffix(&up).ok_or_else(|| WordstrataError::InvalidPosTag(s.to_string()))
    }
}

fn resolve_partial_partition_series(
    corpus: CorpusId,
    view: QueryView,
    start_year: i16,
    end_year: i16,
    denominators: &BTreeMap<i16, ws_core::DenominatorRow>,
    ngram_order_supported: bool,
    observed_by_year: &BTreeMap<i16, (u64, u64)>,
) -> (Vec<AnnualObservation>, SeriesCoverageSummary) {
    // When a term WAS observed in at least one year inside a partial shard slice, its shard was
    // present; if it had 0 observed years across a partial slice, absent years remain Unavailable(PartitionNotIngested).
    let term_present_in_ingested_slice = !observed_by_year.is_empty();
    resolve_annual_series(
        corpus,
        view,
        start_year,
        end_year,
        denominators,
        term_present_in_ingested_slice,
        ngram_order_supported,
        observed_by_year,
    )
}
