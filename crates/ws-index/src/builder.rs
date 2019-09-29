use crate::codec::{write_partition_file, SeriesPoint, SERIES_PARTITION_COUNT, WSSP_VERSION_V2};
use crate::corpus_meta::{CategoryYearMass, CorpusIndexMeta, ZipfRankEntry, WSIX_VERSION};
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::path::Path;
use ws_core::{CorpusId, DenominatorRow, Result};
use ws_ingest::{MergedSeriesEntry, RawCorpusCounts, RunMerger, ShardIngestionStats};
use ws_lexicon::LexiconSnapshot;

#[derive(Eq, PartialEq)]
struct TopCandidate {
    total_match: u64,
    total_vol: u64,
    lexeme_id: u32,
}

impl Ord for TopCandidate {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other
            .total_match
            .cmp(&self.total_match)
            .then_with(|| self.lexeme_id.cmp(&other.lexeme_id))
    }
}

impl PartialOrd for TopCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Consumes a sorted `RunMerger` and builds 64 checksummed `.wsp` v2 shards + `corpus.wsi`.
#[allow(clippy::too_many_arguments)]
pub fn build_corpus_index_from_merger(
    corpus_id: CorpusId,
    persistent_version: &str,
    license: &str,
    build_id: &str,
    lexicon: &LexiconSnapshot,
    denominators: BTreeMap<i16, DenominatorRow>,
    ingested_orders: BTreeSet<u8>,
    order_partition_complete: BTreeMap<u8, bool>,
    shard_stats: Vec<ShardIngestionStats>,
    extra_probe_ids: BTreeMap<String, u32>,
    merger: RunMerger,
    out_dir: &Path,
) -> Result<CorpusIndexMeta> {
    std::fs::create_dir_all(out_dir)?;

    let mut partitions: Vec<BTreeMap<(u32, u8, u8), Vec<SeriesPoint>>> =
        vec![BTreeMap::new(); SERIES_PARTITION_COUNT];
    let mut category_annual_mass: BTreeMap<String, BTreeMap<i16, CategoryYearMass>> =
        BTreeMap::new();
    let mut total_by_lexeme: BTreeMap<u32, (u64, u64)> = BTreeMap::new();
    let mut active_lexemes_by_cat_year: BTreeMap<(String, i16), u64> = BTreeMap::new();
    let mut total_distinct_series = 0u64;
    let mut total_observations = 0u64;
    let mut min_year = i16::MAX;
    let mut max_year = i16::MIN;

    let mut prev_series_key: Option<(u32, u8, u8)> = None;

    merger.merge_into(|entry: MergedSeriesEntry| {
        total_observations += 1;
        min_year = min_year.min(entry.year);
        max_year = max_year.max(entry.year);

        let skey = (entry.lexeme_id, entry.pos_code, entry.case_exact);
        if prev_series_key != Some(skey) {
            total_distinct_series += 1;
            prev_series_key = Some(skey);
        }

        let part = (entry.lexeme_id as usize) % SERIES_PARTITION_COUNT;
        partitions[part].entry(skey).or_default().push(SeriesPoint {
            year: entry.year,
            match_count: entry.match_count,
            volume_count: entry.volume_count,
        });

        // Accumulate untagged case-folded (pos=0, case_exact=0) into category aggregates & Zipf
        if entry.pos_code == 0 && entry.case_exact == 0 {
            if let Some(lex) = lexicon.entries.get(entry.lexeme_id as usize) {
                let cat_name = format!("{:?}", lex.category);
                let c_entry = category_annual_mass
                    .entry(cat_name.clone())
                    .or_default()
                    .entry(entry.year)
                    .or_default();
                c_entry.match_count = c_entry.match_count.saturating_add(entry.match_count);
                c_entry.volume_count = c_entry.volume_count.saturating_add(entry.volume_count);
                *active_lexemes_by_cat_year
                    .entry((cat_name, entry.year))
                    .or_insert(0) += 1;
            }
            let tot = total_by_lexeme.entry(entry.lexeme_id).or_insert((0, 0));
            tot.0 = tot.0.saturating_add(entry.match_count);
            tot.1 = tot.1.saturating_add(entry.volume_count);
        }
        Ok(())
    })?;

    for ((cat, yr), cnt) in active_lexemes_by_cat_year {
        if let Some(m) = category_annual_mass.get_mut(&cat).and_then(|y| y.get_mut(&yr)) {
            m.active_lexemes = cnt;
        }
    }

    for (part_idx, series_map) in partitions.into_iter().enumerate() {
        if series_map.is_empty() {
            continue;
        }
        let p_path = out_dir.join(format!("part_{part_idx:03}.wsp"));
        write_partition_file(&p_path, &series_map, WSSP_VERSION_V2)?;
    }

    let zipf_top_terms = compute_top_zipf(lexicon, &total_by_lexeme, 2000);
    if min_year == i16::MAX {
        min_year = denominators.keys().copied().min().unwrap_or(1500);
        max_year = denominators.keys().copied().max().unwrap_or(2019);
    }

    let meta = CorpusIndexMeta {
        format_version: WSIX_VERSION,
        corpus_id,
        persistent_version: persistent_version.to_string(),
        license: license.to_string(),
        lexicon_sha256: lexicon.manifest.lexicon_sha256.clone(),
        build_id: build_id.to_string(),
        min_year,
        max_year,
        ingested_orders,
        order_partition_complete,
        shard_stats,
        denominators,
        extra_probe_ids,
        category_annual_mass,
        zipf_top_terms,
        total_distinct_series,
        total_observations,
    };
    meta.save_wsi(&out_dir.join("corpus.wsi"))?;
    Ok(meta)
}

/// Converts raw-text tokenized `RawCorpusCounts` into the exact same checksummed `.wsi`/`.wsp`
/// layout so reference corpora and Google Books corpora share one uniform query path.
pub fn build_corpus_index_from_raw(
    raw: &RawCorpusCounts,
    persistent_version: &str,
    license: &str,
    build_id: &str,
    lexicon: &LexiconSnapshot,
    out_dir: &Path,
) -> Result<CorpusIndexMeta> {
    let mut merger = RunMerger::new(ws_ingest::ExternalSorterConfig {
        max_in_memory_records: 500_000,
        max_spill_bytes: 500_000_000,
        spill_dir: out_dir.join(".raw_spill_tmp"),
    })?;

    let mut extra_probe_ids = BTreeMap::new();
    let mut next_probe_id = 0x8000_0000u32;

    for (term, by_year) in &raw.unigram_counts {
        let lid = if let Some(entry) = lexicon.lookup_exact(term) {
            entry.id.0
        } else {
            let pid = *extra_probe_ids.entry(term.clone()).or_insert_with(|| {
                let v = next_probe_id;
                next_probe_id += 1;
                v
            });
            pid
        };
        for (&year, &(m_cnt, d_cnt)) in by_year {
            merger.push(ws_ingest::SpillRecord {
                lexeme_id: lid,
                pos_code: 0,
                case_exact: 0,
                year,
                match_count: m_cnt,
                volume_count: d_cnt,
                raw_surface_id: ws_core::fnv1a_64(term.as_bytes()),
            })?;
        }
    }

    for (bg, by_year) in &raw.bigram_counts {
        if let Some(entry) = lexicon.lookup_exact(bg) {
            for (&year, &(m_cnt, d_cnt)) in by_year {
                merger.push(ws_ingest::SpillRecord {
                    lexeme_id: entry.id.0,
                    pos_code: 0,
                    case_exact: 0,
                    year,
                    match_count: m_cnt,
                    volume_count: d_cnt,
                    raw_surface_id: ws_core::fnv1a_64(bg.as_bytes()),
                })?;
            }
        }
    }

    let mut ingested_orders = BTreeSet::new();
    ingested_orders.insert(1);
    ingested_orders.insert(2);
    let mut order_partition_complete = BTreeMap::new();
    order_partition_complete.insert(1, true);
    order_partition_complete.insert(2, true);

    build_corpus_index_from_merger(
        raw.corpus_id,
        persistent_version,
        license,
        build_id,
        lexicon,
        raw.denominators.clone(),
        ingested_orders,
        order_partition_complete,
        Vec::new(),
        extra_probe_ids,
        merger,
        out_dir,
    )
}

fn compute_top_zipf(
    lexicon: &LexiconSnapshot,
    totals: &BTreeMap<u32, (u64, u64)>,
    top_k: usize,
) -> Vec<ZipfRankEntry> {
    let mut heap: BinaryHeap<TopCandidate> = BinaryHeap::new();
    for (&lid, &(tm, tv)) in totals {
        if lexicon.entries.get(lid as usize).is_none() {
            continue;
        }
        let cand = TopCandidate {
            total_match: tm,
            total_vol: tv,
            lexeme_id: lid,
        };
        if heap.len() < top_k {
            heap.push(cand);
        } else if let Some(min_top) = heap.peek() {
            if cand.total_match > min_top.total_match {
                heap.pop();
                heap.push(cand);
            }
        }
    }
    let mut items: Vec<TopCandidate> = heap.into_vec();
    items.sort_by(|a, b| {
        b.total_match
            .cmp(&a.total_match)
            .then_with(|| a.lexeme_id.cmp(&b.lexeme_id))
    });
    items
        .into_iter()
        .enumerate()
        .filter_map(|(i, c)| {
            let lex = lexicon.entries.get(c.lexeme_id as usize)?;
            Some(ZipfRankEntry {
                rank: i + 1,
                lexeme_id: c.lexeme_id,
                canonical: lex.canonical.clone(),
                category: format!("{:?}", lex.category),
                total_match_count: c.total_match,
                total_volume_count: c.total_vol,
            })
        })
        .collect()
}
