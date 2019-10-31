use anyhow::{anyhow, Result};
use chrono::Utc;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use ws_core::{parse_total_counts_text, CorpusId};
use ws_index::build_corpus_index_from_merger;
use ws_ingest::{
    fetch_url_bytes_verified, stream_gzip_shard, ExternalSorterConfig, RunMerger,
    ShardIngestionStats, StreamSourceConfig,
};
use ws_lexicon::LexiconSnapshot;

const OCR_PROBES: &[&str] = &["beft", "fame", "muft", "fuch", "juft", "moft", "firft", "laft"];

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CorpusCheckpoint {
    corpus: String,
    completed_shards: BTreeSet<String>,
    run_paths: Vec<PathBuf>,
    shard_stats: Vec<ShardIngestionStats>,
}

struct CorpusTarget {
    id: CorpusId,
    slug: &'static str,
    version: &'static str,
    num_1gram_shards: usize,
    num_2gram_shards: usize,
}

fn target_for(id: CorpusId) -> Option<CorpusTarget> {
    match id {
        CorpusId::EngGb2020 => Some(CorpusTarget {
            id,
            slug: "eng-gb",
            version: "googlebooks-eng-gb-20200217",
            num_1gram_shards: 4,
            num_2gram_shards: 118,
        }),
        CorpusId::EngUs2020 => Some(CorpusTarget {
            id,
            slug: "eng-us",
            version: "googlebooks-eng-us-20200217",
            num_1gram_shards: 14,
            num_2gram_shards: 0,
        }),
        CorpusId::Eng2020 => Some(CorpusTarget {
            id,
            slug: "eng",
            version: "googlebooks-eng-20200217",
            num_1gram_shards: 24,
            num_2gram_shards: 589,
        }),
        CorpusId::EngFiction2020 => Some(CorpusTarget {
            id,
            slug: "eng-fiction",
            version: "googlebooks-eng-fiction-20200217",
            num_1gram_shards: 4,
            num_2gram_shards: 0,
        }),
        _ => None,
    }
}

pub fn run(
    profile: &str,
    lexicon_path: &Path,
    out_dir: &Path,
    spill_dir: &Path,
    corpora_arg: &str,
    resume: bool,
    fault_inject_stop_after_shard: usize,
) -> Result<()> {
    let lexicon = LexiconSnapshot::load_wslx(lexicon_path)?;

    // Extra OCR artifact probes indexed outside the clean dictionary so studies can measure
    // pre-1850 medial-s confusion (`beft` vs `best`) without polluting lexicon entries.
    let mut extra_probe_ids = BTreeMap::new();
    for (idx, term) in OCR_PROBES.iter().enumerate() {
        if lexicon.lookup_exact(term).is_none() {
            extra_probe_ids.insert((*term).to_string(), 0x7000_0000u32 + idx as u32);
        }
    }

    let selected: Vec<CorpusId> = if corpora_arg.trim().eq_ignore_ascii_case("all") {
        match profile {
            "full" => vec![
                CorpusId::EngGb2020,
                CorpusId::EngUs2020,
                CorpusId::Eng2020,
                CorpusId::EngFiction2020,
            ],
            _ => vec![CorpusId::EngGb2020, CorpusId::EngUs2020, CorpusId::Eng2020],
        }
    } else {
        corpora_arg
            .split(',')
            .map(|s| CorpusId::parse(s).map_err(Into::into))
            .collect::<Result<Vec<_>>>()?
    };

    let mut summaries = Vec::new();
    for cid in selected {
        let tgt = target_for(cid).ok_or_else(|| anyhow!("unsupported stream target {cid}"))?;
        let sum = stream_one_corpus(
            profile,
            &tgt,
            &lexicon,
            &extra_probe_ids,
            out_dir,
            spill_dir,
            resume,
            fault_inject_stop_after_shard,
        )?;
        summaries.push(sum);
    }

    println!("{}", serde_json::to_string_pretty(&summaries)?);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn stream_one_corpus(
    profile: &str,
    tgt: &CorpusTarget,
    lexicon: &LexiconSnapshot,
    extra_probe_ids: &BTreeMap<String, u32>,
    out_dir: &Path,
    spill_root: &Path,
    resume: bool,
    fault_inject_stop_after_shard: usize,
) -> Result<serde_json::Value> {
    let tc_url = format!(
        "https://storage.googleapis.com/books/ngrams/books/20200217/{}/totalcounts-1",
        tgt.slug
    );
    let (tc_bytes, tc_sha) = fetch_url_bytes_verified(&tc_url, 60, 3)?;
    let tc_text = String::from_utf8_lossy(&tc_bytes);
    let denominators = parse_total_counts_text(&tc_text)?;

    let mut shard_urls = Vec::new();
    let max_1gram = match profile {
        "full" => tgt.num_1gram_shards,
        "medium" => tgt.num_1gram_shards.min(3),
        _ => 1,
    };
    for i in 0..max_1gram {
        shard_urls.push((
            1u8,
            format!(
                "https://storage.googleapis.com/books/ngrams/books/20200217/{}/1-{:05}-of-{:05}.gz",
                tgt.slug, i, tgt.num_1gram_shards
            ),
        ));
    }

    let max_2gram = match (profile, tgt.id) {
        ("full", CorpusId::EngGb2020) => 8usize,
        ("full", CorpusId::Eng2020) => 4usize,
        ("demo", CorpusId::EngGb2020) => 1usize,
        _ => 0usize,
    };
    for i in 0..max_2gram {
        shard_urls.push((
            2u8,
            format!(
                "https://storage.googleapis.com/books/ngrams/books/20200217/{}/2-{:05}-of-{:05}.gz",
                tgt.slug, i, tgt.num_2gram_shards
            ),
        ));
    }

    let corpus_spill_dir = spill_root.join(tgt.id.as_str());
    fs::create_dir_all(&corpus_spill_dir)?;
    let ckpt_path = corpus_spill_dir.join("checkpoint.json");

    let mut ckpt = if resume && ckpt_path.exists() {
        let raw = fs::read(&ckpt_path)?;
        serde_json::from_slice::<CorpusCheckpoint>(&raw)?
    } else {
        CorpusCheckpoint {
            corpus: tgt.id.as_str().to_string(),
            completed_shards: BTreeSet::new(),
            run_paths: Vec::new(),
            shard_stats: Vec::new(),
        }
    };

    let pending: Vec<(u8, String)> = shard_urls
        .iter()
        .filter(|(_, url)| !ckpt.completed_shards.contains(url))
        .cloned()
        .collect();

    let stream_cfg = StreamSourceConfig::default();
    let mut processed_this_invocation = 0usize;

    // Process pending shards in bounded parallel batches of up to 3 streams so memory and disk
    // spill stay well below the 5 GB ceiling while saturating HTTP/2 throughput.
    for batch in pending.chunks(3) {
        if fault_inject_stop_after_shard > 0
            && processed_this_invocation >= fault_inject_stop_after_shard
        {
            fs::write(&ckpt_path, serde_json::to_vec_pretty(&ckpt)?)?;
            return Err(anyhow!(
                "fault_inject_stop_after_shard={fault_inject_stop_after_shard} triggered for {} after {} completed shards",
                tgt.id,
                ckpt.completed_shards.len()
            ));
        }

        let to_run: Vec<(usize, &(u8, String))> = if fault_inject_stop_after_shard > 0 {
            let rem = fault_inject_stop_after_shard - processed_this_invocation;
            batch.iter().take(rem).enumerate().collect()
        } else {
            batch.iter().enumerate().collect()
        };

        let batch_results: Vec<Result<(String, ShardIngestionStats, Vec<PathBuf>)>> = to_run
            .par_iter()
            .map(|(sub_idx, (_order, url))| {
                let worker_dir = corpus_spill_dir.join(format!(
                    "worker_{}_{}_{}",
                    ckpt.completed_shards.len(),
                    sub_idx,
                    std::process::id()
                ));
                let mut merger = RunMerger::new(ExternalSorterConfig {
                    max_in_memory_records: 600_000,
                    max_spill_bytes: 1_800_000_000,
                    spill_dir: worker_dir,
                })?;
                let stats = stream_gzip_shard(
                    url,
                    lexicon,
                    extra_probe_ids,
                    &mut merger,
                    &stream_cfg,
                )?;
                let runs = merger.flush_and_preserve_runs()?;
                Ok((url.clone(), stats, runs))
            })
            .collect();

        for res in batch_results {
            let (url, stats, runs) = res?;
            ckpt.completed_shards.insert(url);
            ckpt.shard_stats.push(stats);
            ckpt.run_paths.extend(runs);
            processed_this_invocation += 1;
        }
        if ckpt.run_paths.len() > 8 {
            let compact_path = RunMerger::compact_runs(
                std::mem::take(&mut ckpt.run_paths),
                &corpus_spill_dir,
                &format!("s{}", ckpt.completed_shards.len()),
                2_500_000_000,
            )?;
            ckpt.run_paths = vec![compact_path];
        }
        fs::write(&ckpt_path, serde_json::to_vec_pretty(&ckpt)?)?;

        if fault_inject_stop_after_shard > 0
            && processed_this_invocation >= fault_inject_stop_after_shard
        {
            return Err(anyhow!(
                "fault_inject_stop_after_shard={fault_inject_stop_after_shard} triggered for {} (checkpoint saved with {} shards)",
                tgt.id,
                ckpt.completed_shards.len()
            ));
        }
    }

    // Finalize deterministic k-way merge across all checkpointed runs into .wsi + .wsp shards.
    let mut final_merger = RunMerger::new(ExternalSorterConfig {
        max_in_memory_records: 400_000,
        max_spill_bytes: 2_500_000_000,
        spill_dir: corpus_spill_dir.join("final_merge"),
    })?;
    final_merger.attach_existing_runs(ckpt.run_paths.clone())?;

    let mut ingested_orders = BTreeSet::new();
    let mut order_partition_complete = BTreeMap::new();
    if max_1gram > 0 {
        ingested_orders.insert(1);
        order_partition_complete.insert(1, max_1gram == tgt.num_1gram_shards);
    }
    if max_2gram > 0 {
        ingested_orders.insert(2);
        order_partition_complete.insert(2, max_2gram == tgt.num_2gram_shards);
    }

    let build_id = format!("{}-{}-{}", tgt.id.as_str(), profile, Utc::now().format("%Y%m%dT%H%M%SZ"));
    let corpus_out = out_dir.join(tgt.id.as_str());
    let meta = build_corpus_index_from_merger(
        tgt.id,
        tgt.version,
        "CC-BY-3.0",
        &build_id,
        lexicon,
        denominators,
        ingested_orders,
        order_partition_complete,
        ckpt.shard_stats.clone(),
        extra_probe_ids.clone(),
        final_merger,
        &corpus_out,
    )?;

    // Cleanup checkpoint directory after durable corpus.wsi + part_*.wsp commit.
    let _ = fs::remove_dir_all(&corpus_spill_dir);

    let total_rows_read: u64 = meta
        .shard_stats
        .iter()
        .map(|s| s.parse_metrics.rows_parsed)
        .sum();
    let total_compressed_bytes: u64 = meta
        .shard_stats
        .iter()
        .map(|s| s.compressed_bytes_read)
        .sum();

    Ok(serde_json::json!({
        "corpus": tgt.id.as_str(),
        "version": tgt.version,
        "totalcounts_sha256": tc_sha,
        "shards_ingested": meta.shard_stats.len(),
        "compressed_bytes_streamed": total_compressed_bytes,
        "source_rows_parsed": total_rows_read,
        "distinct_series_indexed": meta.total_distinct_series,
        "observations_indexed": meta.total_observations,
        "order_partition_complete": meta.order_partition_complete,
    }))
}
