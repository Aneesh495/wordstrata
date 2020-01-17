//! Streaming window collocation PMI and log-Dice analyzer over reference JSONL corpora.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use ws_core::Result;
use ws_ingest::tokenize_english_text;

/// Ranked collocate partner of a query target within raw reference corpora.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CollocateScore {
    pub collocate: String,
    pub cooc_count: u64,
    pub target_total: u64,
    pub collocate_total: u64,
    pub pmi_bits: f64,
    pub log_dice: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CollocationReport {
    pub target: String,
    pub start_year: i16,
    pub end_year: i16,
    pub docs_scanned: usize,
    pub tokens_scanned: u64,
    pub target_occurrences: u64,
    pub top_collocates: Vec<CollocateScore>,
}

#[derive(Deserialize)]
struct RawJsonlDoc {
    year: i16,
    text: String,
}

/// Scans an ingested reference corpus `.jsonl` file and scores PMI + log-Dice collocates
/// within `[-window, +window]` for `[start_year, end_year]`.
pub fn extract_jsonl_collocations(
    jsonl_path: &Path,
    target: &str,
    start_year: i16,
    end_year: i16,
    window: usize,
    min_cooc: u64,
    top_k: usize,
) -> Result<CollocationReport> {
    let tgt = target.trim().to_ascii_lowercase();
    let file = File::open(jsonl_path)?;
    let reader = BufReader::new(file);

    let mut docs_scanned = 0usize;
    let mut tokens_scanned = 0u64;
    let mut unigrams: HashMap<String, u64> = HashMap::new();
    let mut cooc: BTreeMap<String, u64> = BTreeMap::new();
    let mut tgt_total = 0u64;
    let mut dummy_c = 0u64;
    let mut dummy_p = 0u64;

    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(doc) = serde_json::from_str::<RawJsonlDoc>(trimmed) else {
            continue;
        };
        if doc.year < start_year || doc.year > end_year {
            continue;
        }
        docs_scanned += 1;
        let toks = tokenize_english_text(&doc.text, &mut dummy_c, &mut dummy_p);
        tokens_scanned += toks.len() as u64;
        for w in &toks {
            *unigrams.entry(w.clone()).or_insert(0) += 1;
        }
        for (i, w) in toks.iter().enumerate() {
            if w == &tgt {
                tgt_total += 1;
                let lo = i.saturating_sub(window);
                let hi = (i + window + 1).min(toks.len());
                for (j, cw) in toks.iter().enumerate().take(hi).skip(lo) {
                    if j != i && cw != &tgt && cw.len() >= 3 {
                        *cooc.entry(cw.clone()).or_insert(0) += 1;
                    }
                }
            }
        }
    }

    let n = tokens_scanned.max(1) as f64;
    let p_tgt = (tgt_total.max(1) as f64) / n;
    let mut scores = Vec::new();
    for (col, c_ab) in cooc {
        if c_ab < min_cooc {
            continue;
        }
        let c_b = *unigrams.get(&col).unwrap_or(&c_ab);
        let p_ab = (c_ab as f64) / n;
        let p_b = (c_b as f64) / n;
        let pmi = (p_ab / (p_tgt * p_b).max(1e-18)).max(1e-12).log2();
        let dice = (2.0 * (c_ab as f64)) / ((tgt_total + c_b).max(1) as f64);
        let log_dice = 14.0 + dice.max(1e-12).log2();
        scores.push(CollocateScore {
            collocate: col,
            cooc_count: c_ab,
            target_total: tgt_total,
            collocate_total: c_b,
            pmi_bits: pmi,
            log_dice,
        });
    }

    scores.sort_by(|a, b| {
        b.log_dice
            .partial_cmp(&a.log_dice)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.collocate.cmp(&b.collocate))
    });
    scores.truncate(top_k);

    Ok(CollocationReport {
        target: tgt,
        start_year,
        end_year,
        docs_scanned,
        tokens_scanned,
        target_occurrences: tgt_total,
        top_collocates: scores,
    })
}
