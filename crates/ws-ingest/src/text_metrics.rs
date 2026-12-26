//! Diachronic stylometric and vocabulary richness profiler for raw JSONL corpora.

use crate::tokenizer::tokenize_english_text;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use ws_core::Result;

/// Vocabulary concentration & richness profile for one historical era slice.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EraStylometryStats {
    pub decade: i16,
    pub documents: usize,
    pub total_tokens: u64,
    pub vocab_size: usize,
    pub hapax_legomena: usize,
    pub type_token_ratio: f64,
    pub herdans_c: f64,
    pub yules_k: f64,
    pub mean_doc_length_tokens: f64,
    pub mean_token_chars: f64,
}

#[derive(Deserialize)]
struct StyloDoc {
    year: i16,
    text: String,
}

fn compute_decade_stats(
    decade: i16,
    docs: usize,
    counts: &HashMap<String, u64>,
    total_chars: u64,
) -> EraStylometryStats {
    let total_tokens: u64 = counts.values().sum();
    let v = counts.len();
    let mut freq_spec: BTreeMap<u64, u64> = BTreeMap::new();
    for &c in counts.values() {
        *freq_spec.entry(c).or_insert(0) += 1;
    }
    let hapax = *freq_spec.get(&1).unwrap_or(&0) as usize;
    let m2_vm: f64 = freq_spec
        .iter()
        .map(|(&m, &vm)| ((m as f64) * (m as f64)) * (vm as f64))
        .sum();

    let n_f = total_tokens.max(1) as f64;
    let yules_k = if total_tokens > 0 {
        10_000.0 * (m2_vm - n_f) / (n_f * n_f)
    } else {
        0.0
    };
    let herdans_c = if total_tokens > 1 && v > 0 {
        (v as f64).ln() / n_f.ln()
    } else {
        0.0
    };

    EraStylometryStats {
        decade,
        documents: docs,
        total_tokens,
        vocab_size: v,
        hapax_legomena: hapax,
        type_token_ratio: (v as f64) / n_f,
        herdans_c,
        yules_k,
        mean_doc_length_tokens: (total_tokens as f64) / (docs.max(1) as f64),
        mean_token_chars: (total_chars as f64) / n_f,
    }
}

/// Streams a raw JSONL reference corpus and produces decade-by-decade stylometric richness metrics.
pub fn profile_jsonl_stylometry_by_decade(jsonl_path: &Path) -> Result<Vec<EraStylometryStats>> {
    let file = File::open(jsonl_path)?;
    let reader = BufReader::new(file);

    let mut dec_counts: BTreeMap<i16, (usize, HashMap<String, u64>, u64)> = BTreeMap::new();
    let mut dummy_c = 0u64;
    let mut dummy_p = 0u64;

    for line_res in reader.lines() {
        let line = line_res?;
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let Ok(doc) = serde_json::from_str::<StyloDoc>(t) else {
            continue;
        };
        let dec = (doc.year / 10) * 10;
        let toks = tokenize_english_text(&doc.text, &mut dummy_c, &mut dummy_p);
        let entry = dec_counts.entry(dec).or_insert_with(|| (0, HashMap::new(), 0));
        entry.0 += 1;
        for w in toks {
            entry.2 += w.chars().count() as u64;
            *entry.1.entry(w).or_insert(0) += 1;
        }
    }

    Ok(dec_counts
        .into_iter()
        .map(|(dec, (docs, counts, chars))| compute_decade_stats(dec, docs, &counts, chars))
        .collect())
}

#[cfg(test)]
mod mean_document_length_tests {
    use super::*;

    #[test]
    fn empty_token_population_has_zero_mean_document_length() {
        for documents in [0, 1, 3, 100] {
            let stats = compute_decade_stats(1900, documents, &HashMap::new(), 0);
            assert_eq!(stats.total_tokens, 0);
            assert_eq!(stats.mean_doc_length_tokens, 0.0);
            assert_eq!(stats.type_token_ratio, 0.0);
        }
        let counts = HashMap::from([("word".to_string(), 2u64), ("text".to_string(), 4u64)]);
        let stats = compute_decade_stats(1900, 3, &counts, 24);
        assert_eq!(stats.mean_doc_length_tokens, 2.0);
        assert_eq!(stats.mean_token_chars, 4.0);
    }
}
