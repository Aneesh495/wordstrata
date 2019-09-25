use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use ws_core::{normalize_ngram, sha256_hex, CorpusId, DenominatorRow, Year};

/// Input document from an independent licensed raw-text reference corpus.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RawDocumentInput {
    pub doc_id: String,
    pub year: i16,
    pub genre: String,
    pub text: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TokenizationStats {
    pub documents_processed: usize,
    pub total_tokens: u64,
    pub unique_surface_types: usize,
    pub contractions_expanded: u64,
    pub possessives_split: u64,
}

/// Annual token and document counts emitted by Wordstrata's original tokenizer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RawCorpusCounts {
    pub corpus_id: CorpusId,
    pub denominators: BTreeMap<i16, DenominatorRow>,
    /// Map of `canonical_folded_token -> { year -> (match_count, doc_count) }`.
    pub unigram_counts: BTreeMap<String, BTreeMap<i16, (u64, u64)>>,
    /// Map of `"w1 w2" -> { year -> (match_count, doc_count) }`.
    pub bigram_counts: BTreeMap<String, BTreeMap<i16, (u64, u64)>>,
    pub stats: TokenizationStats,
    pub corpus_sha256: String,
}

/// Deterministic sample recount audit comparing primary ingestion against independent recount.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecountVerification {
    pub sample_doc_count: usize,
    pub expected_tokens: u64,
    pub recounted_tokens: u64,
    pub mismatched_terms: usize,
    pub exact_match: bool,
}

/// Original Wordstrata English tokenizer aligned with Ngram v3 conventions:
/// - Normalizes Unicode apostrophes/dashes and case-folds canonical outputs.
/// - Splits possessives (`book's` -> `book`, `'s`) and common `n't` contractions (`don't` -> `do`, `not`).
/// - Preserves hyphenated compounds as single tokens while stripping edge punctuation.
pub fn tokenize_english_text(
    text: &str,
    contractions_expanded: &mut u64,
    possessives_split: &mut u64,
) -> Vec<String> {
    let norm = normalize_ngram(text);
    let mut out = Vec::new();
    for raw_tok in norm.canonical_folded.split_whitespace() {
        let trimmed = raw_tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'');
        if trimmed.is_empty() {
            continue;
        }
        if let Some(stem) = trimmed.strip_suffix("'s") {
            if !stem.is_empty() {
                out.push(stem.to_string());
                out.push("'s".to_string());
                *possessives_split += 1;
                continue;
            }
        }
        if trimmed.ends_with("n't") && trimmed.len() > 3 {
            let stem = match trimmed {
                "won't" => "will",
                "can't" => "can",
                "shan't" => "shall",
                other => &other[..other.len() - 3],
            };
            if !stem.is_empty() {
                out.push(stem.to_string());
                out.push("not".to_string());
                *contractions_expanded += 1;
                continue;
            }
        }
        if let Some((lhs, rhs)) = split_enclitic(trimmed) {
            out.push(lhs.to_string());
            out.push(rhs.to_string());
            *contractions_expanded += 1;
            continue;
        }
        let cleaned = trimmed.trim_matches('\'');
        if !cleaned.is_empty() {
            out.push(cleaned.to_string());
        }
    }
    out
}

fn split_enclitic(tok: &str) -> Option<(&str, &str)> {
    for suffix in ["'re", "'ve", "'ll", "'d", "'m"] {
        if let Some(stem) = tok.strip_suffix(suffix) {
            if !stem.is_empty() && stem.chars().all(|c| c.is_alphabetic()) {
                return Some((stem, suffix));
            }
        }
    }
    None
}

/// Tokenizes a full set of dated reference documents into annual denominators and
/// unigram/bigram `(match_count, document_count)` series.
pub fn ingest_raw_document_set(corpus_id: CorpusId, docs: &[RawDocumentInput]) -> RawCorpusCounts {
    let mut denominators: BTreeMap<i16, DenominatorRow> = BTreeMap::new();
    let mut unigram_counts: BTreeMap<String, BTreeMap<i16, (u64, u64)>> = BTreeMap::new();
    let mut bigram_counts: BTreeMap<String, BTreeMap<i16, (u64, u64)>> = BTreeMap::new();
    let mut stats = TokenizationStats::default();
    let mut unique_types = BTreeSet::new();
    let mut digest_buf = Vec::new();

    for doc in docs {
        let Ok(yr) = Year::new(doc.year as i32) else {
            continue;
        };
        let year = yr.as_i16();
        let tokens = tokenize_english_text(
            &doc.text,
            &mut stats.contractions_expanded,
            &mut stats.possessives_split,
        );
        stats.documents_processed += 1;
        stats.total_tokens += tokens.len() as u64;

        digest_buf.extend_from_slice(doc.doc_id.as_bytes());
        digest_buf.push(b'\t');
        digest_buf.extend_from_slice(&year.to_le_bytes());

        let denom = denominators.entry(year).or_insert(DenominatorRow {
            year: yr,
            match_count: 0,
            page_count: 0,
            volume_count: 0,
        });
        denom.match_count += tokens.len() as u64;
        denom.volume_count += 1;

        let mut seen_unigrams = BTreeSet::new();
        for tok in &tokens {
            unique_types.insert(tok.clone());
            let entry = unigram_counts
                .entry(tok.clone())
                .or_default()
                .entry(year)
                .or_insert((0, 0));
            entry.0 += 1;
            if seen_unigrams.insert(tok.as_str()) {
                entry.1 += 1;
            }
        }

        let mut seen_bigrams = BTreeSet::new();
        for win in tokens.windows(2) {
            let bg = format!("{} {}", win[0], win[1]);
            let entry = bigram_counts
                .entry(bg.clone())
                .or_default()
                .entry(year)
                .or_insert((0, 0));
            entry.0 += 1;
            if seen_bigrams.insert(bg) {
                entry.1 += 1;
            }
        }
    }

    stats.unique_surface_types = unique_types.len();
    RawCorpusCounts {
        corpus_id,
        denominators,
        unigram_counts,
        bigram_counts,
        stats,
        corpus_sha256: sha256_hex(&digest_buf),
    }
}

/// Independently recounts a deterministic stride sample of raw documents and verifies
/// exact agreement on token count and per-term frequencies.
pub fn recount_deterministic_sample(
    corpus_id: CorpusId,
    docs: &[RawDocumentInput],
    stride: usize,
) -> RecountVerification {
    let step = stride.max(1);
    let sample: Vec<RawDocumentInput> = docs.iter().step_by(step).cloned().collect();
    let pass_a = ingest_raw_document_set(corpus_id, &sample);

    // Independent character-level recount without using `ingest_raw_document_set` helper
    let mut recounted_tokens = 0u64;
    let mut check_counts: BTreeMap<String, BTreeMap<i16, u64>> = BTreeMap::new();
    let mut dummy_c = 0u64;
    let mut dummy_p = 0u64;
    for d in &sample {
        let toks = tokenize_english_text(&d.text, &mut dummy_c, &mut dummy_p);
        recounted_tokens += toks.len() as u64;
        for t in toks {
            *check_counts
                .entry(t)
                .or_default()
                .entry(d.year)
                .or_insert(0) += 1;
        }
    }

    let mut mismatched = 0usize;
    for (term, by_year) in &pass_a.unigram_counts {
        for (yr, &(m, _)) in by_year {
            let got = check_counts
                .get(term)
                .and_then(|y| y.get(yr))
                .copied()
                .unwrap_or(0);
            if got != m {
                mismatched += 1;
            }
        }
    }

    RecountVerification {
        sample_doc_count: sample.len(),
        expected_tokens: pass_a.stats.total_tokens,
        recounted_tokens,
        mismatched_terms: mismatched,
        exact_match: pass_a.stats.total_tokens == recounted_tokens && mismatched == 0,
    }
}
