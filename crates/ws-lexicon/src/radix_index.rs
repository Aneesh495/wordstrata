use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use ws_core::{CanonicalLexemeId, Result, WordstrataError};

/// Block-compressed front-coded sorted string table providing memory-compact storage
/// and O(log N) block search for large English lexicons.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrontCodedBlock {
    pub first_term: String,
    pub first_id: u32,
    pub entries: Vec<(u16, String, u32)>, // (shared_prefix_bytes, suffix, lexeme_id)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrontCodedLexiconTable {
    pub block_size: usize,
    pub total_terms: usize,
    pub blocks: Vec<FrontCodedBlock>,
    pub raw_bytes_uncompressed: usize,
    pub compressed_string_bytes: usize,
}

impl FrontCodedLexiconTable {
    pub fn build(terms: &[(String, CanonicalLexemeId)], block_size: usize) -> Self {
        let mut sorted_terms = terms.to_vec();
        sorted_terms.sort_by(|a, b| a.0.cmp(&b.0));
        let bsize = block_size.max(4);
        let mut blocks = Vec::new();
        let mut raw_bytes_uncompressed = 0usize;
        let mut compressed_string_bytes = 0usize;

        for chunk in sorted_terms.chunks(bsize) {
            let first_term = chunk[0].0.clone();
            let first_id = chunk[0].1 .0;
            raw_bytes_uncompressed += first_term.len();
            compressed_string_bytes += first_term.len();

            let mut entries = Vec::with_capacity(chunk.len().saturating_sub(1));
            let mut prev = first_term.as_str();
            for (term, id) in chunk.iter().skip(1) {
                raw_bytes_uncompressed += term.len();
                let lcp = common_prefix_len_chars(prev, term);
                let suffix: String = term.chars().skip(lcp).collect();
                compressed_string_bytes += suffix.len() + 2;
                entries.push((lcp as u16, suffix, id.0));
                prev = term.as_str();
            }
            blocks.push(FrontCodedBlock {
                first_term,
                first_id,
                entries,
            });
        }

        Self {
            block_size: bsize,
            total_terms: sorted_terms.len(),
            blocks,
            raw_bytes_uncompressed,
            compressed_string_bytes,
        }
    }

    pub fn lookup(&self, query: &str) -> Option<CanonicalLexemeId> {
        if self.blocks.is_empty() {
            return None;
        }
        let block_idx = match self
            .blocks
            .binary_search_by(|b| b.first_term.as_str().cmp(query))
        {
            Ok(idx) => return Some(CanonicalLexemeId(self.blocks[idx].first_id)),
            Err(0) => return None,
            Err(idx) => idx - 1,
        };

        let block = &self.blocks[block_idx];
        let mut cur = block.first_term.clone();
        for (lcp, suffix, id) in &block.entries {
            let prefix: String = cur.chars().take(*lcp as usize).collect();
            cur = format!("{prefix}{suffix}");
            if cur == query {
                return Some(CanonicalLexemeId(*id));
            }
            if cur.as_str() > query {
                break;
            }
        }
        None
    }

    pub fn compression_ratio(&self) -> f64 {
        if self.compressed_string_bytes == 0 {
            return 1.0;
        }
        self.raw_bytes_uncompressed as f64 / self.compressed_string_bytes as f64
    }

    pub fn verify_exhaustive(&self, expected: &[(String, CanonicalLexemeId)]) -> Result<()> {
        for (term, id) in expected {
            if self.lookup(term) != Some(*id) {
                return Err(WordstrataError::MalformedRecord(format!(
                    "front-coded table lookup mismatch for '{term}'"
                )));
            }
        }
        Ok(())
    }
}

fn common_prefix_len_chars(a: &str, b: &str) -> usize {
    a.chars().zip(b.chars()).take_while(|(x, y)| x == y).count()
}

/// Inverted morphological index mapping any surface inflection back to canonical lexeme IDs.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct InflectionReverseIndex {
    pub map: BTreeMap<String, Vec<CanonicalLexemeId>>,
}

impl InflectionReverseIndex {
    pub fn insert(&mut self, surface: &str, lex_id: CanonicalLexemeId) {
        let entry = self.map.entry(surface.to_lowercase()).or_default();
        if !entry.contains(&lex_id) {
            entry.push(lex_id);
        }
    }

    pub fn lookup_roots(&self, surface: &str) -> &[CanonicalLexemeId] {
        self.map
            .get(&surface.to_lowercase())
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }
}
