//! Inverted semantic domain & SCOWL tier index with binary serialization.

use crate::domains::LemmaDomainProfile;
use crate::store::LexiconSnapshot;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use ws_core::{crc32_bytes, CanonicalLexemeId, Result, WordstrataError};

pub const DOMAIN_INDEX_MAGIC: [u8; 4] = *b"WSDI";

/// Inverted postings list mapping semantic domains & dictionary tiers to sorted `u32` lexeme IDs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticDomainIndex {
    pub domain_postings: BTreeMap<String, Vec<u32>>,
    pub tier_postings: BTreeMap<u8, Vec<u32>>,
    pub total_lexemes_indexed: usize,
}

/// Similarity & membership overlap metrics between two semantic domains.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DomainOverlapReport {
    pub domain_a: String,
    pub domain_b: String,
    pub count_a: usize,
    pub count_b: usize,
    pub intersection_count: usize,
    pub jaccard_similarity: f64,
    pub sample_shared_terms: Vec<String>,
}

impl SemanticDomainIndex {
    /// Builds an inverted semantic domain + SCOWL tier index from a harmonized snapshot
    /// and optional WordNet domain profiles.
    pub fn build(
        lexicon: &LexiconSnapshot,
        wn_domains: &BTreeMap<String, LemmaDomainProfile>,
    ) -> Self {
        let mut domain_sets: BTreeMap<String, BTreeSet<u32>> = BTreeMap::new();
        let mut tier_sets: BTreeMap<u8, BTreeSet<u32>> = BTreeMap::new();

        for entry in &lexicon.entries {
            let id = entry.id.0;
            if let Some(tier) = entry.scowl_tier {
                tier_sets.entry(tier).or_default().insert(id);
            }
            if let Some(prof) = wn_domains.get(&entry.canonical) {
                for dom in &prof.domains {
                    domain_sets.entry(dom.clone()).or_default().insert(id);
                }
            }
            let cat_tag = format!("category:{:?}", entry.category).to_ascii_lowercase();
            domain_sets.entry(cat_tag).or_default().insert(id);
        }

        Self {
            domain_postings: domain_sets
                .into_iter()
                .map(|(k, v)| (k, v.into_iter().collect()))
                .collect(),
            tier_postings: tier_sets
                .into_iter()
                .map(|(k, v)| (k, v.into_iter().collect()))
                .collect(),
            total_lexemes_indexed: lexicon.entries.len(),
        }
    }

    pub fn lookup_domain(&self, domain: &str) -> &[u32] {
        self.domain_postings
            .get(domain)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn lookup_tier(&self, tier: u8) -> &[u32] {
        self.tier_postings
            .get(&tier)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Sorted intersection of two ascending `u32` posting slices in O(N + M).
    pub fn intersect_sorted(a: &[u32], b: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(a.len().min(b.len()));
        let (mut i, mut j) = (0usize, 0usize);
        while i < a.len() && j < b.len() {
            match a[i].cmp(&b[j]) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    out.push(a[i]);
                    i += 1;
                    j += 1;
                }
            }
        }
        out
    }

    /// Computes overlap statistics and Jaccard similarity between two domain keys.
    pub fn compare_domains(
        &self,
        domain_a: &str,
        domain_b: &str,
        lexicon: &LexiconSnapshot,
        sample_limit: usize,
    ) -> DomainOverlapReport {
        let pa = self.lookup_domain(domain_a);
        let pb = self.lookup_domain(domain_b);
        let inter = Self::intersect_sorted(pa, pb);
        let union_len = pa.len() + pb.len() - inter.len();
        let jacc = if union_len > 0 {
            (inter.len() as f64) / (union_len as f64)
        } else {
            0.0
        };
        let samples = inter
            .iter()
            .take(sample_limit)
            .filter_map(|&id| lexicon.entries.get(id as usize).map(|e| e.canonical.clone()))
            .collect();
        DomainOverlapReport {
            domain_a: domain_a.to_string(),
            domain_b: domain_b.to_string(),
            count_a: pa.len(),
            count_b: pb.len(),
            intersection_count: inter.len(),
            jaccard_similarity: jacc,
            sample_shared_terms: samples,
        }
    }

    /// Filters lexeme IDs matching `(domain, max_scowl_tier)` cleanly.
    pub fn filter_domain_and_max_tier(
        &self,
        domain: &str,
        max_tier: u8,
    ) -> Vec<CanonicalLexemeId> {
        let dom = self.lookup_domain(domain);
        if dom.is_empty() {
            return Vec::new();
        }
        let mut eligible = Vec::new();
        for (&tier, ids) in &self.tier_postings {
            if tier <= max_tier {
                eligible.extend_from_slice(ids);
            }
        }
        eligible.sort_unstable();
        eligible.dedup();
        Self::intersect_sorted(dom, &eligible)
            .into_iter()
            .map(CanonicalLexemeId)
            .collect()
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let body = serde_json::to_vec(self)
            .map_err(|e| WordstrataError::MalformedRecord(format!("domain index encode: {e}")))?;
        let mut out = Vec::with_capacity(8 + body.len() + 4);
        out.extend_from_slice(&DOMAIN_INDEX_MAGIC);
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        let crc = crc32_bytes(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        Ok(out)
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self> {
        if raw.len() < 12 || raw[0..4] != DOMAIN_INDEX_MAGIC {
            return Err(WordstrataError::MalformedRecord(
                "invalid domain index magic".into(),
            ));
        }
        let payload_len = raw.len() - 4;
        let expected = u32::from_le_bytes(raw[payload_len..].try_into().unwrap());
        let actual = crc32_bytes(&raw[..payload_len]);
        if expected != actual {
            return Err(WordstrataError::ChecksumMismatch {
                context: "semantic_domain_index".into(),
                expected: format!("{expected:08x}"),
                actual: format!("{actual:08x}"),
            });
        }
        let json_len = u32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize;
        if 8 + json_len != payload_len {
            return Err(WordstrataError::MalformedRecord(
                "domain index payload length mismatch".into(),
            ));
        }
        serde_json::from_slice(&raw[8..8 + json_len])
            .map_err(|e| WordstrataError::MalformedRecord(format!("domain index decode: {e}")))
    }
}
