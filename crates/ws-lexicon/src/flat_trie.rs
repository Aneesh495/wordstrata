//! Contiguous cache-friendly binary prefix directory for deterministic lexicon lookups.

use ws_core::{crc32_bytes, CanonicalLexemeId, Result, WordstrataError};

pub const FLAT_TRIE_MAGIC: [u8; 4] = *b"WSFT";

/// Compact flat lexicographically sorted table with 64-entry skip directory and CRC32 check.
#[derive(Debug, Clone)]
pub struct FlatPrefixDirectory {
    terms: Vec<String>,
    ids: Vec<u32>,
    block_anchors: Vec<(String, usize)>,
    stride: usize,
}

impl FlatPrefixDirectory {
    /// Builds a flat prefix directory from arbitrary `(term, lexeme_id)` items.
    pub fn build(items: &[(String, CanonicalLexemeId)], stride: usize) -> Self {
        let s = stride.max(8);
        let mut sorted = items.to_vec();
        sorted.sort_by(|a, b| a.0.cmp(&b.0));
        sorted.dedup_by(|a, b| a.0 == b.0);

        let mut terms = Vec::with_capacity(sorted.len());
        let mut ids = Vec::with_capacity(sorted.len());
        let mut anchors = Vec::new();
        for (idx, (t, id)) in sorted.into_iter().enumerate() {
            if idx % s == 0 {
                anchors.push((t.clone(), idx));
            }
            terms.push(t);
            ids.push(id.0);
        }
        Self {
            terms,
            ids,
            block_anchors: anchors,
            stride: s,
        }
    }

    pub fn len(&self) -> usize {
        self.terms.len()
    }

    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    /// Locates the narrow `[lo, hi)` slice inside the block anchors via binary search.
    fn narrow_range(&self, key: &str) -> (usize, usize) {
        if self.terms.is_empty() {
            return (0, 0);
        }
        let anchor_idx = match self
            .block_anchors
            .binary_search_by(|(anc, _)| anc.as_str().cmp(key))
        {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        let lo = self.block_anchors[anchor_idx].1;
        let hi = self
            .block_anchors
            .get(anchor_idx + 1)
            .map(|x| x.1)
            .unwrap_or(self.terms.len());
        (lo, hi)
    }

    /// Exact lookup in O(log(N/stride) + log(stride)).
    pub fn get_exact(&self, key: &str) -> Option<CanonicalLexemeId> {
        let (lo, hi) = self.narrow_range(key);
        let slice = &self.terms[lo..hi];
        match slice.binary_search_by(|probe| probe.as_str().cmp(key)) {
            Ok(rel) => Some(CanonicalLexemeId(self.ids[lo + rel])),
            Err(_) => None,
        }
    }

    /// Returns up to `limit` lexicographically ordered terms starting with `prefix`.
    pub fn prefix_matches(&self, prefix: &str, limit: usize) -> Vec<(String, CanonicalLexemeId)> {
        if limit == 0 || self.terms.is_empty() {
            return Vec::new();
        }
        let (lo, hi) = self.narrow_range(prefix);
        let slice = &self.terms[lo..hi];
        let start_rel = match slice.binary_search_by(|probe| probe.as_str().cmp(prefix)) {
            Ok(i) | Err(i) => i,
        };
        let mut out = Vec::new();
        for idx in (lo + start_rel)..self.terms.len() {
            if !self.terms[idx].starts_with(prefix) {
                break;
            }
            out.push((self.terms[idx].clone(), CanonicalLexemeId(self.ids[idx])));
            if out.len() >= limit {
                break;
            }
        }
        out
    }

    /// Serializes flat prefix directory to bytes guarded by magic header and CRC32 footer.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&FLAT_TRIE_MAGIC);
        buf.extend_from_slice(&(self.stride as u32).to_le_bytes());
        buf.extend_from_slice(&(self.terms.len() as u32).to_le_bytes());
        for (term, &id) in self.terms.iter().zip(self.ids.iter()) {
            let bytes = term.as_bytes();
            let tlen = bytes.len().min(u16::MAX as usize) as u16;
            buf.extend_from_slice(&id.to_le_bytes());
            buf.extend_from_slice(&tlen.to_le_bytes());
            buf.extend_from_slice(&bytes[..tlen as usize]);
        }
        let crc = crc32_bytes(&buf);
        buf.extend_from_slice(&crc.to_le_bytes());
        buf
    }

    /// Parses and CRC-verifies serialized bytes back into a `FlatPrefixDirectory`.
    pub fn from_bytes(raw: &[u8]) -> Result<Self> {
        if raw.len() < 16 || raw[0..4] != FLAT_TRIE_MAGIC {
            return Err(WordstrataError::MalformedRecord(
                "invalid flat prefix directory magic".into(),
            ));
        }
        let payload_len = raw.len() - 4;
        let expected_crc = u32::from_le_bytes(raw[payload_len..].try_into().unwrap());
        let actual_crc = crc32_bytes(&raw[..payload_len]);
        if expected_crc != actual_crc {
            return Err(WordstrataError::ChecksumMismatch {
                context: "flat_prefix_directory".into(),
                expected: format!("{expected_crc:08x}"),
                actual: format!("{actual_crc:08x}"),
            });
        }
        let stride = u32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize;
        let count = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
        let mut cursor = 12usize;
        let mut items = Vec::with_capacity(count);
        for _ in 0..count {
            if cursor + 6 > payload_len {
                return Err(WordstrataError::MalformedRecord("truncated entry header".into()));
            }
            let id = u32::from_le_bytes(raw[cursor..cursor + 4].try_into().unwrap());
            let tlen = u16::from_le_bytes(raw[cursor + 4..cursor + 6].try_into().unwrap()) as usize;
            cursor += 6;
            if cursor + tlen > payload_len {
                return Err(WordstrataError::MalformedRecord("truncated term string".into()));
            }
            let s = String::from_utf8(raw[cursor..cursor + tlen].to_vec())
                .map_err(|_| WordstrataError::MalformedRecord("invalid utf8 in flat trie".into()))?;
            cursor += tlen;
            items.push((s, CanonicalLexemeId(id)));
        }
        Ok(Self::build(&items, stride))
    }
}
