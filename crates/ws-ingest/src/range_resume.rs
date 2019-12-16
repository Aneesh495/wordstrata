//! Byte-range HTTP checkpoint planner & multi-segment SHA verifier for large shards.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Single planned byte-range segment of a remote gzip shard.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ByteRangeSegment {
    pub index: usize,
    pub start_byte: u64,
    pub end_byte_inclusive: u64,
    pub completed: bool,
    pub etag_verified: Option<String>,
    pub segment_sha256: Option<String>,
}

/// Stateful download-resume manifest verifying ETag consistency across paused transfers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RangeResumeManifest {
    pub uri: String,
    pub total_length_bytes: u64,
    pub chunk_size_bytes: u64,
    pub etag: Option<String>,
    pub segments: Vec<ByteRangeSegment>,
}

impl RangeResumeManifest {
    pub fn plan(
        uri: &str,
        total_length_bytes: u64,
        chunk_size_bytes: u64,
        etag: Option<String>,
    ) -> Self {
        let cs = chunk_size_bytes.max(1024);
        let mut segments = Vec::new();
        let mut start = 0u64;
        let mut idx = 0usize;
        while start < total_length_bytes {
            let end = (start + cs - 1).min(total_length_bytes - 1);
            segments.push(ByteRangeSegment {
                index: idx,
                start_byte: start,
                end_byte_inclusive: end,
                completed: false,
                etag_verified: None,
                segment_sha256: None,
            });
            start = end + 1;
            idx += 1;
        }
        Self {
            uri: uri.to_string(),
            total_length_bytes,
            chunk_size_bytes: cs,
            etag,
            segments,
        }
    }

    /// Formats HTTP `Range: bytes=start-end` header for segment `idx`.
    pub fn range_header(&self, idx: usize) -> Option<String> {
        self.segments
            .get(idx)
            .map(|s| format!("bytes={}-{}", s.start_byte, s.end_byte_inclusive))
    }

    /// Marks segment completed after hashing its exact byte slice and verifying ETag match.
    pub fn record_segment_bytes(
        &mut self,
        idx: usize,
        bytes: &[u8],
        response_etag: Option<&str>,
    ) -> Result<(), String> {
        if let (Some(expected), Some(actual)) = (self.etag.as_deref(), response_etag) {
            if expected != actual {
                return Err(format!(
                    "ETag mismatch on segment {idx}: expected {expected}, got {actual}"
                ));
            }
        }
        let seg = self
            .segments
            .get_mut(idx)
            .ok_or_else(|| format!("unknown segment index {idx}"))?;
        let expected_len = (seg.end_byte_inclusive - seg.start_byte + 1) as usize;
        if bytes.len() != expected_len {
            return Err(format!(
                "byte length mismatch on segment {idx}: expected {expected_len}, got {}",
                bytes.len()
            ));
        }
        let mut hasher = Sha256::new();
        hasher.update(bytes);
        seg.segment_sha256 = Some(format!("{:x}", hasher.finalize()));
        seg.etag_verified = response_etag.map(str::to_string);
        seg.completed = true;
        Ok(())
    }

    /// Returns indices of remaining incomplete byte ranges (0 allocation cost beyond vector).
    pub fn pending_indices(&self) -> Vec<usize> {
        self.segments
            .iter()
            .filter(|s| !s.completed)
            .map(|s| s.index)
            .collect()
    }

    pub fn completion_ratio(&self) -> f64 {
        if self.segments.is_empty() {
            return 1.0;
        }
        let done = self.segments.iter().filter(|s| s.completed).count();
        (done as f64) / (self.segments.len() as f64)
    }
}
