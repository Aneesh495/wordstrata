//! Bloom membership filter & partition sort-invariant auditor for `.wsp` shards.

use crate::codec::{read_partition_entries, SeriesPoint};
use serde::{Deserialize, Serialize};
use std::path::Path;
use ws_core::{crc32_bytes, Result, WordstrataError};

pub const BLOOM_BYTES: usize = 512; // 4096 bits per partition shard

/// Compact Kirsch-Mitzenmacher double-hashed 4096-bit Bloom filter for lexeme IDs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartitionBloomFilter {
    bits: Vec<u8>,
    k_hashes: u8,
    inserted: usize,
}

/// Structural integrity summary for a partition shard.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartitionAuditReport {
    pub partition_path: String,
    pub entry_count: usize,
    pub total_points: usize,
    pub strictly_sorted: bool,
    pub duplicate_keys: usize,
    pub zero_point_series: usize,
    pub bloom_fill_ratio: f64,
}

impl PartitionBloomFilter {
    pub fn with_default_size() -> Self {
        Self {
            bits: vec![0u8; BLOOM_BYTES],
            k_hashes: 4,
            inserted: 0,
        }
    }

    fn hash_pair(lexeme_id: u32, pos_code: u8, case_exact: u8) -> (u64, u64) {
        let mut h1 = 0xcbf29ce484222325u64;
        for &b in &lexeme_id.to_le_bytes() {
            h1 ^= b as u64;
            h1 = h1.wrapping_mul(0x100000001b3);
        }
        h1 ^= pos_code as u64;
        h1 = h1.wrapping_mul(0x100000001b3);
        h1 ^= case_exact as u64;
        h1 = h1.wrapping_mul(0x100000001b3);

        let h2 = h1.rotate_left(29).wrapping_mul(0x9e3779b97f4a7c15) | 1;
        (h1, h2)
    }

    pub fn insert(&mut self, lexeme_id: u32, pos_code: u8, case_exact: u8) {
        let total_bits = (self.bits.len() * 8) as u64;
        let (h1, h2) = Self::hash_pair(lexeme_id, pos_code, case_exact);
        for i in 0..(self.k_hashes as u64) {
            let bit = h1.wrapping_add(i.wrapping_mul(h2)) % total_bits;
            self.bits[(bit / 8) as usize] |= 1u8 << (bit % 8);
        }
        self.inserted += 1;
    }

    pub fn may_contain(&self, lexeme_id: u32, pos_code: u8, case_exact: u8) -> bool {
        let total_bits = (self.bits.len() * 8) as u64;
        let (h1, h2) = Self::hash_pair(lexeme_id, pos_code, case_exact);
        for i in 0..(self.k_hashes as u64) {
            let bit = h1.wrapping_add(i.wrapping_mul(h2)) % total_bits;
            if (self.bits[(bit / 8) as usize] & (1u8 << (bit % 8))) == 0 {
                return false;
            }
        }
        true
    }

    pub fn fill_ratio(&self) -> f64 {
        let set_bits: usize = self.bits.iter().map(|b| b.count_ones() as usize).sum();
        (set_bits as f64) / ((self.bits.len() * 8) as f64)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + self.bits.len() + 4);
        out.extend_from_slice(b"WSBF");
        out.push(self.k_hashes);
        out.extend_from_slice(&(self.inserted as u32).to_le_bytes());
        out.extend_from_slice(&(self.bits.len() as u16).to_le_bytes());
        out.extend_from_slice(&self.bits);
        let crc = crc32_bytes(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self> {
        if raw.len() < 15 || &raw[0..4] != b"WSBF" {
            return Err(WordstrataError::MalformedRecord(
                "invalid bloom filter header".into(),
            ));
        }
        let pay_len = raw.len() - 4;
        let expected = u32::from_le_bytes(raw[pay_len..].try_into().unwrap());
        let actual = crc32_bytes(&raw[..pay_len]);
        if expected != actual {
            return Err(WordstrataError::ChecksumMismatch {
                context: "partition_bloom_filter".into(),
                expected: format!("{expected:08x}"),
                actual: format!("{actual:08x}"),
            });
        }
        let k_hashes = raw[4];
        let inserted = u32::from_le_bytes(raw[5..9].try_into().unwrap()) as usize;
        let blen = u16::from_le_bytes(raw[9..11].try_into().unwrap()) as usize;
        if 11 + blen != pay_len {
            return Err(WordstrataError::MalformedRecord(
                "bloom length mismatch".into(),
            ));
        }
        Ok(Self {
            bits: raw[11..11 + blen].to_vec(),
            k_hashes,
            inserted,
        })
    }
}

/// Audits sort order, duplicate keys, empty series, and constructs a Bloom summary for a `.wsp` file.
pub fn audit_partition_shard(path: &Path) -> Result<(PartitionAuditReport, PartitionBloomFilter)> {
    let (_version, entries_map) = read_partition_entries(path)?;
    let mut bloom = PartitionBloomFilter::with_default_size();
    let mut sorted_ok = true;
    let mut dupes = 0usize;
    let mut zeros = 0usize;
    let mut total_pts = 0usize;

    let mut prev_key: Option<(u32, u8, u8)> = None;
    for (&key, pts) in &entries_map {
        if let Some(pk) = prev_key {
            if key < pk {
                sorted_ok = false;
            } else if key == pk {
                dupes += 1;
            }
        }
        prev_key = Some(key);
        let pts_slice: &[SeriesPoint] = pts;
        total_pts += pts_slice.len();
        if pts_slice.is_empty() {
            zeros += 1;
        }
        bloom.insert(key.0, key.1, key.2);
    }

    let rep = PartitionAuditReport {
        partition_path: path.display().to_string(),
        entry_count: entries_map.len(),
        total_points: total_pts,
        strictly_sorted: sorted_ok && dupes == 0,
        duplicate_keys: dupes,
        zero_point_series: zeros,
        bloom_fill_ratio: bloom.fill_ratio(),
    };
    Ok((rep, bloom))
}
