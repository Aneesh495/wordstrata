use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;
use ws_core::{
    sha256_bytes, sha256_hex, BinaryEnvelopeHeader, CorpusId, DenominatorRow, Result,
    WordstrataError, ENVELOPE_HEADER_LEN,
};
use ws_ingest::ShardIngestionStats;

pub const WSIX_MAGIC: [u8; 8] = *b"WSIX0001";
pub const WSIX_VERSION: u32 = 1;

/// Annual aggregated token and volume mass per `LexicalCategory`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CategoryYearMass {
    pub match_count: u64,
    pub volume_count: u64,
    pub active_lexemes: u64,
}

/// Top ranked term entry used for Zipf rank-frequency diagnostics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZipfRankEntry {
    pub rank: usize,
    pub lexeme_id: u32,
    pub canonical: String,
    pub category: String,
    pub total_match_count: u64,
    pub total_volume_count: u64,
}

/// Immutable corpus index header linking partitions, denominators, shards, and lexicon hash.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorpusIndexMeta {
    pub format_version: u32,
    pub corpus_id: CorpusId,
    pub persistent_version: String,
    pub license: String,
    pub lexicon_sha256: String,
    pub build_id: String,
    pub min_year: i16,
    pub max_year: i16,
    pub ingested_orders: BTreeSet<u8>,
    pub order_partition_complete: BTreeMap<u8, bool>,
    pub shard_stats: Vec<ShardIngestionStats>,
    pub denominators: BTreeMap<i16, DenominatorRow>,
    pub extra_probe_ids: BTreeMap<String, u32>,
    pub category_annual_mass: BTreeMap<String, BTreeMap<i16, CategoryYearMass>>,
    pub zipf_top_terms: Vec<ZipfRankEntry>,
    pub total_distinct_series: u64,
    pub total_observations: u64,
}

impl CorpusIndexMeta {
    pub fn save_wsi(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let json_bytes = serde_json::to_vec(self)
            .map_err(|e| WordstrataError::MalformedRecord(format!("serialize wsi: {e}")))?;
        let compressed = zstd::stream::encode_all(json_bytes.as_slice(), 6)
            .map_err(|e| WordstrataError::MalformedRecord(format!("zstd compress wsi: {e}")))?;
        let hdr = BinaryEnvelopeHeader {
            magic: WSIX_MAGIC,
            version: WSIX_VERSION,
            flags: 1,
            payload_sha256: sha256_bytes(&compressed),
        };
        let tmp = path.with_extension("wsi.tmp");
        {
            let mut f = File::create(&tmp)?;
            f.write_all(&hdr.encode())?;
            f.write_all(&compressed)?;
            f.sync_all()?;
        }
        fs::rename(tmp, path)?;
        Ok(())
    }

    pub fn load_wsi(path: &Path) -> Result<Self> {
        let mut bytes = Vec::new();
        File::open(path)?.read_to_end(&mut bytes)?;
        let hdr = BinaryEnvelopeHeader::decode_and_verify(
            &bytes,
            &WSIX_MAGIC,
            WSIX_VERSION,
            &path.display().to_string(),
        )?;
        let payload = &bytes[ENVELOPE_HEADER_LEN..];
        let actual_sha = sha256_bytes(payload);
        if actual_sha != hdr.payload_sha256 {
            return Err(WordstrataError::ChecksumMismatch {
                context: format!("{} payload sha256", path.display()),
                expected: sha256_hex(&hdr.payload_sha256),
                actual: sha256_hex(&actual_sha),
            });
        }
        let decompressed = zstd::stream::decode_all(payload)
            .map_err(|e| WordstrataError::MalformedRecord(format!("zstd decompress wsi: {e}")))?;
        serde_json::from_slice(&decompressed)
            .map_err(|e| WordstrataError::MalformedRecord(format!("decode wsi json: {e}")))
    }
}
