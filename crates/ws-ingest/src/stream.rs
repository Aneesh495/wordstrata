use crate::merge::{RunMerger, SpillRecord};
use crate::ngram_v3::{encode_pos_code, parse_v3_line, V3ParseMetrics};
use flate2::read::MultiGzDecoder;
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::PathBuf;
use std::time::Duration;
use ws_core::{Result, WordstrataError};
use ws_lexicon::LexiconSnapshot;

/// Configuration governing bounded streaming, chunk hashing, retries, and spill limits.
#[derive(Debug, Clone)]
pub struct StreamSourceConfig {
    pub chunk_hash_size_bytes: usize,
    pub max_retries: usize,
    pub request_timeout_secs: u64,
    pub keep_case_exact_variants: bool,
}

impl Default for StreamSourceConfig {
    fn default() -> Self {
        Self {
            chunk_hash_size_bytes: 4 * 1024 * 1024, // 4 MiB hashed chunks
            max_retries: 3,
            request_timeout_secs: 180,
            keep_case_exact_variants: true,
        }
    }
}

/// SHA-256 record for each compressed stream chunk processed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkHashRecord {
    pub chunk_index: usize,
    pub byte_offset: u64,
    pub byte_len: usize,
    pub sha256_hex: String,
}

/// Persistent resume checkpoint written per completed shard.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AcquisitionCheckpoint {
    pub corpus_id: String,
    pub completed_shards: BTreeSet<String>,
    pub stats_by_shard: Vec<ShardIngestionStats>,
}

/// Complete provenance and line-level statistics for one streamed gzip shard.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardIngestionStats {
    pub source_uri: String,
    pub http_etag: Option<String>,
    pub http_content_length: Option<u64>,
    pub gzip_restart_strategy: String,
    pub compressed_bytes_read: u64,
    pub compressed_sha256_hex: String,
    pub chunk_hashes: Vec<ChunkHashRecord>,
    pub parse_metrics: V3ParseMetrics,
    pub matched_lexicon_rows: u64,
    pub skipped_unmatched_rows: u64,
    pub records_spilled: u64,
}

/// Hashing `Read` wrapper that computes full-stream SHA-256 and fixed-size chunk hashes
/// inline as bytes flow into `MultiGzDecoder`, requiring zero extra disk buffering.
struct HashingReader<R: Read> {
    inner: R,
    full_hasher: Sha256,
    chunk_hasher: Sha256,
    chunk_size: usize,
    chunk_start_offset: u64,
    chunk_cur_len: usize,
    total_bytes: u64,
    chunks: Vec<ChunkHashRecord>,
}

impl<R: Read> HashingReader<R> {
    fn new(inner: R, chunk_size: usize) -> Self {
        Self {
            inner,
            full_hasher: Sha256::new(),
            chunk_hasher: Sha256::new(),
            chunk_size: chunk_size.max(4096),
            chunk_start_offset: 0,
            chunk_cur_len: 0,
            total_bytes: 0,
            chunks: Vec::new(),
        }
    }

    fn flush_chunk(&mut self) {
        if self.chunk_cur_len == 0 {
            return;
        }
        let hasher = std::mem::replace(&mut self.chunk_hasher, Sha256::new());
        let digest = hasher.finalize();
        let mut hex = String::with_capacity(64);
        for b in digest {
            use std::fmt::Write;
            let _ = write!(&mut hex, "{:02x}", b);
        }
        self.chunks.push(ChunkHashRecord {
            chunk_index: self.chunks.len(),
            byte_offset: self.chunk_start_offset,
            byte_len: self.chunk_cur_len,
            sha256_hex: hex,
        });
        self.chunk_start_offset = self.total_bytes;
        self.chunk_cur_len = 0;
    }

    fn finish_hashes(mut self) -> (u64, String, Vec<ChunkHashRecord>) {
        self.flush_chunk();
        let digest = self.full_hasher.finalize();
        let mut hex = String::with_capacity(64);
        for b in digest {
            use std::fmt::Write;
            let _ = write!(&mut hex, "{:02x}", b);
        }
        (self.total_bytes, hex, self.chunks)
    }
}

impl<R: Read> Read for HashingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        if n > 0 {
            let slice = &buf[..n];
            self.full_hasher.update(slice);
            self.total_bytes += n as u64;
            let mut off = 0;
            while off < n {
                let take = (self.chunk_size - self.chunk_cur_len).min(n - off);
                self.chunk_hasher.update(&slice[off..off + take]);
                self.chunk_cur_len += take;
                off += take;
                if self.chunk_cur_len >= self.chunk_size {
                    self.flush_chunk();
                }
            }
        }
        Ok(n)
    }
}

/// Builds a blocking `reqwest::Client` honoring `SSL_CERT_FILE` / `CURL_CA_BUNDLE`
/// when operating behind a TLS-inspecting proxy, falling back cleanly to webpki roots.
pub fn build_http_client(timeout_secs: u64) -> Result<Client> {
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(
        reqwest::header::ACCEPT,
        reqwest::header::HeaderValue::from_static("*/*"),
    );
    let mut builder = Client::builder()
        .timeout(Duration::from_secs(timeout_secs))
        .default_headers(headers)
        .user_agent("curl/8.7.1");
    for env_key in ["SSL_CERT_FILE", "CURL_CA_BUNDLE", "REQUESTS_CA_BUNDLE"] {
        if let Ok(path) = std::env::var(env_key) {
            if let Ok(pem) = std::fs::read(&path) {
                if let Ok(certs) = reqwest::Certificate::from_pem_bundle(&pem) {
                    for cert in certs {
                        builder = builder.add_root_certificate(cert);
                    }
                    break;
                } else if let Ok(cert) = reqwest::Certificate::from_pem(&pem) {
                    builder = builder.add_root_certificate(cert);
                    break;
                }
            }
        }
    }
    builder
        .build()
        .map_err(|e| WordstrataError::MalformedRecord(format!("http client build: {e}")))
}

/// Fetches a small manifest/archive/denominator URL with retry and returns raw bytes + SHA-256.
pub fn fetch_url_bytes_verified(url: &str, timeout_secs: u64, retries: usize) -> Result<(Vec<u8>, String)> {
    let client = build_http_client(timeout_secs)?;

    let mut last_err = String::new();
    for attempt in 0..=retries {
        match client.get(url).send() {
            Ok(resp) => {
                if resp.status().is_success() {
                    let bytes = resp
                        .bytes()
                        .map_err(|e| WordstrataError::MalformedRecord(format!("read body: {e}")))?
                        .to_vec();
                    let sha = ws_core::sha256_hex(&bytes);
                    return Ok((bytes, sha));
                }
                last_err = format!("HTTP {}", resp.status());
            }
            Err(e) => {
                last_err = e.to_string();
            }
        }
        if attempt < retries {
            std::thread::sleep(Duration::from_millis(500 * (1 << attempt)));
        }
    }
    Err(WordstrataError::MalformedRecord(format!(
        "failed to fetch {url} after {} attempts: {last_err}",
        retries + 1
    )))
}

/// Streams a local file or HTTP/HTTPS `.gz` shard through `MultiGzDecoder` in bounded memory,
/// matching normalized terms against `lexicon` (plus optional `extra_probe_terms` such as OCR
/// artifacts like `beft` and out-of-lexicon negative controls) and pushing records into `merger`.
pub fn stream_gzip_shard(
    source_uri: &str,
    lexicon: &LexiconSnapshot,
    extra_probe_ids: &std::collections::BTreeMap<String, u32>,
    merger: &mut RunMerger,
    cfg: &StreamSourceConfig,
) -> Result<ShardIngestionStats> {
    if source_uri.starts_with("http://") || source_uri.starts_with("https://") {
        let client = build_http_client(cfg.request_timeout_secs)?;

        let mut last_err = String::new();
        for attempt in 0..=cfg.max_retries {
            match client.get(source_uri).send() {
                Ok(resp) if resp.status().is_success() => {
                    let etag = resp
                        .headers()
                        .get("etag")
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_string);
                    let content_len = resp.content_length();
                    return consume_gzip_reader(
                        resp,
                        source_uri,
                        etag,
                        content_len,
                        "shard_restart_on_http_drop_with_chunk_sha256",
                        lexicon,
                        extra_probe_ids,
                        merger,
                        cfg,
                    );
                }
                Ok(resp) => last_err = format!("HTTP {}", resp.status()),
                Err(e) => last_err = e.to_string(),
            }
            if attempt < cfg.max_retries {
                std::thread::sleep(Duration::from_millis(800 * (1 << attempt)));
            }
        }
        Err(WordstrataError::MalformedRecord(format!(
            "stream failed for {source_uri}: {last_err}"
        )))
    } else {
        let path = PathBuf::from(source_uri);
        let meta = std::fs::metadata(&path)?;
        let file = File::open(&path)?;
        consume_gzip_reader(
            file,
            source_uri,
            None,
            Some(meta.len()),
            "local_file_multi_member_gzip_stream",
            lexicon,
            extra_probe_ids,
            merger,
            cfg,
        )
    }
}

fn consume_gzip_reader<R: Read>(
    reader: R,
    source_uri: &str,
    http_etag: Option<String>,
    http_content_length: Option<u64>,
    restart_strategy: &str,
    lexicon: &LexiconSnapshot,
    extra_probe_ids: &std::collections::BTreeMap<String, u32>,
    merger: &mut RunMerger,
    cfg: &StreamSourceConfig,
) -> Result<ShardIngestionStats> {
    let mut hashing = HashingReader::new(reader, cfg.chunk_hash_size_bytes);
    let mut parse_metrics = V3ParseMetrics::default();
    let mut matched_lexicon_rows = 0u64;
    let mut skipped_unmatched_rows = 0u64;
    let mut records_spilled = 0u64;

    {
        let gz = MultiGzDecoder::new(&mut hashing);
        let mut buf_reader = BufReader::with_capacity(256 * 1024, gz);
        let mut line = String::with_capacity(4096);

        loop {
            line.clear();
            let n = buf_reader.read_line(&mut line)?;
            if n == 0 {
                break;
            }
            let Ok(row) = parse_v3_line(&line, &mut parse_metrics) else {
                continue;
            };

            let lex_id = lexicon
                .trie
                .get_exact(&row.norm.canonical_folded)
                .or_else(|| {
                    if row.norm.canonical_hyphen_space != row.norm.canonical_folded {
                        lexicon.trie.get_exact(&row.norm.canonical_hyphen_space)
                    } else {
                        None
                    }
                })
                .map(|id| id.0)
                .or_else(|| extra_probe_ids.get(&row.norm.canonical_folded).copied());

            let Some(lexeme_id) = lex_id else {
                skipped_unmatched_rows += 1;
                continue;
            };

            matched_lexicon_rows += 1;
            let pos_code = encode_pos_code(row.norm.pos_tag);
            let is_exact_case = row.norm.canonical_case_preserved == row.norm.canonical_folded;

            for pt in row.points {
                merger.push(SpillRecord {
                    lexeme_id,
                    pos_code,
                    case_exact: 0, // case-folded bucket
                    year: pt.year,
                    match_count: pt.match_count,
                    volume_count: pt.volume_count,
                    raw_surface_id: row.norm.raw_id.0,
                })?;
                records_spilled += 1;

                // Preserve strict lowercase surface separately from capitalized/mixed variants
                if cfg.keep_case_exact_variants && pos_code == 0 && is_exact_case {
                    merger.push(SpillRecord {
                        lexeme_id,
                        pos_code: 0,
                        case_exact: 1,
                        year: pt.year,
                        match_count: pt.match_count,
                        volume_count: pt.volume_count,
                        raw_surface_id: row.norm.raw_id.0,
                    })?;
                    records_spilled += 1;
                }
            }
        }
    }

    let (compressed_bytes_read, compressed_sha256_hex, chunk_hashes) = hashing.finish_hashes();
    Ok(ShardIngestionStats {
        source_uri: source_uri.to_string(),
        http_etag,
        http_content_length,
        gzip_restart_strategy: restart_strategy.to_string(),
        compressed_bytes_read,
        compressed_sha256_hex,
        chunk_hashes,
        parse_metrics,
        matched_lexicon_rows,
        skipped_unmatched_rows,
        records_spilled,
    })
}
