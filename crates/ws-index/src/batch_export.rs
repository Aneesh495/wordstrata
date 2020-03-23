//! Streaming batch dataset exporter and exhaustive partition-level integrity verifier.

use crate::corpus_meta::{CorpusIndexMeta, WSIX_MAGIC};
use crate::engine::{SeriesQueryRequest, WordstrataEngine};
use crate::partition_compact::{audit_partition_shard, PartitionAuditReport};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use ws_core::{
    sha256_bytes, sha256_hex, CorpusId, ObservationStatus, QueryView, Result, WordstrataError,
};

/// Output tabular format for multi-term streaming export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BatchExportFormat {
    Csv,
    Tsv,
    Jsonl,
}

/// Summary report emitted after streaming a multi-term panel export.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchExportManifest {
    pub out_path: String,
    pub format: BatchExportFormat,
    pub terms_exported: usize,
    pub corpora_exported: usize,
    pub total_rows: usize,
    pub observed_rows: usize,
    pub censored_rows: usize,
    pub unavailable_rows: usize,
    pub measurable_zero_rows: usize,
    pub payload_sha256: String,
}

/// Integrity audit summary across one indexed corpus directory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorpusVerificationReport {
    pub corpus_id: String,
    pub directory: String,
    pub meta_present: bool,
    pub meta_magic_ok: bool,
    pub partitions_checked: usize,
    pub partitions_strictly_sorted: usize,
    pub total_series: usize,
    pub total_points: usize,
    pub duplicate_key_count: usize,
    pub sample_partitions: Vec<PartitionAuditReport>,
}

/// Global audit summary across all corpus directories inside an index root.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexVerificationSummary {
    pub index_dir: String,
    pub lexicon_present: bool,
    pub corpora_verified: Vec<CorpusVerificationReport>,
    pub all_clean: bool,
}

fn format_status_fields(status: &ObservationStatus) -> (&'static str, String, String, String) {
    match status {
        ObservationStatus::Observed {
            match_count,
            volume_count,
            ppm,
            doc_rate_ppm,
        } => (
            "observed",
            match_count.to_string(),
            volume_count.to_string(),
            format!(
                "{ppm:.6},{}",
                doc_rate_ppm.map(|v| format!("{v:.6}")).unwrap_or_default()
            ),
        ),
        ObservationStatus::CensoredBelowThreshold {
            upper_bound_corpus_total,
            upper_bound_ppm,
        } => (
            "censored_below_threshold",
            upper_bound_corpus_total.to_string(),
            String::new(),
            format!(
                "{},",
                upper_bound_ppm.map(|v| format!("{v:.6}")).unwrap_or_default()
            ),
        ),
        ObservationStatus::Unavailable { .. } => {
            ("unavailable", String::new(), String::new(), ",".to_string())
        }
        ObservationStatus::MeasurableZero {
            total_tokens,
            total_docs,
        } => (
            "measurable_zero",
            total_tokens.to_string(),
            total_docs.to_string(),
            "0.000000,0.000000".to_string(),
        ),
    }
}

/// Streams a multi-term panel across specified corpora and years into CSV, TSV, or JSONL
/// without retaining the full matrix in memory, recording exact SHA-256 checksums.
pub fn stream_batch_export(
    engine: &WordstrataEngine,
    terms: &[String],
    corpora: &[CorpusId],
    view: QueryView,
    start_year: i16,
    end_year: i16,
    format: BatchExportFormat,
    out_path: &Path,
) -> Result<BatchExportManifest> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let file = File::create(out_path)?;
    let mut writer = BufWriter::new(file);
    let mut payload_acc = Vec::<u8>::new();

    if matches!(format, BatchExportFormat::Csv | BatchExportFormat::Tsv) {
        let sep = if matches!(format, BatchExportFormat::Csv) {
            ','
        } else {
            '\t'
        };
        let header = format!(
            "term{sep}canonical_term{sep}corpus{sep}view{sep}year{sep}status{sep}count_or_bound{sep}volumes{sep}ppm_or_bound{sep}doc_rate_ppm\n"
        );
        writer.write_all(header.as_bytes())?;
        payload_acc.extend_from_slice(header.as_bytes());
    }

    let mut total_rows = 0usize;
    let mut observed_rows = 0usize;
    let mut censored_rows = 0usize;
    let mut unavailable_rows = 0usize;
    let mut measurable_zero_rows = 0usize;

    for term in terms {
        for &corpus in corpora {
            let resp = engine.query_series(&SeriesQueryRequest {
                term: term.clone(),
                corpus,
                view,
                start_year,
                end_year,
            })?;
            for row in &resp.series {
                total_rows += 1;
                match row.status {
                    ObservationStatus::Observed { .. } => observed_rows += 1,
                    ObservationStatus::CensoredBelowThreshold { .. } => censored_rows += 1,
                    ObservationStatus::Unavailable { .. } => unavailable_rows += 1,
                    ObservationStatus::MeasurableZero { .. } => measurable_zero_rows += 1,
                }
                let line = match format {
                    BatchExportFormat::Jsonl => {
                        let rec = serde_json::json!({
                            "term": term,
                            "canonical_term": resp.canonical_term,
                            "corpus": corpus.as_str(),
                            "view": view.to_string(),
                            "year": row.year,
                            "observation": row.status,
                        });
                        format!("{rec}\n")
                    }
                    BatchExportFormat::Csv | BatchExportFormat::Tsv => {
                        let sep = if matches!(format, BatchExportFormat::Csv) {
                            ','
                        } else {
                            '\t'
                        };
                        let (st_label, c1, c2, ppm_pair) = format_status_fields(&row.status);
                        let mut parts = ppm_pair.splitn(2, ',');
                        let p1 = parts.next().unwrap_or("");
                        let p2 = parts.next().unwrap_or("");
                        let safe_term = term.replace(sep, " ");
                        let safe_canon = resp.canonical_term.replace(sep, " ");
                        format!(
                            "{safe_term}{sep}{safe_canon}{sep}{}{sep}{}{sep}{}{sep}{st_label}{sep}{c1}{sep}{c2}{sep}{p1}{sep}{p2}\n",
                            corpus.as_str(),
                            view,
                            row.year
                        )
                    }
                };
                writer.write_all(line.as_bytes())?;
                payload_acc.extend_from_slice(line.as_bytes());
            }
        }
    }
    writer.flush()?;

    let payload_sha256 = sha256_hex(&sha256_bytes(&payload_acc));
    Ok(BatchExportManifest {
        out_path: out_path.display().to_string(),
        format,
        terms_exported: terms.len(),
        corpora_exported: corpora.len(),
        total_rows,
        observed_rows,
        censored_rows,
        unavailable_rows,
        measurable_zero_rows,
        payload_sha256,
    })
}

/// Audits all indexed corpora and `.wsp` partition shards below `index_dir`.
pub fn verify_all_corpus_partitions(index_dir: &Path) -> Result<IndexVerificationSummary> {
    if !index_dir.exists() {
        return Err(WordstrataError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("index directory missing: {}", index_dir.display()),
        )));
    }
    let lexicon_present = index_dir.join("lexicon.wslx").exists();
    let mut corpora_verified = Vec::new();
    let mut all_clean = lexicon_present;

    let mut entries: Vec<_> = fs::read_dir(index_dir)?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().is_dir())
        .collect();
    entries.sort_by_key(|e| e.file_name());

    for dir_ent in entries {
        let dir_path = dir_ent.path();
        let corpus_name = dir_ent.file_name().to_string_lossy().to_string();
        if CorpusId::parse(&corpus_name).is_err() {
            continue;
        }
        let meta_path = dir_path.join("corpus.wsi");
        let meta_present = meta_path.exists();
        let mut meta_magic_ok = false;
        if meta_present {
            let bytes = fs::read(&meta_path)?;
            if bytes.len() >= 8 && bytes[..8] == WSIX_MAGIC {
                if let Ok(_meta) = CorpusIndexMeta::load_wsi(&meta_path) {
                    meta_magic_ok = true;
                }
            }
        }

        let mut partitions = Vec::new();
        let part_dir = if dir_path.join("partitions").exists() {
            dir_path.join("partitions")
        } else {
            dir_path.clone()
        };
        let mut p_files: Vec<_> = fs::read_dir(&part_dir)?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("wsp"))
            .collect();
        p_files.sort();
        for p_path in p_files {
            let (rep, _bloom) = audit_partition_shard(&p_path)?;
            partitions.push(rep);
        }

        let partitions_checked = partitions.len();
        let partitions_strictly_sorted = partitions.iter().filter(|r| r.strictly_sorted).count();
        let total_series: usize = partitions.iter().map(|r| r.entry_count).sum();
        let total_points: usize = partitions.iter().map(|r| r.total_points).sum();
        let duplicate_key_count: usize = partitions.iter().map(|r| r.duplicate_keys).sum();

        if !meta_present || !meta_magic_ok || partitions_strictly_sorted != partitions_checked || duplicate_key_count > 0 {
            all_clean = false;
        }
        let sample_partitions = partitions.into_iter().take(4).collect();
        corpora_verified.push(CorpusVerificationReport {
            corpus_id: corpus_name,
            directory: dir_path.display().to_string(),
            meta_present,
            meta_magic_ok,
            partitions_checked,
            partitions_strictly_sorted,
            total_series,
            total_points,
            duplicate_key_count,
            sample_partitions,
        });
    }

    if corpora_verified.is_empty() {
        all_clean = false;
    }

    Ok(IndexVerificationSummary {
        index_dir: index_dir.display().to_string(),
        lexicon_present,
        corpora_verified,
        all_clean,
    })
}
