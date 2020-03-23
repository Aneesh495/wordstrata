//! Bounded streaming acquisition, Google Books Ngram v3 line parsing,
//! external k-way spill merge, and original raw-text tokenization.

pub mod heavy_hitters;
pub mod merge;
pub mod ngram_v3;
pub mod ngram_validator;
pub mod quality_audit;
pub mod quality_extended;
pub mod range_resume;
pub mod rate_limiter;
pub mod stream;
pub mod text_metrics;
pub mod tokenizer;
pub mod v2_compat;
pub mod vintage_diff;

pub use heavy_hitters::{HeavyHitterEntry, MisraGriesSketch};
pub use merge::{ExternalSorterConfig, MergedSeriesEntry, RunMerger, SpillRecord};
pub use ngram_v3::{parse_v3_line, ParsedV3Row, V3ParseMetrics, V3YearPoint};
pub use ngram_validator::{NgramStreamValidator, ValidationSummary, ValidationViolationCounts};
pub use quality_audit::CorpusQualityAudit;
pub use quality_extended::{ShardIntegrityAccumulator, ShardIntegrityReport};
pub use range_resume::{ByteRangeSegment, RangeResumeManifest};
pub use rate_limiter::{RetryScheduleConfig, TokenBucketPacer};
pub use stream::{
    build_http_client, fetch_url_bytes_verified, stream_gzip_shard, AcquisitionCheckpoint,
    ChunkHashRecord, ShardIngestionStats, StreamSourceConfig,
};
pub use text_metrics::{profile_jsonl_stylometry_by_decade, EraStylometryStats};
pub use tokenizer::{
    ingest_raw_document_set, recount_deterministic_sample, tokenize_english_text,
    RawCorpusCounts, RawDocumentInput, RecountVerification, TokenizationStats,
};
pub use v2_compat::{parse_v1_line, parse_v2_line, VintageNgramRow, VintageParseMetrics};
pub use vintage_diff::{compare_corpus_vintages, VintageComparisonReport, VintageYearDelta};
