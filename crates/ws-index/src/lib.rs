//! Versioned checksummed year-series binary index, delta-varint columnar codec,
//! schema migration, category aggregates, and budget-aware cached query engine.

pub mod batch_export;
pub mod builder;
pub mod codec;
pub mod cohorts;
pub mod collocations;
pub mod composition_eval;
pub mod corpus_meta;
pub mod cross_corpus_stats;
pub mod engine;
pub mod era_matrix;
pub mod inflection_detail;
pub mod lexical_waves;
pub mod partition_compact;
pub mod pos_distribution;
pub mod quantile_sketch;
pub mod query_planner;
pub mod report_export;
pub mod scalar_ref;
pub mod smoothing;
pub mod time_series_ops;
pub mod wildcard;

pub use batch_export::{
    stream_batch_export, verify_all_corpus_partitions, BatchExportFormat, BatchExportManifest,
    CorpusVerificationReport, IndexVerificationSummary,
};
pub use builder::{build_corpus_index_from_merger, build_corpus_index_from_raw};
pub use codec::{
    decode_year_series, encode_year_series, migrate_partition_v1_to_v2, read_partition_entries,
    write_partition_file, PartitionIndexEntry, SeriesPoint, SERIES_PARTITION_COUNT, WSSP_MAGIC,
    WSSP_VERSION_V1, WSSP_VERSION_V2,
};
pub use cohorts::{analyze_persistence_survival, CohortSurvivalSummary, SurvivalStep};
pub use collocations::{extract_jsonl_collocations, CollocateScore, CollocationReport};
pub use composition_eval::{
    evaluate_dsl_expression, CompositeCellStatus, CompositeYearPoint, DslEvalResult,
};
pub use corpus_meta::{
    CategoryYearMass, CorpusIndexMeta, ZipfRankEntry, WSIX_MAGIC, WSIX_VERSION,
};
pub use cross_corpus_stats::{compare_cross_corpus_series, CrossCorpusAlignmentReport};
pub use engine::{
    BatchQueryRequest, BatchQueryResponse, MultiCorpusSeriesResult, QueryCostMetrics,
    SeriesQueryRequest, SeriesQueryResponse, WordstrataEngine,
};
pub use era_matrix::{summarize_series_by_era, EraBucket, EraMatrixReport};
pub use inflection_detail::{analyze_inflection_family, InflectionBreakdown, InflectionFormSummary};
pub use lexical_waves::{classify_lexical_wave, DiffusionArchetype, LexicalWaveReport};
pub use partition_compact::{
    audit_partition_shard, PartitionAuditReport, PartitionBloomFilter, BLOOM_BYTES,
};
pub use pos_distribution::{
    analyze_pos_distribution, DecadePosBreakdown, PosDistributionReport,
};
pub use query_planner::{
    build_query_execution_plan, execute_planned_batch, PlannedBatchResult, QueryExecutionPlan,
};
pub use quantile_sketch::StreamingTDigest;
pub use report_export::{format_era_latex_table, format_provenance_json_ld};
pub use scalar_ref::{assert_scalar_engine_equivalence, scalar_reference_query_series};
pub use smoothing::{analyze_gap_aware_smoothing, NativeTrendSummary, SmoothedSeriesPoint};
pub use time_series_ops::{
    double_exponential_smooth, era_lift_summary, moving_pearson_correlation,
    piecewise_bic_breakpoint, DoubleExpResult, EraLiftSummary, HoltPoint, MovingCorrPoint,
    PiecewiseBicBreak,
};
pub use wildcard::{
    query_wildcard_pattern, wildcard_matches, WildcardMatchRow, WildcardQueryResult,
};
