//! Versioned checksummed year-series binary index, delta-varint columnar codec,
//! schema migration, category aggregates, and budget-aware cached query engine.

pub mod builder;
pub mod codec;
pub mod corpus_meta;
pub mod engine;

pub use builder::{build_corpus_index_from_merger, build_corpus_index_from_raw};

pub use codec::{
    decode_year_series, encode_year_series, migrate_partition_v1_to_v2, read_partition_entries,
    write_partition_file, PartitionIndexEntry, SeriesPoint, SERIES_PARTITION_COUNT, WSSP_MAGIC,
    WSSP_VERSION_V1, WSSP_VERSION_V2,
};
pub use corpus_meta::{
    CategoryYearMass, CorpusIndexMeta, ZipfRankEntry, WSIX_MAGIC, WSIX_VERSION,
};
pub use engine::{
    BatchQueryRequest, BatchQueryResponse, MultiCorpusSeriesResult, QueryCostMetrics,
    SeriesQueryRequest, SeriesQueryResponse, WordstrataEngine,
};
