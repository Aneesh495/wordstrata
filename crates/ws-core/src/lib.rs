//! Core domain types, Unicode/orthographic normalization, unit invariants,
//! binary framing, and observability algebra for Wordstrata.

pub mod calendar_spans;
pub mod canonical_families;
pub mod checksum;
pub mod cohort_matrix;
pub mod compression_bench;
pub mod corpus_algebra;
pub mod error;
pub mod event_catalog;
pub mod fixed_point_study;
pub mod morphology;
pub mod inversion_study;
pub mod neighbor_study;
pub mod orbit_study;
pub mod normalize;
pub mod observability;
pub mod ordinal_study;
pub mod occupancy_study;
pub mod period_study;
pub mod prefix_study;
pub mod ocr_confusables;
pub mod provenance;
pub mod query_dsl;
pub mod register_metrics;
pub mod statistical_tests;
pub mod stats_types;
pub mod telemetry;
pub mod token_rules;
pub mod types;
pub mod units;

pub use calendar_spans::{
    century_of, compute_decade_completeness, decade_of, extract_contiguous_observed_runs,
    ContiguousObservedRun, YearInterval,
};
pub use canonical_families::{
    cluster_lexeme_families, expand_compound_forms, resolve_irregular_or_classical_lemma,
    LemmaMapping,
};
pub use checksum::{
    crc32_bytes, fnv1a_64, sha256_bytes, sha256_hex, BinaryEnvelopeHeader, ENVELOPE_HEADER_LEN,
};
pub use cohort_matrix::{
    compute_ranked_overlap, compute_vocabulary_turnover, RankedOverlapReport,
    VocabularyTurnoverSummary,
};
pub use compression_bench::{
    decode_signed_delta_stream, decode_uleb128, encode_signed_delta_stream, encode_uleb128,
    zigzag_decode_u64, zigzag_encode_i64, VarintCompressionStats,
};
pub use corpus_algebra::{
    compare_calendar_rate_mix, compute_dunning_g2, find_overlapping_pairs, maximal_disjoint_corpus_subset,
    summarize_status_counts, wilson_ppm_interval, CalendarRateComparison, CalendarRateStratum, ContingencyComparison, ProportionInterval,
};
pub use error::{Result, WordstrataError};
pub use event_catalog::{all_print_events, match_events_near_year, HistoricalPrintEvent};
pub use morphology::{
    generate_regular_inflections, heuristic_orthographic_counterpart, medial_s_confusion_forms,
    SpellingRule,
};
pub use normalize::{
    classify_lexical_category, normalize_ngram, parse_ngram_pos, split_surface_tokens,
    NormalizationReport, NormalizationStep, ReversibleSurfaceMap, ScriptProfile,
};
pub use observability::{resolve_annual_series, resolve_observation_status, SeriesCoverageSummary};
pub use ocr_confusables::{
    generate_ocr_candidates, normalized_damerau_similarity, score_ocr_risk, ConfusableRule,
    OcrCandidate,
};
pub use provenance::{
    build_provenance_certificate, combine_add, combine_diff, combine_ratio, AlgebraicValue,
    QueryProvenanceCertificate,
};
pub use query_dsl::{parse_dsl_expr, view_for_dsl_term, BinaryOp, DslExpr, DslTermSpec};
pub use register_metrics::{compute_register_richness, hellinger_distance, RegisterRichnessProfile};
pub use statistical_tests::{
    average_ranks_with_ties, chi_square_sf, erfc_approx, fisher_exact_2x2,
    kolmogorov_smirnov_two_sample, kruskal_wallis_h, ln_gamma, mann_whitney_u,
    normal_two_sided_p, spearman_rank_correlation, FisherExactResult, KolmogorovSmirnovResult,
    KruskalWallisResult, MannWhitneyResult, SpearmanResult,
};
pub use stats_types::{
    audit_benford_first_digits, empirical_quantile, BenfordAuditResult, OnlineMoments,
};
pub use telemetry::{LatencyHistogram, LatencySnapshot, MemoryBudgetGuard, MemoryBudgetStatus, RingAuditLog};
pub use token_rules::{
    expand_historical_variants, is_standard_abbreviation, modernize_archaic_orthography,
    ArchaicNormalizationResult, ArchaicRule,
};
pub use types::{
    AnnualObservation, CanonicalLexemeId, CorpusDescriptor, CorpusId, DenominatorRow,
    LexicalCategory, ObservationStatus, PosTag, QueryView, RawSurfaceId, UnavailabilityReason,
    Year, CENSORING_FLOOR_V3, MAX_VALID_YEAR, MIN_VALID_YEAR,
};
pub use units::{
    censoring_upper_bound_ppm, compute_doc_rate_ppm, compute_ppm, ensure_disjoint_corpora,
    ensure_no_pos_double_count, parse_total_counts_text, volume_match_ratio,
};
