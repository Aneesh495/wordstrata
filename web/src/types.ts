export type CorpusId =
  | "eng-2020"
  | "eng-us-2020"
  | "eng-gb-2020"
  | "eng-fiction-2020"
  | "eng-1m-2009"
  | "us-inaugural"
  | "us-state-union"
  | "brown-1961"
  | "openalex-en";

export type LexicalCategory =
  | "common_word"
  | "proper_name"
  | "initialism"
  | "numeric"
  | "abbreviation"
  | "spelling_variant"
  | "archaic_form"
  | "compound"
  | "technical"
  | "multiword_expression"
  | "unobservable_sense"
  | "out_of_lexicon";

export type ObservationStatus =
  | {
      status: "observed";
      match_count: number;
      volume_count: number;
      ppm: number;
      doc_rate_ppm: number | null;
    }
  | {
      status: "censored_below_threshold";
      upper_bound_corpus_total: number;
      upper_bound_ppm: number | null;
    }
  | {
      status: "unavailable";
      reason: string;
    }
  | {
      status: "measurable_zero";
      total_tokens: number;
      total_docs: number;
    };

export interface AnnualObservation {
  year: number;
  corpus: CorpusId;
  view: unknown;
  status: ObservationStatus;
}

export interface SeriesCoverageSummary {
  start_year: number;
  end_year: number;
  total_years: number;
  observed_years: number;
  censored_years: number;
  unavailable_years: number;
  measurable_zero_years: number;
  total_match_count: number;
  total_volume_count: number;
  peak_year: number | null;
  peak_ppm: number | null;
  mean_observed_ppm: number | null;
}

export interface QueryCostMetrics {
  cache_hits: number;
  cache_misses: number;
  disk_bytes_read: number;
  elapsed_micros: number;
}

export interface SeriesQueryResponse {
  query: string;
  canonical_term: string;
  in_lexicon: boolean;
  lexeme_id: number | null;
  category: LexicalCategory;
  corpus: CorpusId;
  corpus_version: string;
  view: unknown;
  partition_complete: boolean;
  series: AnnualObservation[];
  summary: SeriesCoverageSummary;
  cost: QueryCostMetrics;
}

export interface MultiCorpusSeriesResult {
  term: string;
  results: SeriesQueryResponse[];
  overlapping_warning: string | null;
}

export interface CorpusInfo {
  corpus_id: CorpusId;
  persistent_version: string;
  license: string;
  min_year: number;
  max_year: number;
  ingested_orders: number[];
  order_partition_complete: Record<string, boolean>;
  total_distinct_series: number;
  total_observations: number;
}

export interface DenominatorRow {
  year: number;
  match_count: number;
  page_count: number;
  volume_count: number;
}

export interface LexiconSearchHit {
  term: string;
  edit_distance: number;
  category: LexicalCategory;
  word_count: number;
  poses: string[];
}

export interface VariantPair {
  us_form: string;
  gb_form: string;
  rule_family: string;
}

export interface ZipfRankEntry {
  rank: number;
  lexeme_id: number;
  canonical: string;
  category: string;
  total_match_count: number;
  total_volume_count: number;
}

export interface CategoryYearMass {
  match_count: number;
  volume_count: number;
  active_lexemes: number;
}

export interface HealthResponse {
  status: string;
  lexicon_entries: number;
  lexicon_sha256: string;
  corpora_count: number;
}

export type MetricMode = "ppm" | "raw_match" | "doc_rate_ppm" | "volume_count";

export interface CompositeYearPoint {
  year: number;
  status:
    | { kind: "value"; value: number }
    | { kind: "censored"; note: string }
    | { kind: "unavailable"; reason: string };
}

export interface DslEvalResult {
  expression: string;
  normalized_ast: string;
  default_corpus: CorpusId;
  start_year: number;
  end_year: number;
  observed_years: number;
  censored_years: number;
  unavailable_years: number;
  series: CompositeYearPoint[];
}

export interface WildcardMatchRow {
  term: string;
  total_match_count: number;
  total_volume_count: number;
  mean_observed_ppm: number | null;
  peak_ppm: number | null;
  peak_year: number | null;
  observed_years: number;
  share_of_matched_mass: number;
}

export interface WildcardQueryResult {
  pattern: string;
  corpus: CorpusId;
  start_year: number;
  end_year: number;
  candidates_scanned: number;
  total_matched_mass: number;
  matches: WildcardMatchRow[];
}

export interface InflectionFormSummary {
  form: string;
  total_match_count: number;
  total_volume_count: number;
  mean_observed_ppm: number | null;
  peak_year: number | null;
  peak_ppm: number | null;
  family_share: number;
  in_lexicon: boolean;
}

export interface InflectionBreakdown {
  base_term: string;
  corpus: CorpusId;
  start_year: number;
  end_year: number;
  combined_family_matches: number;
  forms: InflectionFormSummary[];
}

export interface BenfordAuditResult {
  total_counts_checked: number;
  observed_proportions: number[];
  expected_benford: number[];
  chi_square: number;
  mean_abs_deviation: number;
}

export interface CorpusAuditResponse {
  corpus: CorpusId;
  distinct_series: number;
  observations: number;
  benford_top_terms: BenfordAuditResult;
  denominator_years: number;
}
