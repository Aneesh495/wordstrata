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

export interface CompareAlignment {
  term: string;
  corpus_a: CorpusId;
  corpus_b: CorpusId;
  overlaps_corpora_flag: boolean;
  joint_observed_years: number;
  both_censored_years: number;
  discordant_censor_years: number;
  pearson_r_log1p: number;
  pearson_r_diff_log1p: number;
  lins_concordance_ccc: number;
  jensen_shannon_bits: number;
  median_log2_ppm_ratio: number | null;
  mean_abs_ppm_diff: number;
}

export interface DunningG2Result {
  corpus_a: CorpusId;
  corpus_b: CorpusId;
  count_a: number;
  denom_a: number;
  count_b: number;
  denom_b: number;
  ppm_a: number;
  ppm_b: number;
  log_odds_ratio: number;
  se_log_odds: number;
  dunning_g2: number;
}

export interface CorpusCompareResponse {
  alignment: CompareAlignment;
  dunning_g2: DunningG2Result | null;
  smoothing_a: {
    theil_sen_ppm_per_decade: number | null;
    outlier_years: number[];
  };
  survival_a_longest_spell: number;
}

export interface PhoneticsResponse {
  query: string;
  soundex: string;
  metaphone: string;
  matches: Array<{
    term: string;
    category: LexicalCategory;
    soundex: string;
    metaphone: string;
    exact_metaphone: boolean;
  }>;
}

export interface BatchQueryItem {
  term: string;
  corpus: CorpusId;
  view: string;
  start_year: number;
  end_year: number;
}

export interface BatchQueryResponse {
  items: SeriesQueryResponse[];
  total_elapsed_micros: number;
}
