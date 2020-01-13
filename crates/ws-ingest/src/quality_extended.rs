//! Extended shard integrity, script contamination, and outlier spike auditor.

use crate::ngram_v3::ParsedV3Row;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use ws_core::{OnlineMoments, ScriptProfile, MAX_VALID_YEAR, MIN_VALID_YEAR};

/// Aggregated multi-dimensional data-quality audit over streamed Google Books shards.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardIntegrityReport {
    pub rows_inspected: u64,
    pub invalid_year_points: u64,
    pub match_lt_volume_violations: u64,
    pub non_monotonic_year_rows: u64,
    pub high_concentration_rows: u64,
    pub pos_tagged_rows: u64,
    pub script_counts: BTreeMap<String, u64>,
    pub mv_ratio_mean: Option<f64>,
    pub mv_ratio_std: Option<f64>,
    pub flagged_concentration_examples: Vec<(String, i16, u64, u64)>,
}

/// Streaming QA accumulator checking row-level invariants without unbounded heap retention.
#[derive(Debug, Default)]
pub struct ShardIntegrityAccumulator {
    rows_inspected: u64,
    invalid_year_points: u64,
    match_lt_volume_violations: u64,
    non_monotonic_year_rows: u64,
    high_concentration_rows: u64,
    pos_tagged_rows: u64,
    script_counts: BTreeMap<String, u64>,
    mv_moments: OnlineMoments,
    flagged_examples: Vec<(String, i16, u64, u64)>,
}

impl ShardIntegrityAccumulator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn observe_row(&mut self, row: &ParsedV3Row) {
        self.rows_inspected += 1;
        if row.norm.pos_tag.is_some() {
            self.pos_tagged_rows += 1;
        }
        let script_key = match row.norm.script {
            ScriptProfile::AsciiLatin => "ascii_latin",
            ScriptProfile::ExtendedLatin => "extended_latin",
            ScriptProfile::NumericOrSymbol => "numeric_or_symbol",
            ScriptProfile::MixedScript => "mixed_script",
            ScriptProfile::NonLatin => "non_latin",
        };
        *self.script_counts.entry(script_key.to_string()).or_insert(0) += 1;

        let mut prev_yr: Option<i16> = None;
        let mut non_mono = false;
        for pt in &row.points {
            if pt.year < MIN_VALID_YEAR || pt.year > MAX_VALID_YEAR {
                self.invalid_year_points += 1;
            }
            if let Some(py) = prev_yr {
                if pt.year <= py {
                    non_mono = true;
                }
            }
            prev_yr = Some(pt.year);

            if pt.match_count < pt.volume_count {
                self.match_lt_volume_violations += 1;
            }
            if pt.volume_count > 0 {
                let ratio = (pt.match_count as f64) / (pt.volume_count as f64);
                self.mv_moments.push(ratio);
                // Match count >= 500 concentrated inside <= 2 distinct volumes strongly hints reprint/OCR glitch
                if pt.match_count >= 500 && pt.volume_count <= 2 {
                    self.high_concentration_rows += 1;
                    if self.flagged_examples.len() < 12 {
                        self.flagged_examples.push((
                            row.norm.canonical_folded.clone(),
                            pt.year,
                            pt.match_count,
                            pt.volume_count,
                        ));
                    }
                }
            }
        }
        if non_mono {
            self.non_monotonic_year_rows += 1;
        }
    }

    pub fn finish(self) -> ShardIntegrityReport {
        ShardIntegrityReport {
            rows_inspected: self.rows_inspected,
            invalid_year_points: self.invalid_year_points,
            match_lt_volume_violations: self.match_lt_volume_violations,
            non_monotonic_year_rows: self.non_monotonic_year_rows,
            high_concentration_rows: self.high_concentration_rows,
            pos_tagged_rows: self.pos_tagged_rows,
            script_counts: self.script_counts,
            mv_ratio_mean: self.mv_moments.mean(),
            mv_ratio_std: self.mv_moments.sample_std_dev(),
            flagged_concentration_examples: self.flagged_examples,
        }
    }
}
