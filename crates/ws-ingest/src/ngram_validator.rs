//! Streaming schema, encoding, and invariant validator for raw n-gram records.

use crate::ngram_v3::ParsedV3Row;
use serde::{Deserialize, Serialize};

/// Categorized invariant violations encountered during n-gram row validation.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidationViolationCounts {
    pub non_monotonic_years: u64,
    pub invalid_year_bounds: u64,
    pub volume_exceeds_match: u64,
    pub zero_volume_with_matches: u64,
    pub extreme_reprint_ratio: u64,
    pub control_char_tokens: u64,
    pub non_nfc_surfaces: u64,
}

/// Summary emitted by [`NgramStreamValidator`] after scanning an ingested shard or chunk.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValidationSummary {
    pub rows_validated: u64,
    pub rows_clean: u64,
    pub rows_flagged: u64,
    pub total_points_checked: u64,
    pub violations: ValidationViolationCounts,
    pub clean_rate: f64,
    pub max_concentration_ratio: f64,
}

/// Evaluates stream invariants over parsed Google Books v3 rows.
#[derive(Debug, Clone)]
pub struct NgramStreamValidator {
    min_year: i16,
    max_year: i16,
    max_concentration_threshold: f64,
    rows_validated: u64,
    rows_flagged: u64,
    total_points_checked: u64,
    violations: ValidationViolationCounts,
    max_concentration_seen: f64,
}

impl Default for NgramStreamValidator {
    fn default() -> Self {
        Self::new(1500, 2024, 500.0)
    }
}

impl NgramStreamValidator {
    pub fn new(min_year: i16, max_year: i16, max_concentration_threshold: f64) -> Self {
        Self {
            min_year,
            max_year,
            max_concentration_threshold: max_concentration_threshold.max(10.0),
            rows_validated: 0,
            rows_flagged: 0,
            total_points_checked: 0,
            violations: ValidationViolationCounts::default(),
            max_concentration_seen: 0.0,
        }
    }

    pub fn validate_row(&mut self, row: &ParsedV3Row) -> bool {
        self.rows_validated += 1;
        let mut clean = true;

        if row.norm.raw_text.chars().any(|c| c.is_control()) {
            self.violations.control_char_tokens += 1;
            clean = false;
        }
        if row
            .norm
            .steps
            .iter()
            .any(|s| format!("{s:?}").contains("Nfc"))
        {
            self.violations.non_nfc_surfaces += 1;
        }

        let mut prev_yr: Option<i16> = None;
        for pt in &row.points {
            self.total_points_checked += 1;
            if pt.year < self.min_year || pt.year > self.max_year {
                self.violations.invalid_year_bounds += 1;
                clean = false;
            }
            if let Some(prev) = prev_yr {
                if pt.year <= prev {
                    self.violations.non_monotonic_years += 1;
                    clean = false;
                }
            }
            prev_yr = Some(pt.year);

            if pt.volume_count > pt.match_count {
                self.violations.volume_exceeds_match += 1;
                clean = false;
            }
            if pt.match_count > 0 && pt.volume_count == 0 {
                self.violations.zero_volume_with_matches += 1;
                clean = false;
            }
            if pt.volume_count > 0 {
                let ratio = (pt.match_count as f64) / (pt.volume_count as f64);
                if ratio > self.max_concentration_seen {
                    self.max_concentration_seen = ratio;
                }
                if ratio > self.max_concentration_threshold {
                    self.violations.extreme_reprint_ratio += 1;
                    clean = false;
                }
            }
        }

        if !clean {
            self.rows_flagged += 1;
        }
        clean
    }

    pub fn finish(&self) -> ValidationSummary {
        let rows_clean = self.rows_validated.saturating_sub(self.rows_flagged);
        let clean_rate = if self.rows_validated == 0 {
            1.0
        } else {
            (rows_clean as f64) / (self.rows_validated as f64)
        };
        ValidationSummary {
            rows_validated: self.rows_validated,
            rows_clean,
            rows_flagged: self.rows_flagged,
            total_points_checked: self.total_points_checked,
            violations: self.violations.clone(),
            clean_rate,
            max_concentration_ratio: self.max_concentration_seen,
        }
    }
}
