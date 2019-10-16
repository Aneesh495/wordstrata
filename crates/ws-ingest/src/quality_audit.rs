use crate::ngram_v3::ParsedV3Row;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use ws_core::ScriptProfile;

/// Streaming integrity and script-profile audit collected during shard ingestion.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CorpusQualityAudit {
    pub rows_inspected: u64,
    pub replacement_char_rows: u64,
    pub non_monotonic_year_rows: u64,
    pub extreme_concentration_rows: u64, // match_count / volume_count > 500
    pub script_histogram: BTreeMap<String, u64>,
    pub sample_anomalous_terms: Vec<String>,
}

impl CorpusQualityAudit {
    pub fn observe_row(&mut self, row: &ParsedV3Row) {
        self.rows_inspected += 1;
        if row.norm.raw_text.contains('\u{FFFD}') {
            self.replacement_char_rows += 1;
        }
        let s_label = match row.norm.script {
            ScriptProfile::AsciiLatin => "ascii_latin",
            ScriptProfile::ExtendedLatin => "extended_latin",
            ScriptProfile::NumericOrSymbol => "numeric_or_symbol",
            ScriptProfile::MixedScript => "mixed_script",
            ScriptProfile::NonLatin => "non_latin",
        };
        *self
            .script_histogram
            .entry(s_label.to_string())
            .or_insert(0) += 1;

        let mut prev_y: Option<i16> = None;
        let mut non_mono = false;
        let mut high_conc = false;
        for pt in &row.points {
            if let Some(py) = prev_y {
                if pt.year < py {
                    non_mono = true;
                }
            }
            prev_y = Some(pt.year);
            if pt.volume_count > 0 && (pt.match_count / pt.volume_count) > 500 {
                high_conc = true;
            }
        }
        if non_mono {
            self.non_monotonic_year_rows += 1;
        }
        if high_conc {
            self.extreme_concentration_rows += 1;
            if self.sample_anomalous_terms.len() < 25 {
                self.sample_anomalous_terms
                    .push(row.norm.raw_text.clone());
            }
        }
    }
}
