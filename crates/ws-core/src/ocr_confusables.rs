//! Historical OCR confusable lattice generator and optical risk scorer.

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Single historical optical/OCR glyph substitution or ligature split rule.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConfusableRule {
    pub observed_seq: &'static str,
    pub intended_seq: &'static str,
    pub cost: f64,
    pub era_peak_end_year: i16,
    pub description: &'static str,
}

/// Optical confusion lattice candidate generated from a surface token.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcrCandidate {
    pub intended_form: String,
    pub applied_rules: Vec<String>,
    pub total_cost: f64,
    pub likelihood_weight: f64,
}

const HISTORICAL_CONFUSABLES: &[ConfusableRule] = &[
    ConfusableRule {
        observed_seq: "f",
        intended_seq: "s",
        cost: 0.35,
        era_peak_end_year: 1835,
        description: "long-s confused as f (medial)",
    },
    ConfusableRule {
        observed_seq: "ſ",
        intended_seq: "s",
        cost: 0.05,
        era_peak_end_year: 1835,
        description: "unicode long-s to s",
    },
    ConfusableRule {
        observed_seq: "rn",
        intended_seq: "m",
        cost: 0.45,
        era_peak_end_year: 1920,
        description: "rn ligature kerning merge into m",
    },
    ConfusableRule {
        observed_seq: "m",
        intended_seq: "rn",
        cost: 0.55,
        era_peak_end_year: 1920,
        description: "m split into rn",
    },
    ConfusableRule {
        observed_seq: "cl",
        intended_seq: "d",
        cost: 0.50,
        era_peak_end_year: 1910,
        description: "cl broken glyph confused with d",
    },
    ConfusableRule {
        observed_seq: "vv",
        intended_seq: "w",
        cost: 0.30,
        era_peak_end_year: 1750,
        description: "double-v digraph to w",
    },
    ConfusableRule {
        observed_seq: "c",
        intended_seq: "e",
        cost: 0.65,
        era_peak_end_year: 1900,
        description: "crossbar drop e read as c",
    },
    ConfusableRule {
        observed_seq: "e",
        intended_seq: "c",
        cost: 0.70,
        era_peak_end_year: 1900,
        description: "inkbleed c closed to e",
    },
    ConfusableRule {
        observed_seq: "h",
        intended_seq: "b",
        cost: 0.75,
        era_peak_end_year: 1890,
        description: "broken ascender b/h",
    },
    ConfusableRule {
        observed_seq: "1",
        intended_seq: "l",
        cost: 0.40,
        era_peak_end_year: 1980,
        description: "digit 1 substituted for l",
    },
    ConfusableRule {
        observed_seq: "0",
        intended_seq: "o",
        cost: 0.40,
        era_peak_end_year: 1980,
        description: "digit 0 substituted for o",
    },
];

/// Generates bounded-edit-depth OCR repair candidates for an ASCII/Latin surface token.
pub fn generate_ocr_candidates(surface: &str, max_edits: usize) -> Vec<OcrCandidate> {
    let lower = surface.to_ascii_lowercase();
    let mut results = Vec::new();
    let mut seen = BTreeSet::new();
    seen.insert(lower.clone());

    let mut frontier: Vec<(String, Vec<String>, f64)> = vec![(lower, Vec::new(), 0.0)];
    for _step in 0..max_edits.min(3) {
        let mut next_frontier = Vec::new();
        for (cur, trace, cost) in &frontier {
            let bytes = cur.as_str();
            for rule in HISTORICAL_CONFUSABLES {
                let mut search_from = 0usize;
                while let Some(rel_idx) = bytes[search_from..].find(rule.observed_seq) {
                    let abs_idx = search_from + rel_idx;
                    // Medial-f restriction: long-s mostly occurs word-initially or medially, never terminal -f unless followed by s/t
                    if rule.observed_seq == "f" && abs_idx + 1 == bytes.len() {
                        search_from = abs_idx + rule.observed_seq.len();
                        continue;
                    }
                    let mut cand = String::with_capacity(bytes.len() + 2);
                    cand.push_str(&bytes[..abs_idx]);
                    cand.push_str(rule.intended_seq);
                    cand.push_str(&bytes[abs_idx + rule.observed_seq.len()..]);

                    let new_cost = cost + rule.cost;
                    let mut new_trace = trace.clone();
                    new_trace.push(format!(
                        "{}->{}(@{})",
                        rule.observed_seq, rule.intended_seq, abs_idx
                    ));
                    if seen.insert(cand.clone()) {
                        let weight = (-new_cost * 2.2).exp();
                        results.push(OcrCandidate {
                            intended_form: cand.clone(),
                            applied_rules: new_trace.clone(),
                            total_cost: new_cost,
                            likelihood_weight: weight,
                        });
                        next_frontier.push((cand, new_trace, new_cost));
                    }
                    search_from = abs_idx + rule.observed_seq.len().max(1);
                }
            }
        }
        if next_frontier.is_empty() {
            break;
        }
        frontier = next_frontier;
    }

    results.sort_by(|a, b| {
        a.total_cost
            .partial_cmp(&b.total_cost)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.intended_form.cmp(&b.intended_form))
    });
    results
}

/// Estimates historical optical confusion susceptibility in `[0.0, 1.0]` from character features.
pub fn score_ocr_risk(canonical_word: &str, reference_year: i16) -> f64 {
    if canonical_word.is_empty() {
        return 0.0;
    }
    let lower = canonical_word.to_ascii_lowercase();
    let chars: Vec<char> = lower.chars().collect();
    let n = chars.len() as f64;

    let mut hazard = 0.0;
    for (idx, &ch) in chars.iter().enumerate() {
        let is_nonterminal = idx + 1 < chars.len();
        if ch == 's' && is_nonterminal {
            hazard += if reference_year <= 1835 { 0.42 } else { 0.08 };
        } else if ch == 'f' && is_nonterminal {
            hazard += if reference_year <= 1835 { 0.30 } else { 0.06 };
        } else if ch == 'm' || ch == 'w' || ch == 'd' {
            hazard += 0.14;
        } else if ch == 'c' || ch == 'e' || ch == 'b' || ch == 'h' {
            hazard += 0.09;
        } else if ch == 'ſ' {
            hazard += 0.90;
        }
    }
    // Shorter tokens suffer disproportionately when one glyph corrupts
    let density = hazard / n.sqrt();
    1.0 - (-density).exp()
}

/// Normalized Damerau-Levenshtein similarity in `[0.0, 1.0]` for OCR candidate reranking.
pub fn normalized_damerau_similarity(a: &str, b: &str) -> f64 {
    let va: Vec<char> = a.chars().collect();
    let vb: Vec<char> = b.chars().collect();
    let m = va.len();
    let n = vb.len();
    if m == 0 && n == 0 {
        return 1.0;
    }
    let max_len = m.max(n) as f64;
    let mut d = vec![vec![0usize; n + 1]; m + 1];
    for (i, row) in d.iter_mut().enumerate().take(m + 1) {
        row[0] = i;
    }
    for j in 0..=n {
        d[0][j] = j;
    }
    for i in 1..=m {
        for j in 1..=n {
            let cost = usize::from(va[i - 1] != vb[j - 1]);
            let mut best = (d[i - 1][j] + 1)
                .min(d[i][j - 1] + 1)
                .min(d[i - 1][j - 1] + cost);
            if i > 1 && j > 1 && va[i - 1] == vb[j - 2] && va[i - 2] == vb[j - 1] {
                best = best.min(d[i - 2][j - 2] + 1);
            }
            d[i][j] = best;
        }
    }
    1.0 - (d[m][n] as f64) / max_len
}
