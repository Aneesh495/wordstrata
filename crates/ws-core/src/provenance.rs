//! Provenance DAG tracking and strict 4-state interval-propagation algebra.

use crate::checksum::sha256_hex;
use crate::types::{CorpusId, ObservationStatus, UnavailabilityReason};
use serde::{Deserialize, Serialize};

/// Exact state propagated across binary lexical algebra (`A + B`, `A - B`, `A / B`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum AlgebraicValue {
    Exact {
        value: f64,
        lower_bound: f64,
        upper_bound: f64,
    },
    IntervalCensored {
        lower_bound: f64,
        upper_bound: f64,
        censored_inputs: usize,
    },
    Unavailable {
        reason: String,
    },
}

/// Provenance audit record summarizing inputs, overlap hazards, and SHA-256 certificate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryProvenanceCertificate {
    pub query_id: String,
    pub corpora: Vec<CorpusId>,
    pub has_overlapping_corpora: bool,
    pub lexicon_sha256: String,
    pub expression_digest: String,
    pub censored_year_count: usize,
    pub unavailable_year_count: usize,
    pub observed_year_count: usize,
}

impl AlgebraicValue {
    /// Converts a raw annual `ObservationStatus` into a propagated algebraic cell.
    pub fn from_status(status: &ObservationStatus, scale_ppm: bool) -> Self {
        match status {
            ObservationStatus::Observed {
                match_count, ppm, ..
            } => {
                let v = if scale_ppm { *ppm } else { *match_count as f64 };
                Self::Exact {
                    value: v,
                    lower_bound: v,
                    upper_bound: v,
                }
            }
            ObservationStatus::MeasurableZero { .. } => Self::Exact {
                value: 0.0,
                lower_bound: 0.0,
                upper_bound: 0.0,
            },
            ObservationStatus::CensoredBelowThreshold {
                upper_bound_corpus_total,
                upper_bound_ppm,
            } => {
                let hi = if scale_ppm {
                    upper_bound_ppm.unwrap_or(0.5)
                } else {
                    *upper_bound_corpus_total as f64
                };
                Self::IntervalCensored {
                    lower_bound: 0.0,
                    upper_bound: hi,
                    censored_inputs: 1,
                }
            }
            ObservationStatus::Unavailable { reason } => Self::Unavailable {
                reason: format!("{reason:?}"),
            },
        }
    }

    pub fn bounds(&self) -> Option<(f64, f64)> {
        match self {
            Self::Exact {
                lower_bound,
                upper_bound,
                ..
            }
            | Self::IntervalCensored {
                lower_bound,
                upper_bound,
                ..
            } => Some((*lower_bound, *upper_bound)),
            Self::Unavailable { .. } => None,
        }
    }
}

/// Propagates interval bounds across `lhs + rhs` preserving censoring vs unavailability.
pub fn combine_add(lhs: &AlgebraicValue, rhs: &AlgebraicValue) -> AlgebraicValue {
    match (lhs, rhs) {
        (AlgebraicValue::Unavailable { reason }, _)
        | (_, AlgebraicValue::Unavailable { reason }) => AlgebraicValue::Unavailable {
            reason: reason.clone(),
        },
        (
            AlgebraicValue::Exact { value: a, .. },
            AlgebraicValue::Exact { value: b, .. },
        ) => {
            let s = a + b;
            AlgebraicValue::Exact {
                value: s,
                lower_bound: s,
                upper_bound: s,
            }
        }
        (a, b) => {
            let (al, ah) = a.bounds().unwrap_or((0.0, 0.0));
            let (bl, bh) = b.bounds().unwrap_or((0.0, 0.0));
            let c_in = match a {
                AlgebraicValue::IntervalCensored { censored_inputs, .. } => *censored_inputs,
                _ => 0,
            } + match b {
                AlgebraicValue::IntervalCensored { censored_inputs, .. } => *censored_inputs,
                _ => 0,
            };
            AlgebraicValue::IntervalCensored {
                lower_bound: al + bl,
                upper_bound: ah + bh,
                censored_inputs: c_in,
            }
        }
    }
}

/// Propagates interval bounds across `lhs - rhs` (signed bounds, never clamping negative gaps to 0).
pub fn combine_diff(lhs: &AlgebraicValue, rhs: &AlgebraicValue) -> AlgebraicValue {
    match (lhs, rhs) {
        (AlgebraicValue::Unavailable { reason }, _)
        | (_, AlgebraicValue::Unavailable { reason }) => AlgebraicValue::Unavailable {
            reason: reason.clone(),
        },
        (
            AlgebraicValue::Exact { value: a, .. },
            AlgebraicValue::Exact { value: b, .. },
        ) => {
            let d = a - b;
            AlgebraicValue::Exact {
                value: d,
                lower_bound: d,
                upper_bound: d,
            }
        }
        (a, b) => {
            let (al, ah) = a.bounds().unwrap_or((0.0, 0.0));
            let (bl, bh) = b.bounds().unwrap_or((0.0, 0.0));
            let c_in = match a {
                AlgebraicValue::IntervalCensored { censored_inputs, .. } => *censored_inputs,
                _ => 0,
            } + match b {
                AlgebraicValue::IntervalCensored { censored_inputs, .. } => *censored_inputs,
                _ => 0,
            };
            AlgebraicValue::IntervalCensored {
                lower_bound: al - bh,
                upper_bound: ah - bl,
                censored_inputs: c_in,
            }
        }
    }
}

/// Divides `lhs / rhs` while blocking silent NaN/Inf on zero or censored denominators.
pub fn combine_ratio(lhs: &AlgebraicValue, rhs: &AlgebraicValue) -> AlgebraicValue {
    match (lhs, rhs) {
        (AlgebraicValue::Unavailable { reason }, _)
        | (_, AlgebraicValue::Unavailable { reason }) => AlgebraicValue::Unavailable {
            reason: reason.clone(),
        },
        (_, AlgebraicValue::IntervalCensored { .. }) => AlgebraicValue::Unavailable {
            reason: "denominator is censored_below_threshold".to_string(),
        },
        (_, AlgebraicValue::Exact { value: d, .. }) if *d <= 0.0 => AlgebraicValue::Unavailable {
            reason: format!("{:?}", UnavailabilityReason::YearOutsideCorpusSpan),
        },
        (
            AlgebraicValue::Exact { value: a, .. },
            AlgebraicValue::Exact { value: b, .. },
        ) => {
            let q = a / b;
            AlgebraicValue::Exact {
                value: q,
                lower_bound: q,
                upper_bound: q,
            }
        }
        (AlgebraicValue::IntervalCensored { lower_bound, upper_bound, censored_inputs }, AlgebraicValue::Exact { value: b, .. }) => {
            AlgebraicValue::IntervalCensored {
                lower_bound: lower_bound / b,
                upper_bound: upper_bound / b,
                censored_inputs: *censored_inputs,
            }
        }
    }
}

/// Builds a deterministic certificate hashing expression AST, lexicon SHA, and corpus set.
pub fn build_provenance_certificate(
    expression: &str,
    corpora: &[CorpusId],
    lexicon_sha256: &str,
    cells: &[AlgebraicValue],
) -> QueryProvenanceCertificate {
    let mut overlap = false;
    for i in 0..corpora.len() {
        for j in (i + 1)..corpora.len() {
            if corpora[i].overlaps_with(corpora[j]) {
                overlap = true;
            }
        }
    }
    let mut obs = 0usize;
    let mut cens = 0usize;
    let mut unavail = 0usize;
    for cell in cells {
        match cell {
            AlgebraicValue::Exact { .. } => obs += 1,
            AlgebraicValue::IntervalCensored { .. } => cens += 1,
            AlgebraicValue::Unavailable { .. } => unavail += 1,
        }
    }
    let corpora_joined = corpora
        .iter()
        .map(|c| c.as_str())
        .collect::<Vec<_>>()
        .join(",");
    let sig = format!("{expression}|{corpora_joined}|{lexicon_sha256}");
    let digest = sha256_hex(sig.as_bytes());
    QueryProvenanceCertificate {
        query_id: digest[..16].to_string(),
        corpora: corpora.to_vec(),
        has_overlapping_corpora: overlap,
        lexicon_sha256: lexicon_sha256.to_string(),
        expression_digest: digest,
        censored_year_count: cens,
        unavailable_year_count: unavail,
        observed_year_count: obs,
    }
}
