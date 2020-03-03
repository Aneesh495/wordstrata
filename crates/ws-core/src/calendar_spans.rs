//! Calendar regime algebra, contiguous observed span segmentation, and decade weight maps.

use crate::types::{AnnualObservation, ObservationStatus, MAX_VALID_YEAR, MIN_VALID_YEAR};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Closed calendar interval `[start_year, end_year]` inside valid Wordstrata domain bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct YearInterval {
    pub start_year: i16,
    pub end_year: i16,
}

/// Maximal contiguous run of non-gap observed years inside an annual series.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContiguousObservedRun {
    pub start_year: i16,
    pub end_year: i16,
    pub length_years: usize,
    pub mean_ppm: f64,
    pub max_ppm: f64,
}

impl YearInterval {
    pub fn clamp_valid(start: i16, end: i16) -> Option<Self> {
        let a = start.max(MIN_VALID_YEAR);
        let b = end.min(MAX_VALID_YEAR);
        (a <= b).then_some(Self {
            start_year: a,
            end_year: b,
        })
    }

    pub fn len_years(self) -> usize {
        if self.end_year < self.start_year {
            0
        } else {
            (self.end_year - self.start_year + 1) as usize
        }
    }

    pub fn intersect(self, other: Self) -> Option<Self> {
        let a = self.start_year.max(other.start_year);
        let b = self.end_year.min(other.end_year);
        (a <= b).then_some(Self {
            start_year: a,
            end_year: b,
        })
    }

    pub fn contains(self, y: i16) -> bool {
        y >= self.start_year && y <= self.end_year
    }
}

#[inline]
pub fn decade_of(year: i16) -> i16 {
    year.div_euclid(10) * 10
}

#[inline]
pub fn century_of(year: i16) -> i16 {
    ((year - 1) / 100) + 1
}

/// Identifies maximal uninterrupted observed intervals in `series` without interpolating across censored/missing gaps.
pub fn extract_contiguous_observed_runs(series: &[AnnualObservation]) -> Vec<ContiguousObservedRun> {
    let mut runs = Vec::new();
    let mut cur_start: Option<i16> = None;
    let mut cur_end: i16 = 0;
    let mut sum_ppm = 0.0f64;
    let mut max_ppm = 0.0f64;
    let mut count = 0usize;

    for obs in series {
        let val_opt = match &obs.status {
            ObservationStatus::Observed { ppm, .. } => Some(*ppm),
            ObservationStatus::MeasurableZero { .. } => Some(0.0),
            ObservationStatus::CensoredBelowThreshold { .. }
            | ObservationStatus::Unavailable { .. } => None,
        };

        match val_opt {
            Some(ppm) => {
                if let Some(st) = cur_start {
                    if obs.year == cur_end + 1 {
                        cur_end = obs.year;
                        sum_ppm += ppm;
                        max_ppm = max_ppm.max(ppm);
                        count += 1;
                    } else {
                        runs.push(ContiguousObservedRun {
                            start_year: st,
                            end_year: cur_end,
                            length_years: count,
                            mean_ppm: sum_ppm / (count.max(1) as f64),
                            max_ppm,
                        });
                        cur_start = Some(obs.year);
                        cur_end = obs.year;
                        sum_ppm = ppm;
                        max_ppm = ppm;
                        count = 1;
                    }
                } else {
                    cur_start = Some(obs.year);
                    cur_end = obs.year;
                    sum_ppm = ppm;
                    max_ppm = ppm;
                    count = 1;
                }
            }
            None => {
                if let Some(st) = cur_start.take() {
                    runs.push(ContiguousObservedRun {
                        start_year: st,
                        end_year: cur_end,
                        length_years: count,
                        mean_ppm: sum_ppm / (count.max(1) as f64),
                        max_ppm,
                    });
                    sum_ppm = 0.0;
                    max_ppm = 0.0;
                    count = 0;
                }
            }
        }
    }
    if let Some(st) = cur_start {
        runs.push(ContiguousObservedRun {
            start_year: st,
            end_year: cur_end,
            length_years: count,
            mean_ppm: sum_ppm / (count.max(1) as f64),
            max_ppm,
        });
    }
    runs
}

/// Computes decade coverage ratios `[0.0, 1.0]` mapping each decade -> observed_years / total_years.
pub fn compute_decade_completeness(series: &[AnnualObservation]) -> BTreeMap<i16, f64> {
    let mut tot: BTreeMap<i16, usize> = BTreeMap::new();
    let mut obs: BTreeMap<i16, usize> = BTreeMap::new();
    for row in series {
        let dec = decade_of(row.year);
        *tot.entry(dec).or_insert(0) += 1;
        if matches!(
            row.status,
            ObservationStatus::Observed { .. } | ObservationStatus::MeasurableZero { .. }
        ) {
            *obs.entry(dec).or_insert(0) += 1;
        }
    }
    tot.into_iter()
        .map(|(d, n)| (d, (*obs.get(&d).unwrap_or(&0) as f64) / (n.max(1) as f64)))
        .collect()
}
