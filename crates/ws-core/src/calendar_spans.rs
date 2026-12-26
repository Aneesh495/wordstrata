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

    /// Cardinality of the closed interval; widened before subtracting endpoints.
    pub fn len_years(self) -> usize {
        if self.end_year < self.start_year {
            0
        } else {
            (i32::from(self.end_year) - i32::from(self.start_year) + 1) as usize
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

/// Counts years by the number of input closed intervals covering them, inside
/// a declared calendar window. Zero-depth gaps are explicit. Unlike summing
/// interval lengths, repeated/overlapping intervals never inflate union years.
/// All inputs must be valid closed intervals; ranges outside the window are clipped.
pub fn year_coverage_depth(
    window: YearInterval,
    ranges: &[YearInterval],
) -> Option<BTreeMap<usize, usize>> {
    let valid = |r: YearInterval| {
        r.start_year >= MIN_VALID_YEAR && r.end_year <= MAX_VALID_YEAR && r.start_year <= r.end_year
    };
    if !valid(window) || ranges.iter().any(|r| !valid(*r)) {
        return None;
    }
    let begin = i32::from(window.start_year);
    let end = i32::from(window.end_year) + 1;
    let mut events: BTreeMap<i32, i64> = BTreeMap::from([(begin, 0), (end, 0)]);
    for &r in ranges {
        if let Some(clipped) = window.intersect(r) {
            *events.entry(i32::from(clipped.start_year)).or_default() += 1;
            *events.entry(i32::from(clipped.end_year) + 1).or_default() -= 1;
        }
    }
    let mut hist = BTreeMap::new();
    let mut prev = begin;
    let mut depth = 0_i64;
    for (at, delta) in events {
        if at > prev {
            *hist.entry(depth as usize).or_default() += (at - prev) as usize;
        }
        depth += delta;
        prev = at;
    }
    Some(hist)
}

#[cfg(test)]
mod coverage_depth_tests {
    use super::*;

    #[test]
    fn synthetic_year_windows_match_direct_counting_and_conservation() {
        let start = MIN_VALID_YEAR;
        let window = YearInterval { start_year: start, end_year: start + 4 };
        let ranges: Vec<_> = (0..5).flat_map(|a| {
            (a..5).map(move |b| YearInterval { start_year: start + a, end_year: start + b })
        }).collect();
        for a in &ranges {
            for b in &ranges {
                for c in &ranges {
                    let input = [*a, *b, *c];
                    let mut expected = BTreeMap::new();
                    for year in start..=start + 4 {
                        let depth = input.iter().filter(|r| r.contains(year)).count();
                        *expected.entry(depth).or_default() += 1_usize;
                    }
                    let got = year_coverage_depth(window, &input).unwrap();
                    assert_eq!(got, expected);
                    assert_eq!(got.iter().map(|(d,n)| d*n).sum::<usize>(),
                               input.iter().map(|r| r.len_years()).sum::<usize>());
                    assert_eq!(year_coverage_depth(window, &[input[2], input[0], input[1]]),
                               Some(got));
                }
            }
        }
        assert_eq!(year_coverage_depth(window, &[]), Some(BTreeMap::from([(0,5)])));
        assert_eq!(year_coverage_depth(window, &[YearInterval { start_year: start + 5, end_year: start + 6 }]),
                   Some(BTreeMap::from([(0,5)])));
        assert!(year_coverage_depth(window, &[YearInterval { start_year: start+1, end_year: start }]).is_none());
    }
}

#[cfg(test)]
mod interval_cardinality_tests {
    use super::*;
    #[test]
    fn closed_cardinality_is_exact_across_signed_endpoints() {
        let ends = [i16::MIN, -100, -1, 0, 1, 100, i16::MAX];
        for start in ends {
            for end in ends {
                let interval = YearInterval { start_year: start, end_year: end };
                let expected = if start <= end { (i32::from(start)..=i32::from(end)).count() } else { 0 };
                assert_eq!(interval.len_years(), expected);
            }
        }
        assert_eq!(YearInterval { start_year: MIN_VALID_YEAR, end_year: MAX_VALID_YEAR }.len_years(),
                   (i32::from(MIN_VALID_YEAR)..=i32::from(MAX_VALID_YEAR)).count());
    }
}
