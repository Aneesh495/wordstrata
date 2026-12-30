//! Streaming summary statistics, sorted quantiles, and Benford first-digit diagnostics.

use serde::{Deserialize, Serialize};

/// Online Pébay / Welford accumulator computing mean, variance, skewness, and kurtosis
/// in a single streaming pass over arbitrary-scale numerical observations.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OnlineMoments {
    n: u64,
    mean: f64,
    m2: f64,
    m3: f64,
    m4: f64,
    min_val: Option<f64>,
    max_val: Option<f64>,
}

impl OnlineMoments {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, x: f64) {
        if !x.is_finite() {
            return;
        }
        // The first observation has exactly zero central moments. Avoid
        // computing x*x*0, which is NaN for a finite extreme observation.
        if self.n == 0 {
            self.n = 1;
            self.mean = x;
            self.min_val = Some(x);
            self.max_val = Some(x);
            return;
        }
        let n1 = self.n as f64;
        self.n += 1;
        let n = self.n as f64;

        let delta = x - self.mean;
        let delta_n = delta / n;
        let delta_n2 = delta_n * delta_n;
        let term1 = delta * delta_n * n1;

        self.mean += delta_n;
        self.m4 += term1 * delta_n2 * (n * n - 3.0 * n + 3.0)
            + 6.0 * delta_n2 * self.m2
            - 4.0 * delta_n * self.m3;
        self.m3 += term1 * delta_n * (n - 2.0) - 3.0 * delta_n * self.m2;
        self.m2 += term1;

        self.min_val = Some(match self.min_val {
            Some(cur) => cur.min(x),
            None => x,
        });
        self.max_val = Some(match self.max_val {
            Some(cur) => cur.max(x),
            None => x,
        });
    }

    pub fn count(&self) -> u64 {
        self.n
    }

    pub fn mean(&self) -> Option<f64> {
        (self.n > 0).then_some(self.mean)
    }

    pub fn sample_variance(&self) -> Option<f64> {
        (self.n >= 2).then_some(self.m2 / ((self.n - 1) as f64))
    }

    pub fn sample_std_dev(&self) -> Option<f64> {
        self.sample_variance().map(|v| v.max(0.0).sqrt())
    }

    pub fn skewness(&self) -> Option<f64> {
        if self.n < 3 || self.m2 <= 1e-18 {
            return None;
        }
        let n = self.n as f64;
        Some((n.sqrt() * self.m3) / self.m2.powf(1.5))
    }

    pub fn excess_kurtosis(&self) -> Option<f64> {
        if self.n < 4 || self.m2 <= 1e-18 {
            return None;
        }
        let n = self.n as f64;
        Some((n * self.m4) / (self.m2 * self.m2) - 3.0)
    }

    pub fn min(&self) -> Option<f64> {
        self.min_val
    }

    pub fn max(&self) -> Option<f64> {
        self.max_val
    }
}

/// Computes linear-interpolated empirical quantile in `[0.0, 1.0]` without mutating caller slice.
pub fn empirical_quantile(values: &[f64], q: f64) -> Option<f64> {
    if q.is_nan() {
        return None;
    }
    empirical_quantiles(values, [q])[0]
}

/// Reuse one stable finite-value sort for multiple quantiles of the same
/// population. Interpolation and nonfinite handling match the scalar path.
pub fn empirical_quantiles<const N: usize>(
    values: &[f64],
    quantiles: [f64; N],
) -> [Option<f64>; N] {
    let mut clean: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    clean.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    quantiles.map(|q| quantile_sorted(&clean, q))
}

fn quantile_sorted(clean: &[f64], q: f64) -> Option<f64> {
    if q.is_nan() || clean.is_empty() {
        return None;
    }
    let qc = q.clamp(0.0, 1.0);
    if clean.len() == 1 {
        return Some(clean[0]);
    }
    let pos = qc * ((clean.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        Some(clean[lo])
    } else {
        let frac = pos - (lo as f64);
        let a = clean[lo];
        let b = clean[hi];
        if a == b {
            return Some(a);
        }
        if frac == 0.5 {
            let sum = a + b;
            return Some(if sum.is_finite() {
                sum / 2.0
            } else {
                a / 2.0 + b / 2.0
            });
        }
        let delta = b - a;
        Some(if delta.is_finite() {
            delta.mul_add(frac, a)
        } else {
            a * (1.0 - frac) + b * frac
        })
    }
}

/// Result of Benford's Law first-digit integrity check across positive count magnitudes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenfordAuditResult {
    pub total_counts_checked: u64,
    pub observed_proportions: [f64; 9],
    pub expected_benford: [f64; 9],
    pub chi_square: f64,
    pub mean_abs_deviation: f64,
}

/// Evaluates whether positive corpus match counts conform to Benford's natural scaling distribution.
pub fn audit_benford_first_digits(counts: &[u64]) -> BenfordAuditResult {
    let expected: [f64; 9] = std::array::from_fn(|idx| (1.0 + 1.0 / ((idx + 1) as f64)).log10());
    let mut bins = [0u64; 9];
    let mut total = 0u64;
    for &c in counts {
        if c == 0 {
            continue;
        }
        let mut lead = c;
        while lead >= 10 {
            lead /= 10;
        }
        if (1..=9).contains(&lead) {
            bins[(lead - 1) as usize] += 1;
            total += 1;
        }
    }
    if total == 0 {
        return BenfordAuditResult {
            total_counts_checked: 0,
            observed_proportions: [0.0; 9],
            expected_benford: expected,
            chi_square: 0.0,
            mean_abs_deviation: 0.0,
        };
    }
    let mut obs_p = [0.0f64; 9];
    let mut chi2 = 0.0f64;
    let mut mad = 0.0f64;
    let n = total as f64;
    for i in 0..9 {
        obs_p[i] = (bins[i] as f64) / n;
        let exp_c = expected[i] * n;
        let diff = (bins[i] as f64) - exp_c;
        chi2 += (diff * diff) / exp_c.max(1e-9);
        mad += (obs_p[i] - expected[i]).abs();
    }
    BenfordAuditResult {
        total_counts_checked: total,
        observed_proportions: obs_p,
        expected_benford: expected,
        chi_square: chi2,
        mean_abs_deviation: mad / 9.0,
    }
}


/// Exact integer moment diagnostics for small synthetic scalar samples.
/// Equal first two power sums need not imply equal shape. The numerators
/// below divide by n^3 and n^4 for population central moments respectively.
/// Domain bounds keep every intermediate strictly within signed i128.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExactShapeMoments {
    pub count: usize,
    pub power_sums: [i128; 4],
    pub centered_third_numerator: i128,
    pub centered_fourth_numerator: i128,
}

pub fn exact_shape_moments(values: &[i64]) -> Option<ExactShapeMoments> {
    if values.is_empty() || values.len() > 256 ||
        values.iter().any(|&x| !(-1_000_000..=1_000_000).contains(&x)) {
        return None;
    }
    let mut sums = [0i128; 4];
    for &x in values {
        let x = i128::from(x);
        let mut power = x;
        for s in &mut sums {
            *s += power;
            power *= x;
        }
    }
    let n = values.len() as i128;
    let [a,b,c,d] = sums;
    Some(ExactShapeMoments {
        count: values.len(), power_sums: sums,
        centered_third_numerator: n*n*c - 3*n*a*b + 2*a*a*a,
        centered_fourth_numerator: n*n*n*d - 4*n*n*a*c + 6*n*a*a*b - 3*a*a*a*a,
    })
}

#[cfg(test)]
mod exact_shape_tests {
    use super::*;

    #[test]
    fn exact_shape_numerators_match_direct_centered_integer_oracle() {
        for code in 0..2401 {
            let mut k = code;
            let xs: Vec<i64> = (0..4).map(|_| { let x = k % 7 - 3; k /= 7; x }).collect();
            let m = exact_shape_moments(&xs).unwrap();
            let n = xs.len() as i128;
            let sum = xs.iter().map(|&x| i128::from(x)).sum::<i128>();
            let res = xs.iter().map(|&x| n*i128::from(x)-sum).collect::<Vec<_>>();
            assert_eq!(n*m.centered_third_numerator, res.iter().map(|x| x.pow(3)).sum::<i128>());
            assert_eq!(n*m.centered_fourth_numerator, res.iter().map(|x| x.pow(4)).sum::<i128>());
        }
        let a = exact_shape_moments(&[-3,-3,0,0]).unwrap();
        let b = exact_shape_moments(&[-3,-2,-2,1]).unwrap();
        assert_eq!(a.power_sums[..2], b.power_sums[..2]);
        assert_ne!(a.centered_third_numerator,b.centered_third_numerator);
        let c = exact_shape_moments(&[-3,-1,-1,0,0,2]).unwrap();
        let d = exact_shape_moments(&[-2,-2,-2,1,1,1]).unwrap();
        assert_eq!(c.power_sums[..3],d.power_sums[..3]);
        assert_ne!(c.centered_fourth_numerator,d.centered_fourth_numerator);
        assert!(exact_shape_moments(&[i64::MIN]).is_none());
        assert!(exact_shape_moments(&[]).is_none());
        let extreme = vec![1_000_000;256];
        assert_eq!(exact_shape_moments(&extreme).unwrap().centered_fourth_numerator,0);
    }
}

#[cfg(test)]
mod quantile_boundary_tests {
    use super::empirical_quantile;

    #[test]
    fn empirical_quantile_preserves_subnormal_midpoint_and_constant_samples() {
        let u = f64::from_bits(1);
        for a in -8..=8 {
            for b in a..=8 {
                let expected = ((f64::from(a + b) / 2.0).round_ties_even()) * u;
                assert_eq!(
                    empirical_quantile(&[f64::from(a) * u, f64::from(b) * u], 0.5),
                    Some(expected)
                );
            }
        }
        assert_eq!(empirical_quantile(&[u, u], 0.3), Some(u));
        assert_eq!(empirical_quantile(&[u, u], 0.5), Some(u));
        assert_eq!(empirical_quantile(&[f64::MAX, f64::MAX], 0.5), Some(f64::MAX));
        assert_eq!(empirical_quantile(&[-f64::MAX, f64::MAX], 0.5), Some(0.0));
        assert_eq!(empirical_quantile(&[1.0, 2.0], f64::NAN), None);
    }
}


#[cfg(test)]
mod initial_moment_boundary_tests {
    use super::OnlineMoments;

    #[test]
    fn finite_extreme_constant_samples_have_zero_central_moments() {
        for value in [f64::MAX, -f64::MAX, 1e200, -1e200] {
            let mut stats = OnlineMoments::new();
            stats.push(value);
            assert_eq!(stats.mean(), Some(value));
            assert_eq!(stats.sample_variance(), None);
            stats.push(value);
            assert_eq!(stats.sample_variance(), Some(0.0));
            assert_eq!(stats.sample_std_dev(), Some(0.0));
            stats.push(value);
            stats.push(value);
            assert_eq!(stats.skewness(), None);
            assert_eq!(stats.excess_kurtosis(), None);
            assert_eq!(stats.min(), Some(value));
            assert_eq!(stats.max(), Some(value));
        }
    }
}

#[cfg(test)]
mod shared_quantile_sort_tests {
    use super::empirical_quantiles;

    fn literal_quantile(values: &[f64], q: f64) -> Option<f64> {
        if q.is_nan() {
            return None;
        }
        let mut clean: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
        if clean.is_empty() {
            return None;
        }
        clean.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let qc = q.clamp(0.0, 1.0);
        if clean.len() == 1 {
            return Some(clean[0]);
        }
        let pos = qc * ((clean.len() - 1) as f64);
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        if lo == hi {
            Some(clean[lo])
        } else {
            let frac = pos - (lo as f64);
            let a = clean[lo];
            let b = clean[hi];
            if a == b {
                return Some(a);
            }
            if frac == 0.5 {
                let sum = a + b;
                return Some(if sum.is_finite() {
                    sum / 2.0
                } else {
                    a / 2.0 + b / 2.0
                });
            }
            let delta = b - a;
            Some(if delta.is_finite() {
                delta.mul_add(frac, a)
            } else {
                a * (1.0 - frac) + b * frac
            })
        }
    }


    #[test]
    fn shared_quantile_sort_matches_literal_scalar_for_every_fixture() {
        let palette = [f64::NAN, f64::NEG_INFINITY, -f64::MAX, -0.0, 0.0, 5.0, f64::MAX];
        let qs = [f64::NAN, f64::NEG_INFINITY, 0.0, 0.25, 0.5, 0.75, 1.0, f64::INFINITY];
        let mut checked = 0usize;
        for code in 0..7usize.pow(4) {
            let values = std::array::from_fn::<_, 4, _>(|i| palette[(code / 7usize.pow(i as u32)) % 7]);
            let actual = empirical_quantiles(&values, qs);
            for (i, quantile) in qs.iter().enumerate() {
                let expected = literal_quantile(&values, *quantile);
                assert_eq!(actual[i].map(f64::to_bits), expected.map(f64::to_bits));
                checked += 1;
            }
        }
        assert_eq!(empirical_quantiles(&[], qs), [None; 8]);
        println!("shared quantile sort: {checked} exact scalar bit comparisons");
    }
}
