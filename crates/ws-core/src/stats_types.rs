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

/// Computes linear-interpolated empirical quantile `q` in `[0.0, 1.0]` without mutating caller slice.
pub fn empirical_quantile(values: &[f64], q: f64) -> Option<f64> {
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
        Some(clean[lo] * (1.0 - frac) + clean[hi] * frac)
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
