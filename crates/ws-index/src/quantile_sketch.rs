//! Streaming 1D centroid T-Digest quantile estimator over bounded memory.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Centroid {
    mean: f64,
    weight: f64,
}

/// Lightweight streaming T-Digest supporting accurate tail/median queries across arbitrary-scale metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamingTDigest {
    compression_delta: f64,
    centroids: Vec<Centroid>,
    total_weight: f64,
    min_val: f64,
    max_val: f64,
}

// Preserve finite convex combinations even when the endpoints have opposite signs.
fn interpolate(a: f64, b: f64, fraction: f64) -> f64 {
    let t = fraction.clamp(0.0, 1.0);
    // The span can lose the smaller endpoint before the fused multiply.
    // Preserve exact knots and round the combined midpoint only once.
    if t == 0.0 { return a; }
    if t == 1.0 { return b; }
    if t == 0.5 {
        let sum = a + b;
        return if sum.is_finite() { sum * 0.5 } else { a * 0.5 + b * 0.5 };
    }
    let span = b - a;
    if span.is_finite() {
        // Fuse the increment and endpoint, including subnormal ties.
        t.mul_add(span, a)
    } else {
        (1.0 - t) * a + t * b
    }
}

impl StreamingTDigest {
    pub fn new(compression_delta: f64) -> Self {
        Self {
            compression_delta: if compression_delta.is_nan() { 100.0 } else { compression_delta.clamp(10.0, 500.0) },
            centroids: Vec::new(),
            total_weight: 0.0,
            min_val: f64::INFINITY,
            max_val: f64::NEG_INFINITY,
        }
    }

    pub fn push(&mut self, value: f64, weight: f64) {
        if !value.is_finite() || !weight.is_finite() || weight <= 0.0 || !(self.total_weight + weight).is_finite() {
            return;
        }
        self.min_val = self.min_val.min(value);
        self.max_val = self.max_val.max(value);
        self.total_weight += weight;
        self.centroids.push(Centroid {
            mean: value,
            weight,
        });
        if (self.centroids.len() as f64) > self.compression_delta * 4.0 {
            self.compress();
        }
    }

    pub fn compress(&mut self) {
        if self.centroids.is_empty() {
            return;
        }
        self.centroids.sort_by(|a, b| {
            a.mean
                .partial_cmp(&b.mean)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let total = self.total_weight;
        let mut merged: Vec<Centroid> = Vec::with_capacity(self.centroids.len());
        let mut cur = self.centroids[0].clone();
        let mut cum_weight = 0.0f64;

        let max_bin_size = |q: f64, delta: f64| -> f64 {
            // Standard k1 scale derivative: 4 * q * (1 - q) / delta (high precision at tails)
            let q_c = q.clamp(1e-5, 1.0 - 1e-5);
            total * (4.0 * q_c * (1.0 - q_c) / delta).max(1e-4)
        };

        for next in self.centroids.iter().skip(1) {
            let q_mid = (cum_weight + cur.weight * 0.5) / total;
            let limit = max_bin_size(q_mid, self.compression_delta);
            if cur.weight + next.weight <= limit {
                let w_tot = cur.weight + next.weight;
                cur.mean = interpolate(cur.mean, next.mean, next.weight / w_tot);
                cur.weight = w_tot;
            } else {
                cum_weight += cur.weight;
                merged.push(cur);
                cur = next.clone();
            }
        }
        merged.push(cur);
        self.centroids = merged;
    }

    /// Estimates quantile `q` in `[0.0, 1.0]` using piecewise-linear midpoint interpolation.
    pub fn quantile(&mut self, q: f64) -> Option<f64> {
        if self.centroids.is_empty() || !q.is_finite() {
            return None;
        }
        self.compress();
        let qc = q.clamp(0.0, 1.0);
        if qc == 0.0 { return Some(self.min_val); }
        if qc == 1.0 { return Some(self.max_val); }
        if self.centroids.len() == 1 {
            return Some(self.centroids[0].mean);
        }
        let target = qc;
        let first = &self.centroids[0];
        let first_mid = (first.weight / self.total_weight) * 0.5;
        if target <= first_mid {
            return Some(interpolate(self.min_val, first.mean, target / first_mid));
        }
        let mut cum = first_mid;
        for w_pair in self.centroids.windows(2) {
            let left = &w_pair[0];
            let right = &w_pair[1];
            let delta = ((left.weight + right.weight) / self.total_weight) * 0.5;
            if delta > 0.0 && cum + delta >= target {
                let frac = (target - cum) / delta;
                return Some(interpolate(left.mean, right.mean, frac));
            }
            cum += delta;
        }
        let last = self.centroids.last().unwrap();
        let rem = 1.0 - cum;
        if rem <= 0.0 { return Some(last.mean); }
        Some(interpolate(last.mean, self.max_val, (target - cum) / rem))
    }

    pub fn count(&self) -> f64 {
        self.total_weight
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_weights_and_queries_preserve_the_sketch() {
        let mut d = StreamingTDigest::new(100.0);
        d.push(7.0, 2.0);
        for w in [f64::NAN, f64::INFINITY, -1.0, 0.0] {
            d.push(-100.0, w);
        }
        assert_eq!(d.count(), 2.0);
        assert_eq!(d.quantile(0.0), Some(7.0));
        assert_eq!(d.quantile(f64::NAN), None);
        assert_eq!(d.quantile(f64::INFINITY), None);
        let mut huge = StreamingTDigest::new(100.0);
        huge.push(1.0, 1e308);
        huge.push(2.0, 1e308);
        assert_eq!(huge.count(), 1e308);
        assert_eq!(huge.quantile(1.0), Some(1.0));
    }

    #[test]
    fn scale_and_opposite_sign_interpolation_are_finite() {
        for weight in [1.0, 1e-200, 1e200] {
            let mut d = StreamingTDigest::new(100.0);
            d.push(-1e308, weight);
            d.push(1e308, weight);
            assert_eq!(d.quantile(0.0), Some(-1e308));
            assert_eq!(d.quantile(0.5), Some(0.0));
            assert_eq!(d.quantile(1.0), Some(1e308));
        }
        assert!(interpolate(1e308, 1.1e308, 0.5).is_finite());
    }

    #[test]
    fn interpolation_rounds_subnormal_quarter_points_once() {
        let u = f64::from_bits(1);
        for a in -8..=8 {
            for b in a..=8 {
                for k in 1..8 {
                    let exact_units = (a * (8 - k) + b * k) as f64 / 8.0;
                    let expected = exact_units.round_ties_even() * u;
                    assert_eq!(interpolate(a as f64 * u, b as f64 * u, k as f64 / 8.0), expected);
                }
            }
        }
        assert_eq!(interpolate(1.0, 5.0, 0.25), 2.0);
    }

    #[test]
    fn centroid_knots_and_signed_midpoints_preserve_represented_endpoints() {
        let mut d = StreamingTDigest::new(100.0);
        d.push(-1e16, 1.0);
        d.push(1.0, 1.0);
        assert_eq!(d.quantile(0.25), Some(-1e16));
        assert_eq!(d.quantile(0.75), Some(1.0));
        assert_eq!(interpolate(-1e16, 1.0, 1.0), 1.0);
        assert_eq!(interpolate(1e16, 1.0, 1.0), 1.0);
        assert_eq!(interpolate(-1e16, 1e16 + 2.0, 0.5), 1.0);
        assert_eq!(interpolate(f64::MAX, f64::MAX, 0.5), f64::MAX);
        let mut symmetric = StreamingTDigest::new(100.0);
        symmetric.push(-1e16, 1.0);
        symmetric.push(1e16 + 2.0, 1.0);
        assert_eq!(symmetric.quantile(0.5), Some(1.0));
    }
}
