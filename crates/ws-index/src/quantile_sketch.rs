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

impl StreamingTDigest {
    pub fn new(compression_delta: f64) -> Self {
        Self {
            compression_delta: compression_delta.clamp(10.0, 500.0),
            centroids: Vec::new(),
            total_weight: 0.0,
            min_val: f64::INFINITY,
            max_val: f64::NEG_INFINITY,
        }
    }

    pub fn push(&mut self, value: f64, weight: f64) {
        if !value.is_finite() || weight <= 0.0 {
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
        let total = self.total_weight.max(1e-12);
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
                cur.mean = (cur.mean * cur.weight + next.mean * next.weight) / w_tot;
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
        if self.centroids.is_empty() {
            return None;
        }
        self.compress();
        let qc = q.clamp(0.0, 1.0);
        if self.centroids.len() == 1 {
            return Some(self.centroids[0].mean);
        }
        let target = qc * self.total_weight;
        let first = &self.centroids[0];
        if target <= first.weight * 0.5 {
            let frac = target / (first.weight * 0.5).max(1e-12);
            return Some(self.min_val + frac * (first.mean - self.min_val));
        }
        let mut cum = first.weight * 0.5;
        for w_pair in self.centroids.windows(2) {
            let left = &w_pair[0];
            let right = &w_pair[1];
            let delta = (left.weight + right.weight) * 0.5;
            if cum + delta >= target {
                let frac = (target - cum) / delta.max(1e-12);
                return Some(left.mean + frac * (right.mean - left.mean));
            }
            cum += delta;
        }
        let last = self.centroids.last().unwrap();
        let rem = (self.total_weight - cum).max(1e-12);
        let frac = ((target - cum) / rem).clamp(0.0, 1.0);
        Some(last.mean + frac * (self.max_val - last.mean))
    }

    pub fn count(&self) -> f64 {
        self.total_weight
    }
}
