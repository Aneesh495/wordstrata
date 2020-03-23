//! Bounded telemetry containers: logarithmic latency histograms, ring audit logs,
//! and strict memory budget guards for predictable serving latency.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const BUCKET_BOUNDS_US: [u64; 18] = [
    100, 250, 500, 1_000, 2_000, 5_000, 10_000, 20_000, 35_000, 50_000, 75_000, 100_000, 150_000,
    200_000, 350_000, 500_000, 1_000_000, u64::MAX,
];

/// Summary percentiles extracted from a [`LatencyHistogram`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatencySnapshot {
    pub count: u64,
    pub mean_us: f64,
    pub p50_us: u64,
    pub p95_us: u64,
    pub p99_us: u64,
    pub max_us: u64,
    pub min_us: u64,
}

/// Fixed-memory 18-bucket latency histogram avoiding unbounded sample retention.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LatencyHistogram {
    buckets: [u64; 18],
    count: u64,
    sum_us: u128,
    min_us: u64,
    max_us: u64,
}

impl Default for LatencyHistogram {
    fn default() -> Self {
        Self::new()
    }
}

impl LatencyHistogram {
    pub fn new() -> Self {
        Self {
            buckets: [0; 18],
            count: 0,
            sum_us: 0,
            min_us: u64::MAX,
            max_us: 0,
        }
    }

    pub fn record_us(&mut self, us: u64) {
        let idx = BUCKET_BOUNDS_US
            .iter()
            .position(|&bound| us <= bound)
            .unwrap_or(BUCKET_BOUNDS_US.len() - 1);
        self.buckets[idx] += 1;
        self.count += 1;
        self.sum_us += us as u128;
        if us < self.min_us {
            self.min_us = us;
        }
        if us > self.max_us {
            self.max_us = us;
        }
    }

    pub fn percentile_us(&self, q: f64) -> u64 {
        if self.count == 0 {
            return 0;
        }
        let target = ((self.count as f64) * q.clamp(0.0, 1.0)).ceil().max(1.0) as u64;
        let mut cum = 0u64;
        for (i, &c) in self.buckets.iter().enumerate() {
            cum += c;
            if cum >= target {
                let bound = BUCKET_BOUNDS_US[i];
                return if bound == u64::MAX {
                    self.max_us
                } else {
                    bound.min(self.max_us.max(1))
                };
            }
        }
        self.max_us
    }

    pub fn snapshot(&self) -> LatencySnapshot {
        if self.count == 0 {
            return LatencySnapshot {
                count: 0,
                mean_us: 0.0,
                p50_us: 0,
                p95_us: 0,
                p99_us: 0,
                max_us: 0,
                min_us: 0,
            };
        }
        LatencySnapshot {
            count: self.count,
            mean_us: (self.sum_us as f64) / (self.count as f64),
            p50_us: self.percentile_us(0.50),
            p95_us: self.percentile_us(0.95),
            p99_us: self.percentile_us(0.99),
            max_us: self.max_us,
            min_us: self.min_us,
        }
    }

    pub fn merge(&mut self, other: &Self) {
        for (dst, src) in self.buckets.iter_mut().zip(other.buckets.iter()) {
            *dst += *src;
        }
        self.count += other.count;
        self.sum_us += other.sum_us;
        if other.count > 0 {
            self.min_us = self.min_us.min(other.min_us);
            self.max_us = self.max_us.max(other.max_us);
        }
    }
}

/// Bounded chronological ring buffer retaining only the latest `capacity` audit entries.
#[derive(Debug, Clone)]
pub struct RingAuditLog<T> {
    capacity: usize,
    items: VecDeque<T>,
    total_pushed: u64,
}

impl<T> RingAuditLog<T> {
    pub fn with_capacity(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            items: VecDeque::with_capacity(cap),
            total_pushed: 0,
        }
    }

    pub fn push(&mut self, item: T) {
        if self.items.len() == self.capacity {
            self.items.pop_front();
        }
        self.items.push_back(item);
        self.total_pushed += 1;
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn total_pushed(&self) -> u64 {
        self.total_pushed
    }

    pub fn recent(&self, limit: usize) -> Vec<&T> {
        self.items.iter().rev().take(limit).collect()
    }
}

/// Status snapshot emitted by [`MemoryBudgetGuard`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryBudgetStatus {
    pub current_bytes: usize,
    pub soft_limit_bytes: usize,
    pub hard_limit_bytes: usize,
    pub evictions_triggered: u64,
    pub over_soft_limit: bool,
}

/// Tracks active resident cache footprint against configured soft/hard limits.
#[derive(Debug, Clone)]
pub struct MemoryBudgetGuard {
    soft_limit_bytes: usize,
    hard_limit_bytes: usize,
    current_bytes: usize,
    evictions_triggered: u64,
}

impl MemoryBudgetGuard {
    pub fn new(soft_limit_bytes: usize, hard_limit_bytes: usize) -> Self {
        let soft = soft_limit_bytes.max(1024);
        let hard = hard_limit_bytes.max(soft);
        Self {
            soft_limit_bytes: soft,
            hard_limit_bytes: hard,
            current_bytes: 0,
            evictions_triggered: 0,
        }
    }

    pub fn try_reserve(&mut self, bytes: usize) -> bool {
        if self.current_bytes.saturating_add(bytes) > self.hard_limit_bytes {
            return false;
        }
        self.current_bytes += bytes;
        true
    }

    pub fn release(&mut self, bytes: usize) {
        self.current_bytes = self.current_bytes.saturating_sub(bytes);
    }

    pub fn record_eviction(&mut self, freed_bytes: usize) {
        self.release(freed_bytes);
        self.evictions_triggered += 1;
    }

    pub fn should_evict(&self) -> bool {
        self.current_bytes > self.soft_limit_bytes
    }

    pub fn status(&self) -> MemoryBudgetStatus {
        MemoryBudgetStatus {
            current_bytes: self.current_bytes,
            soft_limit_bytes: self.soft_limit_bytes,
            hard_limit_bytes: self.hard_limit_bytes,
            evictions_triggered: self.evictions_triggered,
            over_soft_limit: self.should_evict(),
        }
    }
}
