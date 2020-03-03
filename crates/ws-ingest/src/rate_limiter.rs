//! Token-bucket network pacing & bounded exponential-backoff retry scheduler.

use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};

/// Deterministic token-bucket pacer capping concurrent download burst rates against public hosts.
#[derive(Debug, Clone)]
pub struct TokenBucketPacer {
    capacity: f64,
    tokens: f64,
    refill_per_sec: f64,
    last_refill: Instant,
    total_grants: u64,
    total_sleep_millis: u64,
}

/// Structured exponential retry backoff configuration with deterministic full jitter.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RetryScheduleConfig {
    pub max_retries: usize,
    pub base_delay_millis: u64,
    pub max_delay_millis: u64,
}

impl Default for RetryScheduleConfig {
    fn default() -> Self {
        Self {
            max_retries: 4,
            base_delay_millis: 400,
            max_delay_millis: 15_000,
        }
    }
}

impl RetryScheduleConfig {
    /// Computes deterministic pseudo-jittered delay duration in milliseconds for `attempt`.
    pub fn backoff_delay_ms(self, attempt: usize, seed_salt: u64) -> u64 {
        let exp = 1u64.checked_shl((attempt as u32).min(10)).unwrap_or(1024);
        let ceiling = self
            .base_delay_millis
            .saturating_mul(exp)
            .min(self.max_delay_millis);
        if ceiling == 0 {
            return 0;
        }
        // SplitMix64 hash mixing for reproducible, lock-free jitter in [0.5 * ceil, ceil]
        let mut x = seed_salt ^ ((attempt as u64).wrapping_mul(0x9e3779b97f4a7c15));
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^= x >> 31;
        let half = ceiling / 2;
        half + (x % half.max(1))
    }
}

impl TokenBucketPacer {
    pub fn new(capacity: f64, refill_per_sec: f64) -> Self {
        let cap = capacity.max(1.0);
        Self {
            capacity: cap,
            tokens: cap,
            refill_per_sec: refill_per_sec.max(0.1),
            last_refill: Instant::now(),
            total_grants: 0,
            total_sleep_millis: 0,
        }
    }

    pub fn try_acquire(&mut self, cost: f64) -> bool {
        let now = Instant::now();
        let elapsed = now.duration_since(self.last_refill).as_secs_f64();
        self.tokens = (self.tokens + elapsed * self.refill_per_sec).min(self.capacity);
        self.last_refill = now;
        if self.tokens >= cost {
            self.tokens -= cost;
            self.total_grants += 1;
            true
        } else {
            false
        }
    }

    /// Computes wait duration needed before `cost` tokens become available without blocking IO callers.
    pub fn deficit_duration(&mut self, cost: f64) -> Duration {
        let now = Instant::now();
        let elapsed = now.duration_since(self.last_refill).as_secs_f64();
        self.tokens = (self.tokens + elapsed * self.refill_per_sec).min(self.capacity);
        self.last_refill = now;
        if self.tokens >= cost {
            self.tokens -= cost;
            self.total_grants += 1;
            Duration::ZERO
        } else {
            let needed = cost - self.tokens;
            let secs = needed / self.refill_per_sec;
            let dur = Duration::from_secs_f64(secs.max(0.0));
            self.total_sleep_millis += dur.as_millis() as u64;
            self.tokens = 0.0;
            dur
        }
    }

    pub fn telemetry(&self) -> (u64, u64) {
        (self.total_grants, self.total_sleep_millis)
    }
}
