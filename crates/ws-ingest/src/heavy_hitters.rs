//! Deterministic streaming Misra-Gries heavy-hitter summary for out-of-lexicon forms.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Bounded-memory Misra-Gries frequent-items sketch tracking out-of-lexicon tokens
/// (neologisms, OCR artifacts, foreign terms) without unbounded hash tables.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MisraGriesSketch {
    capacity_k: usize,
    total_mass: u64,
    counters: BTreeMap<String, u64>,
    decrement_rounds: u64,
}

/// Top frequent unindexed surface reported at stream completion.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeavyHitterEntry {
    pub surface: String,
    pub lower_bound_count: u64,
    pub upper_bound_count: u64,
}

impl MisraGriesSketch {
    pub fn new(capacity_k: usize) -> Self {
        Self {
            capacity_k: capacity_k.max(4),
            total_mass: 0,
            counters: BTreeMap::new(),
            decrement_rounds: 0,
        }
    }

    pub fn observe(&mut self, token: &str, count: u64) {
        if count == 0 || token.is_empty() {
            return;
        }
        self.total_mass = self.total_mass.saturating_add(count);
        if let Some(cur) = self.counters.get_mut(token) {
            *cur = cur.saturating_add(count);
            return;
        }
        if self.counters.len() < self.capacity_k - 1 {
            self.counters.insert(token.to_string(), count);
            return;
        }
        // Standard Misra-Gries weighted step-down
        let min_existing = self.counters.values().copied().min().unwrap_or(0);
        let delta = count.min(min_existing);
        if delta > 0 {
            self.decrement_rounds = self.decrement_rounds.saturating_add(delta);
            let mut empty = Vec::new();
            for (k, v) in self.counters.iter_mut() {
                *v -= delta;
                if *v == 0 {
                    empty.push(k.clone());
                }
            }
            for k in empty {
                self.counters.remove(&k);
            }
        }
        let rem = count.saturating_sub(delta);
        if rem > 0 && self.counters.len() < self.capacity_k - 1 {
            self.counters.insert(token.to_string(), rem);
        }
    }

    /// Merges another Misra-Gries summary into `self` preserving additive bounds.
    pub fn merge_from(&mut self, other: &Self) {
        for (k, &v) in &other.counters {
            self.observe(k, v);
        }
        self.total_mass = self.total_mass.saturating_add(other.total_mass.saturating_sub(other.counters.values().sum()));
    }

    pub fn total_mass(&self) -> u64 {
        self.total_mass
    }

    /// Returns top-`n` estimated unindexed surfaces with guaranteed `[lower, upper]` frequency bounds.
    pub fn top_k(&self, n: usize) -> Vec<HeavyHitterEntry> {
        let err_slack = self.total_mass / (self.capacity_k as u64);
        let mut entries: Vec<HeavyHitterEntry> = self
            .counters
            .iter()
            .map(|(k, &v)| HeavyHitterEntry {
                surface: k.clone(),
                lower_bound_count: v,
                upper_bound_count: v.saturating_add(err_slack),
            })
            .collect();
        entries.sort_by(|a, b| {
            b.lower_bound_count
                .cmp(&a.lower_bound_count)
                .then_with(|| a.surface.cmp(&b.surface))
        });
        entries.truncate(n);
        entries
    }
}
