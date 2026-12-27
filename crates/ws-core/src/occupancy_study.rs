//! Conditioned ordinals of finite artificial words over small integer labels.
//! This module has no corpus, external text, or operational input adapter.

use std::collections::BTreeMap;

const MAX_LENGTH: usize = 20;
const MAX_LABELS: usize = 8;

struct Counter {
    labels: usize,
    target: (usize, usize),
    memo: BTreeMap<(usize, usize, usize), u64>,
}

impl Counter {
    fn new(n: usize, labels: usize, occupied: usize, singleton: usize) -> Option<Self> {
        if n > MAX_LENGTH
            || !(1..=MAX_LABELS).contains(&labels)
            || occupied > labels
            || singleton > occupied
        {
            return None;
        }
        Some(Self {
            labels,
            target: (occupied, singleton),
            memo: BTreeMap::new(),
        })
    }

    fn mass(&mut self, remaining: usize, k: usize, s: usize) -> u64 {
        let key = (remaining, k, s);
        if let Some(&value) = self.memo.get(&key) {
            return value;
        }
        let value = if remaining == 0 {
            u64::from((k, s) == self.target)
        } else {
            let mut result = 0;
            if k < self.labels {
                result += (self.labels - k) as u64 * self.mass(remaining - 1, k + 1, s + 1);
            }
            if s > 0 {
                result += s as u64 * self.mass(remaining - 1, k, s - 1);
            }
            if k > s {
                result += (k - s) as u64 * self.mass(remaining - 1, k, s);
            }
            result
        };
        // Every state is bounded by 8^20, strictly below u64 capacity.
        self.memo.insert(key, value);
        value
    }
}

fn next(k: usize, s: usize, count: usize) -> (usize, usize) {
    match count {
        0 => (k + 1, s + 1),
        1 => (k, s - 1),
        _ => (k, s),
    }
}

/// Exact population of an occupancy/singleton class. Impossible classes
/// have zero mass; unsupported bounds are None.
pub fn occupancy_word_count(n: usize, labels: usize, k: usize, s: usize) -> Option<u64> {
    Some(Counter::new(n, labels, k, s)?.mass(n, 0, 0))
}

/// Zero-based lexicographic ordinal of an abstract label word in its
/// requested class. No ranking against a fitted distribution.
pub fn occupancy_word_rank(word: &[usize], labels: usize, k: usize, s: usize) -> Option<u64> {
    let mut counter = Counter::new(word.len(), labels, k, s)?;
    let mut hist = vec![0; labels];
    let (mut occupied, mut singleton, mut rank) = (0, 0, 0);
    for (i, &x) in word.iter().enumerate() {
        if x >= labels {
            return None;
        }
        for &count in &hist[..x] {
            let (a, b) = next(occupied, singleton, count);
            rank += counter.mass(word.len() - i - 1, a, b);
        }
        (occupied, singleton) = next(occupied, singleton, hist[x]);
        hist[x] += 1;
    }
    ((occupied, singleton) == (k, s)).then_some(rank)
}

/// Inverse ordinal computed from exact prefix block masses.
pub fn occupancy_word_unrank(
    n: usize,
    labels: usize,
    k: usize,
    s: usize,
    mut rank: u64,
) -> Option<Vec<usize>> {
    let mut counter = Counter::new(n, labels, k, s)?;
    if rank >= counter.mass(n, 0, 0) {
        return None;
    }
    let mut hist = vec![0; labels];
    let (mut occupied, mut singleton) = (0, 0);
    let mut word = Vec::with_capacity(n);
    for i in 0..n {
        let mut chosen = None;
        for (x, &count) in hist.iter().enumerate() {
            let (a, b) = next(occupied, singleton, count);
            let mass = counter.mass(n - i - 1, a, b);
            if rank < mass {
                chosen = Some((x, a, b));
                break;
            }
            rank -= mass;
        }
        let (x, a, b) = chosen?;
        word.push(x);
        hist[x] += 1;
        (occupied, singleton) = (a, b);
    }
    (rank == 0 && (occupied, singleton) == (k, s)).then_some(word)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conditioned_occupancy_ordinals_match_6688_literal_words() {
        let (mut words, mut classes) = (0, 0);
        for m in 1usize..=4 {
            for n in 0usize..=6 {
                let mut groups: BTreeMap<_, Vec<_>> = BTreeMap::new();
                for mut code in 0..m.pow(n as u32) {
                    let mut word = vec![0; n];
                    for x in word.iter_mut().rev() {
                        *x = code % m;
                        code /= m;
                    }
                    let mut hist = vec![0; m];
                    for &x in &word {
                        hist[x] += 1;
                    }
                    let k = hist.iter().filter(|&&x| x > 0).count();
                    let s = hist.iter().filter(|&&x| x == 1).count();
                    groups.entry((k, s)).or_default().push(word);
                }
                for ((k, s), group) in groups {
                    assert_eq!(occupancy_word_count(n, m, k, s), Some(group.len() as u64));
                    for (rank, word) in group.iter().enumerate() {
                        assert_eq!(occupancy_word_rank(word, m, k, s), Some(rank as u64));
                        assert_eq!(
                            occupancy_word_unrank(n, m, k, s, rank as u64),
                            Some(word.clone())
                        );
                        words += 1;
                    }
                    assert_eq!(occupancy_word_unrank(n, m, k, s, group.len() as u64), None);
                    classes += 1;
                }
            }
        }
        assert_eq!((words, classes), (6688, 70));
        let mass = occupancy_word_count(20, 8, 8, 2).unwrap();
        assert_eq!(mass, 255_180_686_080_320_000);
        for ordinal in [0, 1, mass / 2, mass - 2, mass - 1] {
            let word = occupancy_word_unrank(20, 8, 8, 2, ordinal).unwrap();
            assert_eq!(occupancy_word_rank(&word, 8, 8, 2), Some(ordinal));
        }
        assert_eq!(occupancy_word_count(1, 2, 1, 0), Some(0));
        assert_eq!(occupancy_word_rank(&[0, 2], 2, 2, 2), None);
        assert_eq!(occupancy_word_rank(&[0, 0], 2, 2, 2), None);
        assert_eq!(occupancy_word_count(21, 8, 8, 2), None);
        assert_eq!(occupancy_word_count(1, 0, 0, 0), None);
    }
}
