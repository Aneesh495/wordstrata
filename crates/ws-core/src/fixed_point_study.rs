//! Exact conditioned ordinals for abstract finite permutations of integer labels.
//! No corpus records or ordinary token processing are involved.

const LIMIT: usize = 12;

fn factorial(n: usize) -> i64 {
    (1..=n as i64).product()
}

fn choose(n: usize, k: usize) -> i64 {
    factorial(n) / (factorial(k) * factorial(n - k))
}

// Remaining positions are pos..n. A fixed pair is available exactly when
// its label remains unused. Inclusion-exclusion excludes extra fixed pairs.
fn completion_mass(available: u16, pos: usize, k: usize) -> u64 {
    let m = available.count_ones() as usize;
    let eligible = (available >> pos).count_ones() as usize;
    if k > eligible {
        return 0;
    }
    let sum: i64 = (0..=eligible - k)
        .map(|j| {
            let term = choose(eligible - k, j) * factorial(m - k - j);
            if j % 2 == 0 {
                term
            } else {
                -term
            }
        })
        .sum();
    (choose(eligible, k) * sum) as u64
}

/// Count permutations of n distinct labels with exactly k fixed positions.
pub fn fixed_point_count(n: usize, k: usize) -> Option<u64> {
    if n > LIMIT || k > n {
        return None;
    }
    Some(completion_mass((1u16 << n) - 1, 0, k))
}

/// Zero-based lexicographic ordinal in the class with exactly k fixed points.
pub fn fixed_point_rank(word: &[usize], mut k: usize) -> Option<u64> {
    let n = word.len();
    fixed_point_count(n, k)?;
    let mut available = (1u16 << n) - 1;
    let mut rank = 0;
    for (pos, &symbol) in word.iter().enumerate() {
        if symbol >= n || available & (1 << symbol) == 0 {
            return None;
        }
        for smaller in 0..symbol {
            let bit = 1u16 << smaller;
            if available & bit != 0 {
                if let Some(left) = k.checked_sub(usize::from(smaller == pos)) {
                    rank += completion_mass(available ^ bit, pos + 1, left);
                }
            }
        }
        k = k.checked_sub(usize::from(symbol == pos))?;
        available ^= 1 << symbol;
    }
    (k == 0).then_some(rank)
}

/// Inverse ordinal, rejecting absent ranks and dimensions beyond the study.
pub fn fixed_point_unrank(n: usize, mut k: usize, mut rank: u64) -> Option<Vec<usize>> {
    if rank >= fixed_point_count(n, k)? {
        return None;
    }
    let mut available = (1u16 << n) - 1;
    let mut word = Vec::with_capacity(n);
    for pos in 0..n {
        let mut chosen = None;
        for symbol in 0..n {
            let bit = 1u16 << symbol;
            if available & bit == 0 {
                continue;
            }
            if let Some(left) = k.checked_sub(usize::from(symbol == pos)) {
                let mass = completion_mass(available ^ bit, pos + 1, left);
                if rank < mass {
                    chosen = Some((symbol, left));
                    break;
                }
                rank -= mass;
            }
        }
        let (symbol, left) = chosen?;
        word.push(symbol);
        k = left;
        available ^= 1 << symbol;
    }
    Some(word)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn literals(n: usize, prefix: &mut Vec<usize>, groups: &mut [Vec<Vec<usize>>]) {
        if prefix.len() == n {
            let k = prefix.iter().enumerate().filter(|&(i, x)| i == *x).count();
            groups[k].push(prefix.clone());
            return;
        }
        for x in 0..n {
            if !prefix.contains(&x) {
                prefix.push(x);
                literals(n, prefix, groups);
                prefix.pop();
            }
        }
    }

    #[test]
    fn fixed_point_ordinals_match_874_literal_permutations() {
        let mut total = 0;
        for n in 0..=6 {
            let mut groups = vec![Vec::new(); n + 1];
            literals(n, &mut Vec::new(), &mut groups);
            for (k, group) in groups.iter().enumerate() {
                assert_eq!(fixed_point_count(n, k), Some(group.len() as u64));
                assert_eq!(fixed_point_unrank(n, k, group.len() as u64), None);
                for (rank, word) in group.iter().enumerate() {
                    assert_eq!(fixed_point_rank(word, k), Some(rank as u64));
                    assert_eq!(fixed_point_unrank(n, k, rank as u64), Some(word.clone()));
                    total += 1;
                }
            }
        }
        assert_eq!(total, 874);
        let mass = fixed_point_count(12, 3).unwrap();
        assert_eq!(mass, 29_369_120);
        for rank in [0, 1, mass / 2, mass - 2, mass - 1] {
            let word = fixed_point_unrank(12, 3, rank).unwrap();
            assert_eq!(fixed_point_rank(&word, 3), Some(rank));
        }
        assert_eq!(fixed_point_rank(&[0, 0], 1), None);
        assert_eq!(fixed_point_rank(&[0, 2], 1), None);
        assert_eq!(fixed_point_rank(&[0, 1], 0), None);
        assert_eq!(fixed_point_count(13, 0), None);
    }
}
