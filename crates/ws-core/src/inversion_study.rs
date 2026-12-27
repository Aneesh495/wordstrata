//! Exact strict inversion counts for finite abstract integer words.
//! This isolated mathematical module does not inspect any real corpus.

/// Return strict inversions and the number of unequal unordered positions.
/// Equal labels do not contribute to either inversion direction.
/// The merge recurrence counts cross-inversions without enumerating pairs.
pub fn inversion_profile(symbols: &[i32]) -> Option<(u64, u64)> {
    if symbols.len() > 1_000_000 {
        return None;
    }
    fn sort_count(xs: &mut [i32], scratch: &mut [i32]) -> u64 {
        if xs.len() <= 1 {
            return 0;
        }
        let mid = xs.len() / 2;
        let (left, right) = xs.split_at_mut(mid);
        let (sl, sr) = scratch.split_at_mut(mid);
        let mut inv = sort_count(left, sl) + sort_count(right, sr);
        let (mut i, mut j) = (0, 0);
        for out in scratch.iter_mut() {
            if j == right.len() || (i < left.len() && left[i] <= right[j]) {
                *out = left[i];
                i += 1;
            } else {
                *out = right[j];
                j += 1;
                inv += (left.len() - i) as u64;
            }
        }
        xs.copy_from_slice(scratch);
        inv
    }
    let mut sorted = symbols.to_vec();
    let mut scratch = vec![0; sorted.len()];
    let inv = sort_count(&mut sorted, &mut scratch);
    let n = sorted.len() as u64;
    let mut unequal = n * n.saturating_sub(1) / 2;
    let mut start = 0;
    while start < sorted.len() {
        let mut end = start + 1;
        while end < sorted.len() && sorted[end] == sorted[start] {
            end += 1;
        }
        let m = (end - start) as u64;
        unequal -= m * (m - 1) / 2;
        start = end;
    }
    Some((inv, unequal))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inversion_profile_matches_literal_pairs_and_reversal() {
        for n in 0..=7 {
            for mut mask in 0..3usize.pow(n) {
                let word: Vec<i32> = (0..n)
                    .map(|_| {
                        let v = (mask % 3) as i32;
                        mask /= 3;
                        v
                    })
                    .collect();
                let (mut inv, mut unequal) = (0, 0);
                for (i, &a) in word.iter().enumerate() {
                    for &b in &word[i + 1..] {
                        inv += u64::from(a > b);
                        unequal += u64::from(a != b);
                    }
                }
                assert_eq!(inversion_profile(&word), Some((inv, unequal)));
                let reverse: Vec<_> = word.iter().copied().rev().collect();
                assert_eq!(inversion_profile(&reverse), Some((unequal - inv, unequal)));
            }
        }
        let word: Vec<i32> = (0..100_000).rev().collect();
        assert_eq!(inversion_profile(&word), Some((4_999_950_000, 4_999_950_000)));
        assert_eq!(inversion_profile(&[i32::MAX, i32::MIN]), Some((1, 1)));
        assert_eq!(inversion_profile(&[0; 12]), Some((0, 0)));
    }
}
