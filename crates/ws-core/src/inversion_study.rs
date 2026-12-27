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


#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExactDescentMoment {
    pub numerator: u128,
    pub denominator: u128,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DescentNullProfile {
    pub observed: usize,
    pub mean: ExactDescentMoment,
    pub variance: ExactDescentMoment,
}

fn reduced_moment(numerator: u128, denominator: u128) -> ExactDescentMoment {
    let (mut a, mut b) = (numerator, denominator);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    ExactDescentMoment { numerator: numerator / a, denominator: denominator / a }
}

/// Observed strict adjacent descents against a uniform permutation of the
/// same synthetic symbol multiset. Let P and T be the second and third
/// elementary symmetric sums of its multiplicities. Then E[D]=P/n and
/// Var[D]=(P^2-n*T)/(n^2*(n-1)). The latter combines overlapping adjacent
/// indicator pairs with disjoint pairs; it is not an independence model.
/// One scan computes P,T from the histogram without listing permutations.
/// The bound n<=1,000,000 keeps all intermediate integers below 2^128.
/// No p-value, normal approximation, or corpus inference is supplied.
pub fn descent_null_profile(symbols: &[i32]) -> Option<DescentNullProfile> {
    if symbols.len() > 1_000_000 {
        return None;
    }
    let observed = symbols.windows(2).filter(|w| w[0] > w[1]).count();
    let n = symbols.len() as u128;
    if n < 2 {
        return Some(DescentNullProfile {
            observed,
            mean: reduced_moment(0, 1),
            variance: reduced_moment(0, 1),
        });
    }
    let mut counts = std::collections::BTreeMap::<i32, u128>::new();
    for &symbol in symbols {
        *counts.entry(symbol).or_default() += 1;
    }
    let (mut seen, mut pairs, mut triples) = (0_u128, 0_u128, 0_u128);
    for m in counts.into_values() {
        triples += pairs * m;
        pairs += seen * m;
        seen += m;
    }
    Some(DescentNullProfile {
        observed,
        mean: reduced_moment(pairs, n),
        variance: reduced_moment(pairs * pairs - n * triples, n * n * (n - 1)),
    })
}

#[cfg(test)]
mod descent_null_tests {
    use super::*;

    fn words(counts: &mut [usize; 3], prefix: &mut Vec<i32>, out: &mut Vec<Vec<i32>>) {
        if counts.iter().all(|&x| x == 0) {
            out.push(prefix.clone());
            return;
        }
        for i in 0..counts.len() {
            if counts[i] != 0 {
                counts[i] -= 1;
                prefix.push(i as i32);
                words(counts, prefix, out);
                prefix.pop();
                counts[i] += 1;
            }
        }
    }

    #[test]
    fn exact_descent_null_matches_9841_literal_words() {
        let mut cases = 0;
        let mut total = 0;
        for a in 0..=8 {
            for b in 0..=8-a {
                for c in 0..=8-a-b {
                    let mut population = Vec::new();
                    words(&mut [a,b,c], &mut Vec::new(), &mut population);
                    let nwords = population.len() as u128;
                    let raw: Vec<_> = population.iter().map(|w|
                        w.windows(2).filter(|q| q[0] > q[1]).count() as u128).collect();
                    let s: u128 = raw.iter().sum();
                    let sq: u128 = raw.iter().map(|x| x*x).sum();
                    for (w, &observed) in population.iter().zip(&raw) {
                        let profile = descent_null_profile(w).unwrap();
                        assert_eq!(profile.observed as u128, observed);
                        assert_eq!(profile.mean.numerator * nwords, s * profile.mean.denominator);
                        assert_eq!(profile.variance.numerator * nwords*nwords,
                                   (sq*nwords-s*s) * profile.variance.denominator);
                    }
                    total += population.len();
                    cases += 1;
                }
            }
        }
        assert_eq!((cases, total), (165, 9841));
        let large: Vec<i32> = (0..100_000).rev().collect();
        let profile = descent_null_profile(&large).unwrap();
        assert_eq!(profile.observed, 99_999);
        assert_eq!(profile.mean, ExactDescentMoment { numerator: 99_999, denominator: 2 });
        assert_eq!(profile.variance, ExactDescentMoment { numerator: 100_001, denominator: 12 });
        assert_eq!(descent_null_profile(&[i32::MIN,i32::MAX]).unwrap().variance,
                   ExactDescentMoment { numerator: 1, denominator: 4 });
        assert_eq!(descent_null_profile(&[3;10]).unwrap().variance,
                   ExactDescentMoment { numerator: 0, denominator: 1 });
    }
}
