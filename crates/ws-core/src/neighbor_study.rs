//! Exact equal-neighbor null moments over abstract fixed-multiplicity words.
//! No source corpus, token normalization or production data is consulted.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExactNeighborMoment {
    pub numerator: u128,
    pub denominator: u128,
}

fn ratio(numerator: u128, denominator: u128) -> ExactNeighborMoment {
    let (mut a, mut b) = (numerator, denominator);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    ExactNeighborMoment { numerator: numerator / a, denominator: denominator / a }
}

fn falling(n: u128, k: u128) -> u128 {
    (0..k).map(|i| n.saturating_sub(i)).product()
}

/// For edge indicators, neighboring edges share a position; other edge
/// pairs use four distinct positions. Contracting each pattern gives the
/// exact second factorial moment (2 B + C)/(n(n-1)), where
/// A=sum(c)_2, B=sum(c)_3, C=sum(c)_4 + A²-sum((c)_2²).
/// Return the exact mean and variance, not a binomial independence model.
pub fn equal_neighbor_null_moments(counts: &[u32]) -> Option<(ExactNeighborMoment, ExactNeighborMoment)> {
    let n = counts.iter().map(|&x| u128::from(x)).sum::<u128>();
    if counts.len() > 16 || n > 128 {
        return None;
    }
    if n < 2 {
        return Some((ratio(0, 1), ratio(0, 1)));
    }
    let a = counts.iter().map(|&x| falling(u128::from(x), 2)).sum::<u128>();
    let b = counts.iter().map(|&x| falling(u128::from(x), 3)).sum::<u128>();
    let same_four = counts.iter().map(|&x| falling(u128::from(x), 4)).sum::<u128>();
    let squares = counts.iter().map(|&x| falling(u128::from(x), 2).pow(2)).sum::<u128>();
    let c = same_four + a * a - squares;
    let variance_numerator = a * n * (n - 1) + (2*b+c)*n - a*a*(n-1);
    Some((ratio(a, n), ratio(variance_numerator, n*n*(n-1))))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn literal(counts: &mut [u32], prior: usize, neighbors: u128,
               mass: &mut u128, sum: &mut u128, squares: &mut u128) {
        if counts.iter().all(|&x| x == 0) {
            *mass += 1;
            *sum += neighbors;
            *squares += neighbors * neighbors;
            return;
        }
        for i in 0..counts.len() {
            if counts[i] > 0 {
                counts[i] -= 1;
                literal(counts, i, neighbors + u128::from(i == prior), mass, sum, squares);
                counts[i] += 1;
            }
        }
    }

    #[test]
    fn equal_neighbor_null_moments_match_52657_literal_words() {
        let (mut words, mut populations) = (0, 0);
        for a in 0..=3 { for b in 0..=3 { for c in 0..=3 { for d in 0..=3 {
            if a+b+c+d > 8 { continue; }
            let (mut mass, mut sum, mut squares) = (0, 0, 0);
            let counts = [a,b,c,d];
            literal(&mut counts.clone(), usize::MAX, 0, &mut mass, &mut sum, &mut squares);
            let expected = (ratio(sum, mass), ratio(squares*mass-sum*sum, mass*mass));
            assert_eq!(equal_neighbor_null_moments(&counts), Some(expected));
            words += mass;
            populations += 1;
        }}}}
        assert_eq!((words,populations), (52657,221));
        assert_eq!(equal_neighbor_null_moments(&[12,6,6]), Some((ratio(8,1),ratio(102,23))));
        assert_eq!(equal_neighbor_null_moments(&[10,10,4]), Some((ratio(8,1),ratio(110,23))));
        assert_eq!(equal_neighbor_null_moments(&[8,8,8]), Some((ratio(7,1),ratio(112,23))));
        assert_eq!(equal_neighbor_null_moments(&[128]), Some((ratio(127,1),ratio(0,1))));
        assert!(equal_neighbor_null_moments(&[129]).is_none());
        assert!(equal_neighbor_null_moments(&[0;17]).is_none());
    }
}
