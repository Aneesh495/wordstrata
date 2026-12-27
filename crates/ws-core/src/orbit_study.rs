//! Exact dihedral orbits of bounded abstract integer-symbol words.
//! No real corpus, token stream, or operational data is used.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WordOrbit {
    pub representative: Vec<i32>,
    pub rotation_period: usize,
    pub dihedral_size: usize,
    pub reflection_symmetric: bool,
}

/// Find the lexicographically least rotating view, without allocating
/// every rotated word.
fn minimal_rotation(word: &[i32]) -> Vec<i32> {
    let n = word.len();
    let best = (0..n)
        .min_by(|&a, &b| {
            (0..n).map(|i| word[(a + i) % n])
                .cmp((0..n).map(|i| word[(b + i) % n]))
        })
        .unwrap();
    (0..n).map(|i| word[(best + i) % n]).collect()
}

/// KMP border length identifies the least complete repeating block.
fn period(word: &[i32]) -> usize {
    let n = word.len();
    let mut prefix = vec![0usize; n];
    for i in 1..n {
        let mut k = prefix[i - 1];
        while k > 0 && word[i] != word[k] {
            k = prefix[k - 1];
        }
        if word[i] == word[k] {
            k += 1;
        }
        prefix[i] = k;
    }
    let candidate = n - prefix[n - 1];
    if n % candidate == 0 { candidate } else { n }
}

/// A rotation orbit has exactly p members, where p is the least period.
/// Its reversed orbit either coincides with it or is entirely disjoint.
pub fn word_orbit(word: &[i32]) -> Option<WordOrbit> {
    if word.is_empty() || word.len() > 256 {
        return None;
    }
    let forward = minimal_rotation(word);
    let reversed: Vec<_> = word.iter().copied().rev().collect();
    let backward = minimal_rotation(&reversed);
    let reflection_symmetric = forward == backward;
    let rotation_period = period(word);
    Some(WordOrbit {
        representative: forward.min(backward),
        rotation_period,
        dihedral_size: if reflection_symmetric { rotation_period } else { 2 * rotation_period },
        reflection_symmetric,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    fn literal_rotations(word: &[i32]) -> BTreeSet<Vec<i32>> {
        (0..word.len()).map(|i| {
            word[i..].iter().chain(&word[..i]).copied().collect()
        }).collect()
    }

    #[test]
    fn orbit_representatives_and_period_match_literal_rotations() {
        let mut checked = 0;
        for (alphabet, limit) in [(2usize, 10u32), (3usize, 7u32)] {
            for n in 1..=limit {
                for mut mask in 0..alphabet.pow(n) {
                    let word: Vec<_> = (0..n).map(|_| {
                        let v = (mask % alphabet) as i32;
                        mask /= alphabet;
                        v
                    }).collect();
                    let forward = literal_rotations(&word);
                    let reverse: Vec<_> = word.iter().copied().rev().collect();
                    let backward = literal_rotations(&reverse);
                    let union: BTreeSet<_> = forward.union(&backward).cloned().collect();
                    let actual = word_orbit(&word).unwrap();
                    assert_eq!(actual.representative, *union.first().unwrap());
                    assert_eq!(actual.rotation_period, forward.len());
                    assert_eq!(actual.dihedral_size, union.len());
                    assert_eq!(actual.reflection_symmetric, forward == backward);
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 5325);
        assert_eq!(word_orbit(&[9; 256]).unwrap().rotation_period, 1);
        assert_eq!(word_orbit(&[0,1,2]).unwrap().dihedral_size, 6);
        assert!(word_orbit(&[]).is_none());
        assert!(word_orbit(&[0;257]).is_none());
    }
}
