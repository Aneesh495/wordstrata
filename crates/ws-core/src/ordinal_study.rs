//! Standalone exact study of ordinal association over synthetic integer pairs.
//! Not a replacement for the corpus statistical API.

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PairTally {
    pub concordant: u64,
    pub discordant: u64,
    pub tie_x_only: u64,
    pub tie_y_only: u64,
    pub tie_both: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SignedSquare {
    pub sign: i8,
    pub numerator: u64,
    pub denominator: u64,
}

fn choose_two(n: usize) -> u64 {
    let n = n as u64;
    n * n.saturating_sub(1) / 2
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

impl PairTally {
    /// Exact signed square of Kendall tau-b; undefined if either axis is constant.
    /// The tally must originate from an accepted study input (at most 4096 rows).
    pub fn tau_b_squared(self) -> Option<SignedSquare> {
        let c = self.concordant;
        let d = self.discordant;
        let n = c.checked_add(d)?;
        let denominator = n.checked_add(self.tie_x_only)?.checked_mul(n.checked_add(self.tie_y_only)?)?;
        if denominator == 0 {
            return None;
        }
        let numerator = c.abs_diff(d).checked_mul(c.abs_diff(d))?;
        let common = gcd(numerator, denominator);
        Some(SignedSquare {
            sign: if c > d { 1 } else if c < d { -1 } else { 0 },
            numerator: numerator / common,
            denominator: denominator / common,
        })
    }
}

fn prefix(tree: &[u64], mut end: usize) -> u64 {
    let mut out = 0;
    while end != 0 {
        out += tree[end];
        end &= end - 1;
    }
    out
}

fn add(tree: &mut [u64], mut index: usize) {
    while index < tree.len() {
        tree[index] += 1;
        index += index & index.wrapping_neg();
    }
}

/// Exact O(n log n) tally. Equal-x batches are queried before inserting any
/// member of the batch, so neither x ties nor double ties count as ordered pairs.
pub fn pair_tally(rows: &[(i64, i64)]) -> Option<PairTally> {
    if rows.len() > 4096 {
        return None;
    }
    let mut sorted = rows.to_vec();
    sorted.sort_unstable();
    let mut ys: Vec<_> = rows.iter().map(|p| p.1).collect();
    ys.sort_unstable();
    let y_ties = ys.chunk_by(|a,b| a == b).map(|g| choose_two(g.len())).sum::<u64>();
    ys.dedup();
    let mut tree = vec![0; ys.len()+1];
    let mut tally = PairTally::default();
    let mut seen = 0u64;
    for group in sorted.chunk_by(|a,b| a.0 == b.0) {
        let both: u64 = group.chunk_by(|a,b| a.1 == b.1).map(|g| choose_two(g.len())).sum();
        tally.tie_both += both;
        tally.tie_x_only += choose_two(group.len()) - both;
        for &(_, y) in group {
            let rank = ys.binary_search(&y).ok()? + 1;
            tally.concordant += prefix(&tree, rank-1);
            tally.discordant += seen - prefix(&tree, rank);
        }
        for &(_, y) in group {
            add(&mut tree, ys.binary_search(&y).ok()?+1);
        }
        seen += group.len() as u64;
    }
    tally.tie_y_only = y_ties - tally.tie_both;
    Some(tally)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cmp::Ordering::{Equal, Less, Greater};

    pub(super) fn direct(rows: &[(i64,i64)]) -> PairTally {
        let mut t = PairTally::default();
        for i in 0..rows.len() {
            for j in i+1..rows.len() {
                match (rows[i].0.cmp(&rows[j].0), rows[i].1.cmp(&rows[j].1)) {
                    (Equal,Equal) => t.tie_both += 1,
                    (Equal,_) => t.tie_x_only += 1,
                    (_,Equal) => t.tie_y_only += 1,
                    (Less,Less) | (Greater,Greater) => t.concordant += 1,
                    _ => t.discordant += 1,
                }
            }
        }
        t
    }

    #[test]
    fn ordinal_tally_matches_all_6561_four_row_tie_patterns() {
        for code in 0..6561 {
            let mut v = code;
            let rows: Vec<_> = (0..4).map(|_| {
                let x = v%3-1; v/=3;
                let y = v%3-1; v/=3;
                (x,y)
            }).collect();
            let t = pair_tally(&rows).unwrap();
            assert_eq!(t,direct(&rows));
            assert_eq!(t.concordant+t.discordant+t.tie_x_only+t.tie_y_only+t.tie_both,6);
        }
    }

    #[test]
    fn ordinal_tau_b_exact_ties_extremes_and_bound() {
        let increasing = [(i64::MIN,-1),(0,0),(i64::MAX,1)];
        assert_eq!(pair_tally(&increasing).unwrap().tau_b_squared(),
            Some(SignedSquare { sign:1, numerator:1, denominator:1 }));
        let reverse = [(i64::MIN,1),(0,0),(i64::MAX,-1)];
        assert_eq!(pair_tally(&reverse).unwrap().tau_b_squared(),
            Some(SignedSquare { sign:-1, numerator:1, denominator:1 }));
        assert_eq!(pair_tally(&[(1,1),(1,2),(2,2)]).unwrap().tau_b_squared(),
            Some(SignedSquare { sign:1, numerator:1, denominator:4 }));
        assert_eq!(pair_tally(&[(1,1),(1,2)]).unwrap().tau_b_squared(),None);
        assert_eq!(pair_tally(&[]).unwrap(),PairTally::default());
        let large: Vec<_> = (0..4096).map(|i| (i/8, i%13)).collect();
        assert_eq!(pair_tally(&large).unwrap(),direct(&large));
        assert!(pair_tally(&vec![(0,0);4097]).is_none());
    }
}
