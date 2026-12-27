//! Exact lexicographic enumeration of finite +/-1 symbol strings with
//! a prescribed terminal sum and an upper prefix bound. Synthetic only.

#[derive(Debug)]
pub struct PrefixFamily {
    length: usize,
    endpoint: i32,
    ceiling: i32,
    table: Vec<Vec<u64>>,
}

impl PrefixFamily {
    /// At most 60 symbols, so all exact counts are bounded by 2^60.
    pub fn new(length: usize, endpoint: i32, ceiling: i32) -> Option<Self> {
        if length > 60 || ceiling < 0 {
            return None;
        }
        let n = length as i32;
        if endpoint < -n || endpoint > n || (endpoint+n)%2 != 0 {
            return None;
        }
        let ceiling = ceiling.min(n);
        let mut table = vec![vec![0u64; 2*length+1]; length+1];
        if endpoint <= ceiling {
            table[0][(endpoint+n) as usize] = 1;
        }
        for remaining in 1..=length {
            for balance in -n..=ceiling {
                let left = if balance > -n {
                    table[remaining-1][(balance-1+n) as usize]
                } else { 0 };
                let right = if balance < ceiling {
                    table[remaining-1][(balance+1+n) as usize]
                } else { 0 };
                table[remaining][(balance+n) as usize] = left + right;
            }
        }
        Some(Self { length, endpoint, ceiling, table })
    }

    fn completions(&self, remaining: usize, balance: i32) -> u64 {
        let n = self.length as i32;
        if balance < -n || balance > self.ceiling {
            0
        } else {
            self.table[remaining][(balance+n) as usize]
        }
    }

    pub fn count(&self) -> u64 {
        self.completions(self.length, 0)
    }

    /// Lexicographic order -1 before +1. Each skipped branch is counted
    /// by an exact table lookup instead of materializing all strings.
    pub fn unrank(&self, mut rank: u64) -> Option<Vec<i8>> {
        if rank >= self.count() {
            return None;
        }
        let mut balance = 0;
        let mut result = Vec::with_capacity(self.length);
        for remaining in (0..self.length).rev() {
            let left = self.completions(remaining, balance-1);
            if rank < left {
                balance -= 1;
                result.push(-1);
            } else {
                rank -= left;
                balance += 1;
                result.push(1);
            }
        }
        Some(result)
    }

    pub fn rank(&self, symbols: &[i8]) -> Option<u64> {
        if symbols.len() != self.length {
            return None;
        }
        let mut balance = 0;
        let mut rank = 0;
        for (i, symbol) in symbols.iter().copied().enumerate() {
            match symbol {
                -1 => balance -= 1,
                1 => {
                    rank += self.completions(self.length-i-1, balance-1);
                    balance += 1;
                }
                _ => return None,
            }
            if balance > self.ceiling {
                return None;
            }
        }
        (balance == self.endpoint).then_some(rank)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conditioned_prefix_rank_unrank_matches_literal_order() {
        let mut checked = 0;
        for n in 0..=9usize {
            for terminal in (-(n as i32)..=n as i32).step_by(2) {
                for bound in 0..=n as i32 {
                    let family = PrefixFamily::new(n, terminal, bound).unwrap();
                    let mut literal = Vec::new();
                    for mask in 0..(1usize<<n) {
                        let symbols: Vec<i8> = (0..n)
                            .map(|i| if (mask >> (n-1-i)) & 1 == 0 { -1 } else { 1 })
                            .collect();
                        let mut balance = 0;
                        let mut maximum = 0;
                        for &x in &symbols {
                            balance += i32::from(x);
                            maximum = maximum.max(balance);
                        }
                        if balance == terminal && maximum <= bound {
                            literal.push(symbols);
                        }
                    }
                    assert_eq!(family.count(),literal.len() as u64);
                    for (i,symbols) in literal.iter().enumerate() {
                        assert_eq!(family.rank(symbols),Some(i as u64));
                        assert_eq!(family.unrank(i as u64).as_ref(),Some(symbols));
                        checked += 1;
                    }
                    assert_eq!(family.unrank(family.count()),None);
                }
            }
        }
        assert!(checked > 1000);
        let balanced = PrefixFamily::new(16, 0, 0).unwrap();
        assert_eq!(balanced.count(),1430);
        assert_eq!(balanced.rank(&[1;16]),None);
        let large = PrefixFamily::new(60, 0, 60).unwrap();
        let middle = large.count()/2;
        assert_eq!(large.rank(&large.unrank(middle).unwrap()),Some(middle));
        assert!(PrefixFamily::new(4,1,2).is_none());
    }
}


/// Lexicographic fixed-sum family of labelled abstract digits with
/// coordinate-specific caps. At most 12 digits of cap 8 bound exact
/// multiplicities by 9^12; no corpus or lexical observations are used.
pub struct BoundedDigitFamily {
    caps: Vec<u8>,
    total: usize,
    suffix: Vec<Vec<u64>>,
}
impl BoundedDigitFamily {
    pub fn new(caps: &[u8], total: usize) -> Option<Self> {
        if caps.len() > 12 || caps.iter().any(|&c| c > 8)
            || total > caps.iter().map(|&c| usize::from(c)).sum() {
            return None;
        }
        let mut suffix = vec![vec![0; total + 1]; caps.len() + 1];
        suffix[caps.len()][0] = 1;
        for (i, &cap) in caps.iter().enumerate().rev() {
            let (left, right) = suffix.split_at_mut(i + 1);
            let next = &right[0];
            let row = &mut left[i];
            let mut value = 0;
            for (s, cell) in row.iter_mut().enumerate() {
                value += next[s];
                if s > usize::from(cap) {
                    value -= next[s - usize::from(cap) - 1];
                }
                *cell = value;
            }
        }
        Some(Self { caps: caps.to_vec(), total, suffix })
    }

    pub fn count(&self) -> u64 { self.suffix[0][self.total] }

    pub fn rank(&self, digits: &[u8]) -> Option<u64> {
        if digits.len() != self.caps.len() { return None; }
        let mut remainder = self.total;
        let mut rank = 0;
        for (i, (&digit, &cap)) in digits.iter().zip(&self.caps).enumerate() {
            if digit > cap || usize::from(digit) > remainder { return None; }
            for d in 0..usize::from(digit) {
                rank += self.suffix[i + 1][remainder - d];
            }
            remainder -= usize::from(digit);
        }
        (remainder == 0).then_some(rank)
    }

    pub fn unrank(&self, mut rank: u64) -> Option<Vec<u8>> {
        if rank >= self.count() { return None; }
        let mut remainder = self.total;
        let mut digits = Vec::with_capacity(self.caps.len());
        for (i, &cap) in self.caps.iter().enumerate() {
            let mut selected = None;
            for digit in 0..=cap.min(remainder as u8) {
                let mass = self.suffix[i + 1][remainder - usize::from(digit)];
                if rank < mass {
                    selected = Some(digit);
                    break;
                }
                rank -= mass;
            }
            let digit = selected?;
            digits.push(digit);
            remainder -= usize::from(digit);
        }
        (remainder == 0).then_some(digits)
    }
}

#[cfg(test)]
mod bounded_digit_tests {
    use super::*;

    fn all_words(caps: &[u8]) -> Vec<Vec<u8>> {
        if let Some((&cap, tail)) = caps.split_first() {
            let tails = all_words(tail);
            let mut out = Vec::new();
            for d in 0..=cap {
                for suffix in &tails {
                    let mut word = vec![d];
                    word.extend(suffix);
                    out.push(word);
                }
            }
            out
        } else { vec![vec![]] }
    }

    #[test]
    fn bounded_digit_conditioned_ordinals_match_literal_family_order() {
        let mut checked = 0;
        for n in 0..=4 {
            for caps in all_words(&vec![3; n]) {
                let words = all_words(&caps);
                let limit = caps.iter().map(|&c| usize::from(c)).sum::<usize>();
                for total in 0..=limit {
                    let expected: Vec<_> = words.iter().filter(|w|
                        w.iter().map(|&d| usize::from(d)).sum::<usize>() == total).collect();
                    let f = BoundedDigitFamily::new(&caps, total).unwrap();
                    assert_eq!(f.count(), expected.len() as u64);
                    for (i, word) in expected.iter().enumerate() {
                        assert_eq!(f.rank(word), Some(i as u64));
                        assert_eq!(f.unrank(i as u64).as_ref(), Some(*word));
                        checked += 1;
                    }
                    assert_eq!(f.unrank(f.count()), None);
                }
            }
        }
        assert_eq!(checked, 11111);
        let f = BoundedDigitFamily::new(&[8; 12], 48).unwrap();
        assert_eq!(f.count(), 12434998005);
        for r in [0, 1, f.count()/2, f.count()-2, f.count()-1] {
            assert_eq!(f.rank(&f.unrank(r).unwrap()), Some(r));
        }
        assert_eq!(f.unrank(f.count()), None);
        assert_eq!(f.rank(&[9; 12]), None);
        assert!(BoundedDigitFamily::new(&[9], 1).is_none());
    }
}


/// Exact lexicographic family of nonnegative balanced words with specified peaks.
/// A peak is a +1 immediately followed by -1. The finite cap bounds both work
/// and counts (at most 2^48 possible input words).
pub struct DyckPeakFamily {
    size: usize,
    peaks: usize,
    table: Vec<Vec<Vec<[u64; 2]>>>,
}

impl DyckPeakFamily {
    pub fn new(size: usize, peaks: usize) -> Option<Self> {
        if size > 24 || peaks > size {
            return None;
        }
        let mut table = vec![vec![vec![[0; 2]; peaks + 1]; size + 1]; 2 * size + 1];
        table[0][0][0] = [1, 1];
        for rem in 1..=2 * size {
            for balance in 0..=size {
                for k in 0..=peaks {
                    for last in 0..=1 {
                        let down = if balance > 0 && k >= last {
                            table[rem - 1][balance - 1][k - last][0]
                        } else {
                            0
                        };
                        let up = if balance < size {
                            table[rem - 1][balance + 1][k][1]
                        } else {
                            0
                        };
                        table[rem][balance][k][last] = down + up;
                    }
                }
            }
        }
        Some(Self { size, peaks, table })
    }

    pub fn count(&self) -> u64 {
        self.table[2 * self.size][0][self.peaks][0]
    }

    fn branch(
        &self,
        rem: usize,
        balance: usize,
        peaks: usize,
        last: usize,
        step: i8,
    ) -> Option<(usize, usize, usize, u64)> {
        let (height, left, next) = match step {
            -1 if balance > 0 => (balance - 1, peaks.checked_sub(last)?, 0),
            1 if balance < self.size => (balance + 1, peaks, 1),
            _ => return None,
        };
        Some((height, left, next, self.table[rem - 1][height][left][next]))
    }

    /// Lexicographic order uses -1 before +1.
    pub fn unrank(&self, mut ordinal: u64) -> Option<Vec<i8>> {
        if ordinal >= self.count() {
            return None;
        }
        let (mut balance, mut peaks, mut last) = (0, self.peaks, 0);
        let mut word = Vec::with_capacity(2 * self.size);
        for rem in (1..=2 * self.size).rev() {
            let mut chosen = None;
            for step in [-1, 1] {
                if let Some((h, k, next, mass)) = self.branch(rem, balance, peaks, last, step) {
                    if ordinal < mass {
                        chosen = Some((step, h, k, next));
                        break;
                    }
                    ordinal -= mass;
                }
            }
            let (step, h, k, next) = chosen?;
            word.push(step);
            (balance, peaks, last) = (h, k, next);
        }
        Some(word)
    }

    pub fn rank(&self, word: &[i8]) -> Option<u64> {
        if word.len() != 2 * self.size {
            return None;
        }
        let (mut balance, mut peaks, mut last) = (0, self.peaks, 0);
        let mut ordinal = 0;
        for (i, &step) in word.iter().enumerate() {
            let rem = word.len() - i;
            if step == 1 {
                if let Some((_, _, _, mass)) = self.branch(rem, balance, peaks, last, -1) {
                    ordinal += mass;
                }
            }
            let (h, k, next, mass) = self.branch(rem, balance, peaks, last, step)?;
            if mass == 0 {
                return None;
            }
            (balance, peaks, last) = (h, k, next);
        }
        (balance == 0 && peaks == 0).then_some(ordinal)
    }
}

#[cfg(test)]
mod dyck_peak_tests {
    use super::*;

    fn literals(size: usize, up: usize, down: usize, word: &mut Vec<i8>, groups: &mut [Vec<Vec<i8>>]) {
        if up == size && down == size {
            let peaks = word.windows(2).filter(|w| w[0] == 1 && w[1] == -1).count();
            groups[peaks].push(word.clone());
            return;
        }
        if down < up {
            word.push(-1);
            literals(size, up, down + 1, word, groups);
            word.pop();
        }
        if up < size {
            word.push(1);
            literals(size, up + 1, down, word, groups);
            word.pop();
        }
    }

    #[test]
    fn dyck_peak_ordinals_match_626_literal_words() {
        let mut checked = 0;
        for size in 0..=7 {
            let mut groups = vec![Vec::new(); size + 1];
            literals(size, 0, 0, &mut Vec::new(), &mut groups);
            for (peaks, group) in groups.iter().enumerate() {
                let family = DyckPeakFamily::new(size, peaks).unwrap();
                assert_eq!(family.count(), group.len() as u64);
                for (i, word) in group.iter().enumerate() {
                    assert_eq!(family.rank(word), Some(i as u64));
                    assert_eq!(family.unrank(i as u64), Some(word.clone()));
                    checked += 1;
                }
                assert_eq!(family.unrank(family.count()), None);
            }
        }
        assert_eq!(checked, 626);
        let hard = DyckPeakFamily::new(20, 10).unwrap();
        assert_eq!(hard.count(), 1_551_580_888);
        for rank in [0, 1, hard.count() / 2, hard.count() - 1] {
            assert_eq!(hard.rank(&hard.unrank(rank).unwrap()), Some(rank));
        }
        assert_eq!(hard.rank(&[1; 40]), None);
        assert!(DyckPeakFamily::new(25, 1).is_none());
    }
}
