//! Exact periodicity of finite synthetic symbol sequences.
//! A finite period need not divide the length or describe unseen symbols.

/// All positive periods, including the length (the vacuous period).
/// Uses the border chain of a prefix-function table, not quadratic scans.
pub fn finite_symbol_periods<T: Eq>(symbols: &[T]) -> Vec<usize> {
    let n = symbols.len();
    if n == 0 {
        return Vec::new();
    }
    let mut prefix = vec![0; n];
    for i in 1..n {
        let mut k = prefix[i - 1];
        while k > 0 && symbols[i] != symbols[k] {
            k = prefix[k - 1];
        }
        if symbols[i] == symbols[k] {
            k += 1;
        }
        prefix[i] = k;
    }
    let mut periods = Vec::new();
    let mut border = prefix[n - 1];
    while border > 0 {
        periods.push(n - border);
        border = prefix[border - 1];
    }
    periods.push(n);
    periods
}

/// Length of the shortest block whose whole-number repetition produces
/// the given finite sequence; differs from the shortest partial period.
pub fn whole_repeat_block<T: Eq>(symbols: &[T]) -> Option<usize> {
    finite_symbol_periods(symbols)
        .into_iter()
        .find(|&period| symbols.len() % period == 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_symbol_periods_match_literal_binary_words() {
        for n in 1..=12 {
            for mask in 0..(1usize << n) {
                let symbols: Vec<_> = (0..n).map(|i| (mask >> i) & 1).collect();
                let literal: Vec<_> = (1..=n)
                    .filter(|&p| (0..n - p).all(|i| symbols[i] == symbols[i + p]))
                    .collect();
                assert_eq!(finite_symbol_periods(&symbols), literal);
                assert_eq!(
                    whole_repeat_block(&symbols),
                    literal.iter().copied().find(|p| n % p == 0)
                );
            }
        }
        assert_eq!(finite_symbol_periods::<u8>(&[]), vec![]);
        assert_eq!(whole_repeat_block::<u8>(&[]), None);
        // Periods 3 and 4 coexist but do not imply period 1 at length 5.
        assert_eq!(finite_symbol_periods(b"00100"), vec![3, 4, 5]);
        assert_eq!(whole_repeat_block(b"00100"), Some(5));
        assert_eq!(finite_symbol_periods(b"abababa"), vec![2, 4, 6, 7]);
        assert_eq!(whole_repeat_block(b"ababab"), Some(2));
    }
}
