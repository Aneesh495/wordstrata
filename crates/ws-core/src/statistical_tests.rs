//! Non-parametric, exact contingency, and rank-based hypothesis tests for
//! diachronic corpus linguistics without external numeric dependencies.

use serde::{Deserialize, Serialize};

/// Result of a two-sample Mann-Whitney U rank-sum test with tie correction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MannWhitneyResult {
    pub n_a: usize,
    pub n_b: usize,
    pub u_stat: f64,
    pub z_score: f64,
    pub p_value: f64,
    pub rank_biserial_r: f64,
    pub median_a: f64,
    pub median_b: f64,
}

/// Result of a two-sample Kolmogorov-Smirnov distributional equality test.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KolmogorovSmirnovResult {
    pub n_a: usize,
    pub n_b: usize,
    pub d_statistic: f64,
    pub critical_point: f64,
    pub p_value: f64,
}

/// Result of an exact two-sided 2x2 Fisher hypergeometric contingency test.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FisherExactResult {
    pub table: [u64; 4],
    pub p_value: f64,
    pub odds_ratio: f64,
    pub log_odds_ratio: f64,
    pub ci95_low: f64,
    pub ci95_high: f64,
}

/// Result of Spearman rank correlation across paired observations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpearmanResult {
    pub n: usize,
    pub rho: f64,
    pub t_stat: f64,
    pub p_value: f64,
}

/// Result of a k-sample Kruskal-Wallis H omnibus rank test.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KruskalWallisResult {
    pub k_groups: usize,
    pub total_n: usize,
    pub df: usize,
    pub h_stat: f64,
    pub tie_correction: f64,
    pub p_value: f64,
    pub eta_squared: f64,
}

/// Lanczos log-gamma approximation accurate to ~1e-13 for all positive reals.
pub fn ln_gamma(z: f64) -> f64 {
    if z == f64::INFINITY {
        return f64::INFINITY;
    }
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    // For a positive small argument use Gamma(z+1)=z*Gamma(z).
    // The reflection sine can round away part of PI*z in the subnormal range.
    if z > 0.0 && z < 0.5 {
        return ln_gamma(1.0 + z) - z.ln();
    }
    if z < 0.5 {
        let sin_pi_z = (std::f64::consts::PI * z).sin();
        return std::f64::consts::PI.ln() - sin_pi_z.abs().ln() - ln_gamma(1.0 - z);
    }
    let zm1 = z - 1.0;
    let mut x = COEFFS[0];
    for (idx, c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (zm1 + idx as f64);
    }
    let t = zm1 + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (zm1 + 0.5) * t.ln() - t + x.ln()
}

/// Complementary error function `erfc(x)` using Chebyshev / Abramowitz-Stegun expansion.
pub fn erfc_approx(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let poly = t
        * (-z * z - 1.265_512_23
            + t * (1.000_023_68
                + t * (0.374_091_96
                    + t * (0.096_784_18
                        + t * (-0.186_288_06
                            + t * (0.278_868_07
                                + t * (-1.135_203_98
                                    + t * (1.488_515_87
                                        + t * (-0.822_152_23 + t * 0.170_872_77)))))))))
        .exp();
    if x >= 0.0 {
        poly.clamp(0.0, 2.0)
    } else {
        (2.0 - poly).clamp(0.0, 2.0)
    }
}

/// Two-sided normal survival probability `P(|Z| >= |z|)`.
pub fn normal_two_sided_p(z: f64) -> f64 {
    erfc_approx(z.abs() / std::f64::consts::SQRT_2).clamp(0.0, 1.0)
}

/// Upper regularized incomplete gamma `Q(a, x) = Gamma(a, x) / Gamma(a)` for chi-square survival.
pub fn chi_square_sf(x: f64, df: usize) -> f64 {
    if x <= 0.0 || df == 0 {
        return 1.0;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    if x.is_nan() {
        return f64::NAN;
    }
    let a = 0.5 * (df as f64);
    // Near the mean, the lower gamma series needs O(sqrt(a)) terms.
    // A fixed 200-term truncation biases large-degree survival probabilities.
    let max_iterations = (32.0 * a.sqrt() + 256.0).min(100_000.0) as usize;
    let half_x = 0.5 * x;
    if half_x < a + 1.0 {
        // Power series for lower regularized gamma P(a, x)
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut del = sum;
        let mut converged = false;
        for _ in 0..max_iterations {
            ap += 1.0;
            del *= half_x / ap;
            sum += del;
            if del.abs() <= sum.abs() * 1e-13 {
                converged = true;
                break;
            }
        }
        if !converged {
            return f64::NAN;
        }
        let log_pref = -half_x + a * half_x.ln() - ln_gamma(a);
        let p = (sum * log_pref.exp()).clamp(0.0, 1.0);
        (1.0 - p).clamp(0.0, 1.0)
    } else {
        // Modified Lentz continued fraction for upper Q(a, x)
        let tiny = 1e-30;
        let mut b = half_x + 1.0 - a;
        let mut c = 1.0 / tiny;
        let mut d = if b.abs() < tiny { 1.0 / tiny } else { 1.0 / b };
        let mut h = d;
        let mut converged = false;
        for i in 1..=max_iterations {
            let an = -(i as f64) * ((i as f64) - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < tiny {
                d = tiny;
            }
            c = b + an / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= 1e-13 {
                converged = true;
                break;
            }
        }
        if !converged {
            return f64::NAN;
        }
        let log_pref = -half_x + a * half_x.ln() - ln_gamma(a);
        (log_pref.exp() * h).clamp(0.0, 1.0)
    }
}

/// Computes sample median on a non-empty slice of finite floats.
#[cfg(test)]
fn slice_median(vals: &[f64]) -> f64 {
    let mut clean: Vec<f64> = vals.iter().copied().filter(|v| v.is_finite()).collect();
    if clean.is_empty() {
        return 0.0;
    }
    clean.sort_by(|a, b| a.total_cmp(b));
    sorted_median(&clean)
}

fn sorted_median(sorted: &[f64]) -> f64 {
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        let lo = sorted[mid - 1];
        let hi = sorted[mid];
        // Round the entire midpoint, not a separately rounded half-span.
        let sum = lo + hi;
        if sum.is_finite() { sum * 0.5 } else { lo * 0.5 + hi * 0.5 }
    }
}

/// Assigns average ranks (1-based) to arbitrary values and returns `(ranks, tie_sum)` where
/// `tie_sum = sum(t^3 - t)` across tie groups.
pub fn average_ranks_with_ties(values: &[f64]) -> (Vec<f64>, f64) {
    let n = values.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
    let mut ranks = vec![0.0_f64; n];
    let mut tie_sum = 0.0_f64;
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && values[order[j]] == values[order[i]] {
            j += 1;
        }
        let count = (j - i) as f64;
        if j - i > 1 {
            tie_sum += count * count * count - count;
        }
        let avg_rank = 0.5 * ((i + 1) as f64 + j as f64);
        for &idx in &order[i..j] {
            ranks[idx] = avg_rank;
        }
        i = j;
    }
    (ranks, tie_sum)
}

// Both finite samples are already sorted. Each equal-value run contributes
// its average rank once for every member of the first sample. The tie
// adjustment follows the same ascending run order as average_ranks_with_ties.
fn merged_rank_sum(a: &[f64], b: &[f64]) -> (f64, f64) {
    let (mut i, mut j) = (0, 0);
    let (mut rank_sum, mut tie_sum) = (0.0, 0.0);
    while i < a.len() || j < b.len() {
        let value = match (a.get(i), b.get(j)) {
            (Some(&x), Some(&y)) => x.min(y),
            (Some(&x), None) => x,
            (None, Some(&y)) => y,
            (None, None) => break,
        };
        let (start_i, start_j) = (i, j);
        while i < a.len() && a[i] == value {
            i += 1;
        }
        while j < b.len() && b[j] == value {
            j += 1;
        }
        let n_a = i - start_i;
        let n = (n_a + j - start_j) as f64;
        let average = 0.5 * ((start_i + start_j + 1) as f64 + (i + j) as f64);
        rank_sum += n_a as f64 * average;
        if n > 1.0 {
            tie_sum += n * n * n - n;
        }
    }
    (rank_sum, tie_sum)
}

/// Two-sample Mann-Whitney U test comparing independent finite observations in `a` and `b`.
pub fn mann_whitney_u(a: &[f64], b: &[f64]) -> Option<MannWhitneyResult> {
    let mut clean_a: Vec<f64> = a.iter().copied().filter(|v| v.is_finite()).collect();
    let mut clean_b: Vec<f64> = b.iter().copied().filter(|v| v.is_finite()).collect();
    let n1 = clean_a.len();
    let n2 = clean_b.len();
    if n1 == 0 || n2 == 0 {
        return None;
    }
    clean_a.sort_unstable_by(f64::total_cmp);
    clean_b.sort_unstable_by(f64::total_cmp);
    let (r1, tie_sum) = merged_rank_sum(&clean_a, &clean_b);
    let nf1 = n1 as f64;
    let nf2 = n2 as f64;
    let total_n = (n1 + n2) as f64;
    let u1 = r1 - 0.5 * nf1 * (nf1 + 1.0);
    let u2 = nf1 * nf2 - u1;
    let u_stat = u1.min(u2);

    let mu = 0.5 * nf1 * nf2;
    let tie_factor = if total_n > 1.0 {
        (total_n.powi(3) - total_n - tie_sum) / (12.0 * total_n * (total_n - 1.0))
    } else {
        0.0
    };
    let sigma = (nf1 * nf2 * tie_factor.max(0.0)).sqrt();
    let z = if sigma > 0.0 {
        ((u1 - mu).abs() - 0.5).max(0.0) / sigma
    } else {
        0.0
    };
    let p_value = if sigma > 0.0 {
        normal_two_sided_p(z)
    } else {
        1.0
    };
    let rank_biserial_r = (2.0 * u1) / (nf1 * nf2) - 1.0;

    Some(MannWhitneyResult {
        n_a: n1,
        n_b: n2,
        u_stat,
        z_score: if u1 >= mu { z } else { -z },
        p_value,
        rank_biserial_r,
        median_a: sorted_median(&clean_a),
        median_b: sorted_median(&clean_b),
    })
}

// Evaluate the asymptotic Kolmogorov survival function. The alternating
// series loses accuracy for small lambda; use its Jacobi theta transform
// (a positive series for the CDF) where it converges rapidly.
fn kolmogorov_survival(lambda: f64) -> f64 {
    if lambda <= 0.04 {
        // The CDF is far below one ulp of 1.0 at this scale.
        return 1.0;
    }
    if lambda < 0.8 {
        let mut sum = 0.0;
        let exponent = -std::f64::consts::PI.powi(2) / (8.0 * lambda * lambda);
        for k in 1..=100 {
            let odd = (2 * k - 1) as f64;
            let term = (exponent * odd * odd).exp();
            sum += term;
            if term <= sum * 1e-15 {
                break;
            }
        }
        return (1.0 - (2.0 * std::f64::consts::PI).sqrt() * sum / lambda).clamp(0.0, 1.0);
    }
    let mut sum = 0.0_f64;
    for k in 1..=100 {
        let kf = k as f64;
        let term = (-2.0 * kf * kf * lambda * lambda).exp();
        if k % 2 == 1 {
            sum += term;
        } else {
            sum -= term;
        }
        if term <= sum.abs() * 1e-15 {
            break;
        }
    }
    (2.0 * sum).clamp(0.0, 1.0)
}

// Count assignments of the pooled, labelled observations conditional on
// their observed values. A tied run of size g has binomial(g, k) possible
// choices of k labels from sample A. Test the CDF only after the full run.
// Counts cannot exceed 2^60 under the caller's explicit sample-size bound.
fn ks_exact_conditional_tail(na: usize, nb: usize, runs: &[usize], observed: u128) -> f64 {
    fn choose(n: usize, k: usize) -> u128 {
        let k = k.min(n - k);
        (1..=k).fold(1u128, |value, i| {
            value * (n - k + i) as u128 / i as u128
        })
    }
    if observed == 0 {
        return 1.0;
    }
    let mut below = vec![0u128; na + 1];
    below[0] = 1;
    let mut seen = 0;
    for &g in runs {
        let mut next = vec![0u128; na + 1];
        let weights: Vec<_> = (0..=g).map(|k| choose(g, k)).collect();
        for (i, &count) in below.iter().enumerate() {
            if count == 0 {
                continue;
            }
            for (k, &weight) in weights.iter().enumerate().take(na - i + 1) {
                let a = i + k;
                let b = seen + g - a;
                if b > nb {
                    continue;
                }
                let gap = (a as u128 * nb as u128).abs_diff(b as u128 * na as u128);
                if gap < observed {
                    next[a] += count * weight;
                }
            }
        }
        seen += g;
        below = next;
    }
    let total = choose(na + nb, na);
    // Subtract exact integer counts before converting to floating-point:
    // this preserves even the extreme rare tail of an entirely separated sample.
    (total - below[na]) as f64 / total as f64
}

/// Two-sample Kolmogorov-Smirnov test comparing empirical CDFs of `a` and `b`.
/// For a pooled finite sample of at most 60 observations, the p-value is the
/// exact conditional permutation tail (ties tested at completed value runs).
/// Larger samples retain the asymptotic Kolmogorov survival approximation.
pub fn kolmogorov_smirnov_two_sample(a: &[f64], b: &[f64]) -> Option<KolmogorovSmirnovResult> {
    let mut sa: Vec<f64> = a.iter().copied().filter(|v| v.is_finite()).collect();
    let mut sb: Vec<f64> = b.iter().copied().filter(|v| v.is_finite()).collect();
    if sa.is_empty() || sb.is_empty() {
        return None;
    }
    sa.sort_by(|x, y| x.total_cmp(y));
    sb.sort_by(|x, y| x.total_cmp(y));

    let na = sa.len();
    let nb = sb.len();
    let mut ia = 0usize;
    let mut ib = 0usize;
    let mut max_gap = 0u128;
    let mut crit_x = sa[0];
    let exact_small = na + nb <= 60;
    let mut runs = Vec::new();

    while ia < na || ib < nb {
        let next_x = match (sa.get(ia), sb.get(ib)) {
            (Some(&va), Some(&vb)) => va.min(vb),
            (Some(&va), None) => va,
            (None, Some(&vb)) => vb,
            (None, None) => break,
        };
        let previous = ia + ib;
        while ia < na && sa[ia] <= next_x {
            ia += 1;
        }
        while ib < nb && sb[ib] <= next_x {
            ib += 1;
        }
        if exact_small {
            runs.push(ia + ib - previous);
        }
        let gap = (ia as u128 * nb as u128).abs_diff(ib as u128 * na as u128);
        if gap > max_gap {
            max_gap = gap;
            crit_x = next_x;
        }
    }

    let max_d = max_gap as f64 / (na as f64 * nb as f64);
    let p_value = if exact_small {
        ks_exact_conditional_tail(na, nb, &runs, max_gap)
    } else {
        let en = ((na as f64) * (nb as f64) / ((na + nb) as f64)).sqrt();
        let lambda = (en + 0.12 + 0.11 / en) * max_d;
        kolmogorov_survival(lambda)
    };

    Some(KolmogorovSmirnovResult {
        n_a: na,
        n_b: nb,
        d_statistic: max_d,
        critical_point: crit_x,
        p_value,
    })
}

/// Exact two-sided Fisher hypergeometric test for 2x2 table `[a, b; c, d]`.
pub fn fisher_exact_2x2(a: u64, b: u64, c: u64, d: u64) -> FisherExactResult {
    // Margins need more than 64 bits even though each input cell fits u64.
    // Work with relative hypergeometric weights along the finite support:
    // subtracting huge log-factorials destroys narrow rare-event tails.
    let row1 = a as u128 + b as u128;
    let row2 = c as u128 + d as u128;
    let col1 = a as u128 + c as u128;
    let k_min = col1.saturating_sub(row2);
    let k_max = row1.min(col1);
    let log_ratio = |k: u128| -> f64 {
        let first = (row1 - k) as f64 / (k + 1) as f64;
        let second = (col1 - k) as f64 / (row2 - (col1 - k) + 1) as f64;
        (first * second).ln()
    };
    let add_log = |left: f64, right: f64| -> f64 {
        if left == f64::NEG_INFINITY { return right; }
        if right == f64::NEG_INFINITY { return left; }
        let high = left.max(right);
        high + (left.min(right) - high).exp().ln_1p()
    };
    let mut observed = 0.0_f64;
    for k in k_min..a as u128 { observed += log_ratio(k); }
    let mut log_weight = 0.0_f64;
    let mut log_total = f64::NEG_INFINITY;
    let mut log_tail = f64::NEG_INFINITY;
    for k in k_min..=k_max {
        log_total = add_log(log_total, log_weight);
        if log_weight <= observed + 1e-12_f64.ln_1p() {
            log_tail = add_log(log_tail, log_weight);
        }
        if k < k_max { log_weight += log_ratio(k); }
    }
    let p_sum = (log_tail - log_total).exp();

    // Haldane-Anscombe 0.5 correction for finite log-odds confidence interval
    let ha = a as f64 + 0.5;
    let hb = b as f64 + 0.5;
    let hc = c as f64 + 0.5;
    let hd = d as f64 + 0.5;
    let log_or = (ha * hd).ln() - (hb * hc).ln();
    let se = (1.0 / ha + 1.0 / hb + 1.0 / hc + 1.0 / hd).sqrt();
    let raw_or = if b == 0 || c == 0 {
        (ha * hd) / (hb * hc)
    } else {
        (a as f64 * d as f64) / (b as f64 * c as f64)
    };

    FisherExactResult {
        table: [a, b, c, d],
        p_value: p_sum.clamp(0.0, 1.0),
        odds_ratio: raw_or,
        log_odds_ratio: log_or,
        ci95_low: (log_or - 1.959_963_98 * se).exp(),
        ci95_high: (log_or + 1.959_963_98 * se).exp(),
    }
}

// Exact subset dynamic programming for medium-sized samples. Each state
// counts labeled permutations of one chosen subset with a centered dot
// product. Taking a completed subset map releases its memory; later masks
// are strictly larger. n<=11 bounds both the state space and u64 counts.
fn spearman_subset_counts(a: &[i64], b: &[i64], observed: i64) -> (u64, u64, u64) {
    use std::collections::HashMap;
    let n = a.len();
    debug_assert!(n <= 11 && n == b.len());
    let full = (1usize << n) - 1;
    let mut maps: Vec<HashMap<i64, u64>> = (0..=full).map(|_| HashMap::new()).collect();
    maps[0].insert(0, 1);
    let mut transitions = 0;
    for mask in 0..full {
        let position = mask.count_ones() as usize;
        let partial = std::mem::take(&mut maps[mask]);
        for (score, count) in partial {
            for (j, &rank) in b.iter().enumerate() {
                let bit = 1usize << j;
                if mask & bit == 0 {
                    let next_score = score + a[position] * rank;
                    *maps[mask | bit].entry(next_score).or_default() += count;
                    transitions += 1;
                }
            }
        }
    }
    let mut total = 0;
    let mut extreme = 0;
    for (&score, &count) in &maps[full] {
        total += count;
        if score.abs() >= observed {
            extreme += count;
        }
    }
    (extreme, total, transitions)
}

// Conditional two-sided permutation test for exchangeable complete pairs.
// Average ranks are half integers. Doubling the centered ranks makes the
// observed and permuted dot products exact; the variance terms are constant.
fn spearman_exact_tail(rx: &[f64], ry: &[f64]) -> f64 {
    let n = rx.len();
    debug_assert!(n <= 11 && n == ry.len());
    let centered = |rank: f64| (2.0 * rank) as i64 - (n as i64 + 1);
    let a: Vec<i64> = rx.iter().map(|&rank| centered(rank)).collect();
    let mut b: Vec<i64> = ry.iter().map(|&rank| centered(rank)).collect();
    let observed = a.iter().zip(&b).map(|(x, y)| x * y).sum::<i64>().abs();
    if n > 8 {
        let (extreme, total, _) = spearman_subset_counts(&a, &b, observed);
        debug_assert_eq!(total, (1..=n as u64).product::<u64>());
        return extreme as f64 / total as f64;
    }
    // Equal ranks are intentionally permuted as labeled observations:
    // each distinct arrangement has the same multiplicity under the null.
    fn visit(a: &[i64], b: &mut [i64], i: usize, dot: i64, observed: i64) -> u64 {
        if i == b.len() {
            return u64::from(dot.abs() >= observed);
        }
        let mut count = 0;
        for j in i..b.len() {
            b.swap(i, j);
            count += visit(a, b, i + 1, dot + a[i] * b[i], observed);
            b.swap(i, j);
        }
        count
    }
    let extreme = visit(&a, &mut b, 0, 0, observed);
    let total: u64 = (1..=n as u64).product();
    extreme as f64 / total as f64
}

/// Computes Spearman rank correlation on finite pairs. For 3–11 complete pairs,
/// the two-sided p-value is exact under exchangeability (including ties); larger
/// samples use the existing normal/t-like asymptotic approximation.
/// Inputs must have equal lengths; incomplete finite pairs are removed together.
pub fn spearman_rank_correlation(x: &[f64], y: &[f64]) -> Option<SpearmanResult> {
    if x.len() != y.len() {
        return None;
    }
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for (&xv, &yv) in x.iter().zip(y.iter()) {
        if xv.is_finite() && yv.is_finite() {
            xs.push(xv);
            ys.push(yv);
        }
    }
    let n = xs.len();
    if n < 3 {
        return None;
    }
    let (rx, _) = average_ranks_with_ties(&xs);
    let (ry, _) = average_ranks_with_ties(&ys);
    let mean_r = 0.5 * ((n + 1) as f64);
    let mut num = 0.0_f64;
    let mut dx2 = 0.0_f64;
    let mut dy2 = 0.0_f64;
    for i in 0..n {
        let ax = rx[i] - mean_r;
        let ay = ry[i] - mean_r;
        num += ax * ay;
        dx2 += ax * ax;
        dy2 += ay * ay;
    }
    if dx2 <= 0.0 || dy2 <= 0.0 {
        return Some(SpearmanResult {
            n,
            rho: 0.0,
            t_stat: 0.0,
            p_value: 1.0,
        });
    }
    let rho = (num / (dx2 * dy2).sqrt()).clamp(-1.0, 1.0);
    let denom = (1.0 - rho * rho).max(1e-12);
    let t_stat = rho * ((n as f64 - 2.0) / denom).sqrt();
    // Use asymptotic chi2 on z^2 * (n-3) / Fisher z when n >= 10, t-ish fallback otherwise
    let z = 0.5 * ((1.0 + rho) / (1.0 - rho).max(1e-12)).ln() * ((n as f64) - 3.0).max(1.0).sqrt();
    let p_value = if n <= 11 {
        spearman_exact_tail(&rx, &ry)
    } else if (1.0 - rho.abs()) < 1e-12 {
        0.0
    } else if n >= 10 {
        normal_two_sided_p(z)
    } else {
        normal_two_sided_p(t_stat)
    };
    Some(SpearmanResult {
        n,
        rho,
        t_stat,
        p_value,
    })
}

/// Multi-group Kruskal-Wallis H test across k >= 2 groups with exact tie adjustment.
pub fn kruskal_wallis_h(groups: &[&[f64]]) -> Option<KruskalWallisResult> {
    // Sort one tagged observation population. Equal-rank runs contribute
    // directly to group sums without materializing per-row rank vectors,
    // copied group samples and a separate permutation array.
    if groups.len() < 2 {
        return None;
    }
    let mut sizes = Vec::with_capacity(groups.len());
    let mut tagged = Vec::new();
    for (group, values) in groups.iter().enumerate() {
        let start = tagged.len();
        tagged.extend(values.iter().copied().filter(|v| v.is_finite()).map(|v| (v, group)));
        let count = tagged.len() - start;
        if count == 0 { return None; }
        sizes.push(count);
    }
    let total_n = tagged.len();
    if total_n <= sizes.len() { return None; }
    tagged.sort_unstable_by(|a,b| a.0.total_cmp(&b.0));
    let mut rank_sums=vec![0.0_f64; sizes.len()];
    let mut tie_sum=0.0_f64;
    let mut i=0;
    while i<total_n {
        let mut j=i+1;
        while j<total_n && tagged[j].0==tagged[i].0 { j+=1; }
        let count=(j-i) as f64;
        if j-i>1 { tie_sum+=count*count*count-count; }
        let avg_rank=0.5*((i+1) as f64+j as f64);
        for &(_,group) in &tagged[i..j] { rank_sums[group]+=avg_rank; }
        i=j;
    }
    let n_f=total_n as f64;
    let mut sum_sq_over_ni=0.0_f64;
    for (&r_sum,&size) in rank_sums.iter().zip(&sizes) {
        sum_sq_over_ni += (r_sum*r_sum)/(size as f64);
    }
    let raw_h=(12.0/(n_f*(n_f+1.0)))*sum_sq_over_ni-3.0*(n_f+1.0);
    let denom=1.0-tie_sum/(n_f.powi(3)-n_f);
    let tie_correction=if denom>1e-12 {denom} else {1.0};
    let h_stat=(raw_h/tie_correction).max(0.0);
    let df=sizes.len()-1;
    let p_value=chi_square_sf(h_stat,df);
    let eta_squared=((h_stat-df as f64)/(n_f-sizes.len() as f64)).clamp(0.0,1.0);
    Some(KruskalWallisResult {k_groups:sizes.len(),total_n,df,h_stat,tie_correction,p_value,eta_squared})
}

#[cfg(test)]
mod kolmogorov_survival_tests {
    use super::*;

    #[test]
    fn ks_small_samples_match_literal_conditional_permutations() {
        for (a, b, expected) in [
            (&[0.0, 1.0, 2.0][..], &[3.0, 4.0, 5.0][..], 0.1),
            (&[0.0, 0.0][..], &[1.0, 1.0][..], 1.0 / 3.0),
            (&[0.0, 0.0][..], &[0.0, 1.0][..], 1.0),
            (&[0.0, 1.0, 1.0][..], &[0.0, 2.0][..], 0.6),
            (&[0.0][..], &[1.0][..], 1.0),
        ] {
            let result = kolmogorov_smirnov_two_sample(a, b).unwrap();
            assert!((result.p_value - expected).abs() < 1e-14,
                "a={a:?}, b={b:?}, got {}, expected {expected}", result.p_value);
        }
    }



    #[test]
    fn ks_tied_permutation_tail_matches_all_small_label_assignments() {
        // Enumerate all sorted length-six ternary populations, then every
        // nontrivial observed label mask and every same-size relabelling.
        let gap = |pool: &[f64], mask: u32| {
            let na = mask.count_ones() as i64;
            let nb = pool.len() as i64 - na;
            (0..=2).map(|value| {
                let mut a = 0i64;
                let mut b = 0i64;
                for (i, &x) in pool.iter().enumerate() {
                    if x <= value as f64 {
                        if mask & (1 << i) != 0 { a += 1; } else { b += 1; }
                    }
                }
                (a * nb - b * na).unsigned_abs()
            }).max().unwrap()
        };
        let mut checked = 0;
        for zeroes in 0..=6 {
            for ones in 0..=6-zeroes {
                let mut pool = vec![0.0; zeroes];
                pool.extend(vec![1.0; ones]);
                pool.extend(vec![2.0; 6-zeroes-ones]);
                for observed in 1u32..63 {
                    let mut a = Vec::new();
                    let mut b = Vec::new();
                    for (i, &v) in pool.iter().enumerate() {
                        if observed & (1 << i) != 0 { a.push(v); } else { b.push(v); }
                    }
                    let threshold = gap(&pool, observed);
                    let mut total = 0;
                    let mut tail = 0;
                    for assignment in 1u32..63 {
                        if assignment.count_ones() == observed.count_ones() {
                            total += 1;
                            if gap(&pool, assignment) >= threshold { tail += 1; }
                        }
                    }
                    let expected = tail as f64 / total as f64;
                    let result = kolmogorov_smirnov_two_sample(&a, &b).unwrap();
                    assert_eq!(result.p_value, expected);
                    assert_eq!(kolmogorov_smirnov_two_sample(&b, &a).unwrap().p_value, expected);
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 1736);
    }

    #[test]
    fn ks_exact_limit_retains_rare_tail_and_larger_uses_asymptotic_calibration() {
        let a: Vec<_> = (0..30).map(|i| i as f64).collect();
        let b: Vec<_> = (30..60).map(|i| i as f64).collect();
        let result = kolmogorov_smirnov_two_sample(&a, &b).unwrap();
        assert_eq!(result.d_statistic, 1.0);
        // Only two of binomial(60,30) labellings have complete separation.
        let expected = 2.0 / 118_264_581_564_861_424u128 as f64;
        assert_eq!(result.p_value, expected);
        let b: Vec<_> = (30..61).map(|i| i as f64).collect();
        let result = kolmogorov_smirnov_two_sample(&a, &b).unwrap();
        let en = (30.0_f64 * 31.0 / 61.0).sqrt();
        assert_eq!(result.p_value, kolmogorov_survival(en + 0.12 + 0.11 / en));
    }

    #[test]
    fn nearly_identical_interleaved_samples_retain_high_survival() {
        for n in [1000usize, 10000, 20000] {
            let a: Vec<_> = (0..n).map(|i| 2.0 * i as f64).collect();
            let b: Vec<_> = a.iter().map(|x| x + 1.0).collect();
            let result = kolmogorov_smirnov_two_sample(&a, &b).unwrap();
            assert!((result.d_statistic - 1.0 / n as f64).abs() < 1e-12);
            assert!(result.p_value > 1.0 - 1e-12, "n={n}, p={}", result.p_value);
        }
    }

    #[test]
    fn kolmogorov_survival_matches_independent_reference() {
        // Independent scipy.stats.kstwobign.sf reference for the same
        // asymptotic distribution, not a finite-sample p-value claim.
        for (x, expected) in [
            (0.4, 0.9971923267772983), (0.6, 0.8642827790506042),
            (0.8, 0.5441424115741981), (0.82, 0.5119717052984973),
            (1.0, 0.26999967167735456), (1.5, 0.022217962616525127),
            (2.0, 0.0006709252557796953), (3.0, 3.045995948942526e-8),
        ] {
            let actual = kolmogorov_survival(x);
            assert!((actual - expected).abs() < 1e-12, "x={x}, actual={actual}");
        }
    }
}

#[cfg(test)]
mod extreme_median_tests {
    use super::*;

    #[test]
    fn mann_whitney_medians_remain_finite_for_extreme_observations() {
        let positive = [f64::MAX, f64::MAX];
        let negative = [-f64::MAX, -f64::MAX];
        let result = mann_whitney_u(&positive, &negative).unwrap();
        assert_eq!(result.median_a, f64::MAX);
        assert_eq!(result.median_b, -f64::MAX);
        assert_eq!(slice_median(&[-f64::MAX, f64::MAX]), 0.0);
        assert_eq!(slice_median(&[f64::from_bits(1), f64::from_bits(1)]), f64::from_bits(1));
        assert_eq!(slice_median(&[1.0, 3.0]), 2.0);
    }
}

/// Exact variance of the sum of k entries sampled uniformly without
/// replacement from a bounded finite integer population. Unlike multiplying
/// the with-replacement variance by k, the finite-population correction
/// accounts for dependence. Returned numerator/denominator is reduced.
/// Deliberately bounded abstract statistic: 1..64 entries, |entry| <= 10^9.
pub fn finite_sample_sum_variance(values: &[i64], k: usize) -> Option<(u128,u128)> {
    let n=values.len();
    if n==0 || n>64 || k>n || values.iter().any(|&v| !(-1_000_000_000..=1_000_000_000).contains(&v)) {
        return None;
    }
    if n==1 || k==0 || k==n {
        return Some((0,1));
    }
    let count=n as i128;
    let sum: i128=values.iter().map(|&v| i128::from(v)).sum();
    let square_sum: i128=values.iter().map(|&v| i128::from(v)*i128::from(v)).sum();
    let numerator=(k as i128)*(count-k as i128)*(count*square_sum-sum*sum);
    let denominator=count*count*(count-1);
    let (mut a,mut b)=(numerator as u128,denominator as u128);
    while b!=0 { let r=a%b; a=b; b=r; }
    Some((numerator as u128/a,denominator as u128/a))
}

#[cfg(test)]
mod finite_population_tests {
    use super::*;
    #[test]
    fn finite_population_sum_variance_matches_all_small_signed_assignment_oracles() {
        for code in 0..625 {
            let mut code=code;
            let mut data=[0i64;4];
            for v in &mut data { *v=(code%5) as i64-2; code/=5; }
            for k in 0..=4 {
                let sums: Vec<i128>=(0u32..16).filter(|m|m.count_ones()==k as u32)
                    .map(|m| data.iter().enumerate().filter(|(i,_)|m&(1<<*i)!=0)
                        .map(|(_,v)|i128::from(*v)).sum()).collect();
                let n=sums.len() as i128;
                let sum:i128=sums.iter().sum();
                let sq:i128=sums.iter().map(|x|x*x).sum();
                let (num,den)=finite_sample_sum_variance(&data,k).unwrap();
                assert_eq!(num as i128*n*n,(n*sq-sum*sum)*den as i128);
            }
        }
        assert_eq!(finite_sample_sum_variance(&[0,0,1,1],2),Some((1,3)));
        assert_eq!(finite_sample_sum_variance(&[9],1),Some((0,1)));
        assert!(finite_sample_sum_variance(&[],0).is_none());
        assert!(finite_sample_sum_variance(&[i64::MIN],1).is_none());
        assert!(finite_sample_sum_variance(&[1,2],3).is_none());
        assert!(finite_sample_sum_variance(&[0;65],3).is_none());
    }
}


/// Exhaustive finite completion of an exact integer power-sum prefix.
/// The input supplies n-1 sums for n roots in [-radius, radius]. Each
/// output contains the possible n-th sum and the attaining sorted multiset.
/// An empty vector means no completion on the stated alphabet; None is an
/// unsupported domain. This is an abstract statistic, not a corpus estimate.
pub fn bounded_moment_completions(
    n: usize,
    radius: i32,
    prefix: &[i64],
) -> Option<Vec<(i64, Vec<i32>)>> {
    if !(2..=6).contains(&n) || !(0..=9).contains(&radius) || prefix.len() != n - 1 {
        return None;
    }
    struct Search<'a> {
        n: usize,
        radius: i32,
        prefix: &'a [i64],
        results: Vec<(i64, Vec<i32>)>,
    }
    impl Search<'_> {
        fn visit(&mut self, lo: i32, roots: &mut Vec<i32>, moments: &mut [i64; 6]) {
            if roots.len() == self.n {
                if &moments[..self.n - 1] == self.prefix {
                    self.results.push((moments[self.n - 1], roots.clone()));
                }
                return;
            }
            for v in lo..=self.radius {
                let mut power = i64::from(v);
                for m in &mut moments[..self.n] {
                    *m += power;
                    power *= i64::from(v);
                }
                roots.push(v);
                self.visit(v, roots, moments);
                roots.pop();
                let mut power = i64::from(v);
                for m in &mut moments[..self.n] {
                    *m -= power;
                    power *= i64::from(v);
                }
            }
        }
    }
    let mut search = Search { n, radius, prefix, results: Vec::new() };
    search.visit(-radius, &mut Vec::with_capacity(n), &mut [0; 6]);
    search.results.sort();
    Some(search.results)
}

#[cfg(test)]
mod moment_completion_tests {
    use super::*;

    #[test]
    fn completion_sets_match_independent_labeled_three_root_oracle() {
        let mut groups = std::collections::BTreeMap::<Vec<i64>, std::collections::BTreeSet<(i64,Vec<i32>)>>::new();
        for x in -2i32..=2 {
            for y in -2i32..=2 {
                for z in -2i32..=2 {
                    let mut sample = vec![x,y,z];
                    sample.sort();
                    let sums: Vec<i64> = (1..=3).map(|k| sample.iter().map(|&v| i64::from(v).pow(k)).sum()).collect();
                    groups.entry(sums[..2].to_vec()).or_default().insert((sums[2],sample));
                }
            }
        }
        for (prefix,expected) in groups {
            assert_eq!(bounded_moment_completions(3,2,&prefix),Some(expected.into_iter().collect()));
        }
    }

    #[test]
    fn larger_alphabet_exposes_omitted_fifth_moment_ambiguity() {
        let prefix = [0,220,0,13684];
        assert_eq!(bounded_moment_completions(5,9,&prefix).unwrap(),vec![
            (-12600,vec![-9,-5,-1,7,8]), (12600,vec![-8,-7,1,5,9])]);
        assert_eq!(bounded_moment_completions(5,8,&prefix),Some(vec![]));
        assert_eq!(bounded_moment_completions(3,0,&[0,0]),Some(vec![(0,vec![0,0,0])]));
        assert!(bounded_moment_completions(7,9,&[0;6]).is_none());
        assert!(bounded_moment_completions(3,10,&[0,0]).is_none());
        assert!(bounded_moment_completions(3,2,&[0]).is_none());
    }
}


#[cfg(test)]
mod log_gamma_subnormal_tests {
    use super::*;

    #[test]
    fn positive_log_gamma_remains_accurate_at_subnormal_arguments() {
        // For these arguments Gamma(x)=1/x+O(1), so the difference
        // from -ln(x) is far smaller than a binary64 result ulp.
        for bits in 1..=64 {
            let x = f64::from_bits(bits);
            let actual = ln_gamma(x);
            assert!(actual.is_finite());
            assert!((actual + x.ln()).abs() < 2e-12, "bits={bits}, actual={actual}");
        }
        assert!((ln_gamma(0.25) - 1.288_022_524_698_077_4).abs() < 1e-12);
        assert!((ln_gamma(0.5) - 0.572_364_942_924_700_1).abs() < 1e-12);
        assert!(ln_gamma(1.0).abs() < 1e-12);
    }
}


#[cfg(test)]
mod subnormal_median_tests {
    use super::*;

    #[test]
    fn median_rounds_complete_subnormal_midpoint_once() {
        let unit = f64::from_bits(1);
        for a in -8i32..=8 {
            for b in a..=8 {
                let sum = a + b;
                let floor = sum.div_euclid(2);
                let rounded = if sum.rem_euclid(2) == 0 || floor % 2 == 0 {
                    floor
                } else {
                    floor + 1
                };
                let expected = f64::from(rounded) * unit;
                let result = mann_whitney_u(&[f64::from(a) * unit, f64::from(b) * unit], &[0.0]).unwrap();
                assert_eq!(result.median_a, expected);
            }
        }
        assert_eq!(slice_median(&[f64::MAX, f64::MAX]), f64::MAX);
    }
}


#[cfg(test)]
mod distribution_endpoint_tests {
    use super::*;

    #[test]
    fn statistical_limits_are_exact_at_zero_and_positive_infinity() {
        assert_eq!(ln_gamma(f64::INFINITY), f64::INFINITY);
        assert_eq!(erfc_approx(0.0), 1.0);
        assert_eq!(erfc_approx(-0.0), 1.0);
        assert_eq!(erfc_approx(f64::INFINITY), 0.0);
        assert_eq!(erfc_approx(f64::NEG_INFINITY), 2.0);
        for df in [1, 2, 8, 100] {
            assert_eq!(chi_square_sf(f64::INFINITY, df), 0.0);
            assert_eq!(chi_square_sf(0.0, df), 1.0);
        }
        assert!((chi_square_sf(8.0, 2) - (-4.0f64).exp()).abs() < 1e-12);
        assert!(chi_square_sf(f64::NAN, 2).is_nan());
    }
}


/// Exact finite annotation-overlap counts for sampling a fixed-size subset of
/// abstract labels. Moments are unnormalized integer sums, not estimates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FiniteOverlapProfile {
    pub counts: Vec<u128>,
    pub population: u128,
    pub even: u128,
    pub odd: u128,
    pub first_moment: u128,
    pub second_factorial_moment: u128,
}

pub fn finite_overlap_profile(
    labels: usize,
    marked: usize,
    draws: usize,
) -> Option<FiniteOverlapProfile> {
    if labels > 64 || marked > labels || draws > labels {
        return None;
    }
    fn choose(n: usize, k: usize) -> u128 {
        if k > n {
            return 0;
        }
        let k = k.min(n - k);
        (1..=k).fold(1u128, |acc, j| acc * (n - k + j) as u128 / j as u128)
    }
    let counts: Vec<_> = (0..=draws)
        .map(|k| choose(marked, k) * choose(labels - marked, draws - k))
        .collect();
    let population = counts.iter().sum();
    let even = counts.iter().step_by(2).sum();
    let odd = counts.iter().skip(1).step_by(2).sum();
    let first_moment = counts
        .iter()
        .enumerate()
        .map(|(k, &c)| k as u128 * c)
        .sum();
    let second_factorial_moment = counts
        .iter()
        .enumerate()
        .map(|(k, &c)| k as u128 * k.saturating_sub(1) as u128 * c)
        .sum();
    Some(FiniteOverlapProfile {
        counts,
        population,
        even,
        odd,
        first_moment,
        second_factorial_moment,
    })
}

#[cfg(test)]
mod finite_overlap_profile_tests {
    use super::*;

    #[test]
    fn exact_overlap_histograms_match_literal_subset_populations() {
        let mut profiles = 0;
        for n in 0usize..=8 {
            for marked in 0..=n {
                let fixed = (1usize << marked) - 1;
                let mut expected = vec![vec![0u128; n + 1]; n + 1];
                for mask in 0..(1usize << n) {
                    let draws = mask.count_ones() as usize;
                    let overlap = (mask & fixed).count_ones() as usize;
                    expected[draws][overlap] += 1;
                }
                for draws in 0..=n {
                    let actual = finite_overlap_profile(n, marked, draws).unwrap();
                    assert_eq!(actual.counts, expected[draws][..=draws]);
                    assert_eq!(actual.population, actual.even + actual.odd);
                    assert_eq!(
                        actual.first_moment,
                        expected[draws]
                            .iter()
                            .enumerate()
                            .map(|(k, c)| k as u128 * c)
                            .sum::<u128>()
                    );
                    assert_eq!(
                        actual.second_factorial_moment,
                        expected[draws]
                            .iter()
                            .enumerate()
                            .map(|(k, c)| k as u128 * k.saturating_sub(1) as u128 * c)
                            .sum::<u128>()
                    );
                    profiles += 1;
                }
            }
        }
        assert_eq!(profiles, 285);
        let hard = finite_overlap_profile(64, 32, 32).unwrap();
        assert_eq!(hard.population, 1_832_624_140_942_590_534);
        assert_eq!(hard.even - hard.odd, 601_080_390);
        assert_eq!(hard.first_moment, 16 * hard.population);
        assert_eq!(
            hard.second_factorial_moment * 64 * 63,
            hard.population * 32 * 31 * 32 * 31
        );
        assert!(finite_overlap_profile(65, 0, 0).is_none());
        assert!(finite_overlap_profile(4, 5, 2).is_none());
    }
}


#[cfg(test)]
mod chi_square_convergence_tests {
    use super::*;

    // For even degrees the survival function is a finite Poisson lower
    // tail. Normalize around its mode, independently of log-gamma.
    fn poisson_lower_tail(shape: usize, lambda: f64) -> f64 {
        let mode = lambda.floor() as usize;
        let mut lower = if mode < shape { 1.0 } else { 0.0 };
        let mut total = 1.0;
        let mut term = 1.0;
        for k in (1..=mode).rev() {
            term *= k as f64 / lambda;
            total += term;
            if k - 1 < shape {
                lower += term;
            }
        }
        term = 1.0;
        let mut k = mode;
        loop {
            k += 1;
            term *= lambda / k as f64;
            total += term;
            if k < shape {
                lower += term;
            }
            if term < total * 1e-16 {
                break;
            }
        }
        lower / total
    }

    #[test]
    fn large_even_chi_square_tails_converge_near_the_mean() {
        for df in [1_000usize, 10_000, 100_000] {
            for offset in [-20.0, 0.0, 20.0, 200.0] {
                let x = df as f64 + offset;
                let expected = poisson_lower_tail(df / 2, x / 2.0);
                let actual = chi_square_sf(x, df);
                assert!((actual - expected).abs() < 2e-9,
                    "df={df} x={x}: {actual} vs {expected}");
            }
        }
    }
}


#[cfg(test)]
mod spearman_pairing_tests {
    use super::*;

    #[test]
    fn spearman_rejects_unpaired_tails_but_retains_complete_finite_pairs() {
        let x = [1.0, 2.0, 3.0, 4.0];
        let y = [4.0, 3.0, 2.0];
        assert!(spearman_rank_correlation(&x, &y).is_none());
        assert!(spearman_rank_correlation(&y, &x).is_none());
        let aligned = spearman_rank_correlation(&x, &[4.0, 3.0, f64::NAN, 1.0]).unwrap();
        assert_eq!(aligned.n, 3);
        assert_eq!(aligned.rho, -1.0);
        assert!(spearman_rank_correlation(&x, &[4.0, f64::NAN, f64::NAN, 1.0]).is_none());
    }
}

#[cfg(test)]
mod merged_rank_tests {
    use super::*;

    fn baseline(a: &[f64], b: &[f64]) -> (f64, f64, f64, f64) {
        let combined = [a, b].concat();
        let (ranks, ties) = average_ranks_with_ties(&combined);
        (ranks[..a.len()].iter().sum(), ties, slice_median(a), slice_median(b))
    }

    fn merged(a: &[f64], b: &[f64]) -> (f64, f64, f64, f64) {
        let mut a = a.to_vec();
        let mut b = b.to_vec();
        a.sort_unstable_by(f64::total_cmp);
        b.sort_unstable_by(f64::total_cmp);
        let (ranks, ties) = merged_rank_sum(&a, &b);
        (ranks, ties, sorted_median(&a), sorted_median(&b))
    }

    #[test]
    fn merged_rank_runs_match_literal_rank_all_small_tie_patterns() {
        for mut code in 0..6561 {
            let mut rows = [0.0; 8];
            for v in &mut rows {
                *v = (code % 3) as f64 - 1.0;
                code /= 3;
            }
            for cut in 1..8 {
                let (a, b) = rows.split_at(cut);
                assert_eq!(merged(a, b), baseline(a, b));
                let actual = mann_whitney_u(a, b).unwrap();
                let (r1, _, ma, mb) = baseline(a, b);
                let n1 = a.len() as f64;
                let n2 = b.len() as f64;
                let u = r1 - n1 * (n1 + 1.0) / 2.0;
                assert_eq!(actual.u_stat, u.min(n1 * n2 - u));
                assert_eq!(actual.median_a, ma);
                assert_eq!(actual.median_b, mb);
            }
        }
        let a = [-0.0, 0.0, f64::MAX, -f64::MAX];
        let b = [0.0, -0.0, 1.0, -1.0];
        assert_eq!(merged(&a, &b), baseline(&a, &b));
        let result = mann_whitney_u(&[f64::NAN, -0.0, 1.0], &[f64::INFINITY, 0.0, 1.0]).unwrap();
        assert_eq!(result, mann_whitney_u(&[-0.0, 1.0], &[0.0, 1.0]).unwrap());
    }

    #[test]
    fn merged_rank_workload_matches_full_previous_path() {
        let a: Vec<_> = (0..32000).map(|i| ((i * 7919) % 3571) as f64).collect();
        let b: Vec<_> = (0..24000).map(|i| ((i * 1907) % 4093) as f64).collect();
        assert_eq!(merged(&a, &b), baseline(&a, &b));
        let mut old = Vec::new();
        let mut new = Vec::new();
        for rep in 0..5 {
            let base = || {
                let start = std::time::Instant::now();
                let output = baseline(&a, &b);
                (output, start.elapsed())
            };
            let fast = || {
                let start = std::time::Instant::now();
                let output = merged(&a, &b);
                (output, start.elapsed())
            };
            let (x, y) = if rep % 2 == 0 {
                (base(), fast())
            } else {
                let y = fast();
                (base(), y)
            };
            assert_eq!(x.0, y.0);
            old.push(x.1);
            new.push(y.1);
        }
        old.sort_unstable();
        new.sort_unstable();
        println!("Mann-Whitney 56000 observations, identical rank/tie/median tuple: {:?} -> {:?}", old[2], new[2]);
    }
}

#[cfg(test)]
mod grouped_rank_projection_tests {
    use super::*;
    use std::time::Instant;
    use std::io::Write;
    fn literal_kruskal_wallis(groups: &[&[f64]]) -> Option<KruskalWallisResult> {
        let mut clean_groups: Vec<Vec<f64>> = Vec::with_capacity(groups.len());
        for g in groups {
            let filtered: Vec<f64> = g.iter().copied().filter(|v| v.is_finite()).collect();
            if filtered.is_empty() {
                return None;
            }
            clean_groups.push(filtered);
        }
        if clean_groups.len() < 2 {
            return None;
        }
        let total_n: usize = clean_groups.iter().map(|g| g.len()).sum();
        if total_n <= clean_groups.len() {
            return None;
        }
        let mut combined = Vec::with_capacity(total_n);
        for g in &clean_groups {
            combined.extend_from_slice(g);
        }
        let (ranks, tie_sum) = average_ranks_with_ties(&combined);
        let n_f = total_n as f64;
        let mut sum_sq_over_ni = 0.0_f64;
        let mut cursor = 0usize;
        for g in &clean_groups {
            let r_sum: f64 = ranks[cursor..cursor + g.len()].iter().sum();
            sum_sq_over_ni += (r_sum * r_sum) / (g.len() as f64);
            cursor += g.len();
        }
        let raw_h = (12.0 / (n_f * (n_f + 1.0))) * sum_sq_over_ni - 3.0 * (n_f + 1.0);
        let denom = 1.0 - tie_sum / (n_f.powi(3) - n_f);
        let tie_correction = if denom > 1e-12 { denom } else { 1.0 };
        let h_stat = (raw_h / tie_correction).max(0.0);
        let df = clean_groups.len() - 1;
        let p_value = chi_square_sf(h_stat, df);
        let eta_squared = ((h_stat - df as f64) / (n_f - clean_groups.len() as f64)).clamp(0.0, 1.0);
        Some(KruskalWallisResult {
            k_groups: clean_groups.len(),
            total_n,
            df,
            h_stat,
            tie_correction,
            p_value,
            eta_squared,
        })
    }
    

    #[test]
    fn tagged_group_rank_projection_matches_literal_full_ranks() {
        let values=[-0.0,0.0,-2.0,1.0,2.0,f64::NAN,f64::INFINITY];
        let mut seed=0x143526u32;
        for k in 2..=8 {
            for n in 1..=16 {
                for _ in 0..12 {
                    let groups:Vec<Vec<f64>>=(0..k).map(|_|(0..n).map(|_|{
                        seed=seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        values[(seed as usize)%values.len()]
                    }).collect()).collect();
                    let refs:Vec<_>=groups.iter().map(Vec::as_slice).collect();
                    assert_eq!(kruskal_wallis_h(&refs),literal_kruskal_wallis(&refs));
                }
            }
        }
        assert!(kruskal_wallis_h(&[&[1.0],&[f64::NAN]]).is_none());
    }

    #[test]
    fn tagged_rank_summary_paired_full_workload() {
        let groups:Vec<Vec<f64>>=(0..9).map(|i|(0..4096).map(|j|((j*3571+i*47)%8191) as f64).collect()).collect();
        let refs:Vec<_>=groups.iter().map(Vec::as_slice).collect();
        let mut literal=Vec::new();let mut shared=Vec::new();
        for rep in 0..5 {
            let measure=|f:fn(&[&[f64]])->Option<KruskalWallisResult>|{
                let start=Instant::now();let result=f(&refs);
                (result,start.elapsed().as_secs_f64()*1000.0)
            };
            let ((a,ta),(b,tb))=if rep%2==0{(measure(literal_kruskal_wallis),measure(kruskal_wallis_h))}else{
              let right=measure(kruskal_wallis_h);let left=measure(literal_kruskal_wallis);(left,right)
            };
            assert_eq!(a,b);literal.push(ta);shared.push(tb);
        }
        literal.sort_by(f64::total_cmp);shared.sort_by(f64::total_cmp);
        writeln!(std::io::stdout(),"Kruskal 9x4096 full workload literal {:.3}ms tagged {:.3}ms; exact equality",literal[2],shared[2]).unwrap();
    }
}

#[cfg(test)]
mod fisher_large_margin_regression {
    use super::*;

    #[test]
    fn fisher_rare_singleton_support_preserves_probability_and_wide_margins() {
        // Exactly one member of column two exists; with two first-row
        // positions the probability it lies there is 2/(n+2).
        for n in [(1_u64 << 53), (1_u64 << 60), u64::MAX] {
            let expected = 2.0 / (n as f64 + 2.0);
            let result = fisher_exact_2x2(1, 1, n, 0);
            assert!((result.p_value / expected - 1.0).abs() < 2e-13,
                    "n={n}, p={}, expected={expected}",result.p_value);
            let swapped = fisher_exact_2x2(n, 0, 1, 1);
            assert!((swapped.p_value / expected - 1.0).abs() < 2e-13);
        }
        assert_eq!(fisher_exact_2x2(u64::MAX,0,0,0).p_value,1.0);
    }
}

#[cfg(test)]
mod spearman_exact_permutation_tests {
    use super::*;

    #[test]
    fn spearman_small_samples_match_exact_labeled_permutations() {
        let cases: &[(&[f64], &[f64], u64, u64)] = &[
            (&[1., 2., 3.], &[1., 2., 3.], 2, 6),
            (&[1., 2., 3.], &[3., 1., 2.], 6, 6),
            (&[1., 1., 2.], &[1., 1., 2.], 2, 6),
            (&[1., 1., 2., 3.], &[3., 2., 1., 1.], 6, 24),
            (&[1., 2., 3., 4.], &[1., 3., 2., 4.], 8, 24),
            (&[1., 1., 2., 2., 3.], &[2., 1., 3., 1., 2.], 84, 120),
            (&[1., 2., 3., 4., 5., 6.], &[6., 5., 4., 3., 2., 1.], 2, 720),
            (&[0., 1., 2., 3., 4., 5., 6., 7.], &[0., 1., 2., 3., 4., 5., 6., 7.], 2, 40320),
            (&[0., 0., 1., 2., 2., 3., 3., 4.], &[2., 3., 0., 1., 4., 3., 2., 0.], 25664, 40320),
        ];
        for &(x, y, extreme, total) in cases {
            let expected = extreme as f64 / total as f64;
            for (a, b) in [(x, y), (y, x)] {
                let result = spearman_rank_correlation(a, b).unwrap();
                assert!((result.p_value - expected).abs() < 1e-14,
                    "x={a:?}, y={b:?}: {} != {expected}", result.p_value);
            }
        }
    }


    #[test]
    fn spearman_medium_samples_match_exact_labeled_permutation_tails() {
        for n in 9..=11 {
            let x: Vec<f64> = (0..n).map(|v| v as f64).collect();
            let y: Vec<f64> = x.iter().rev().copied().collect();
            let total: u64 = (1..=n as u64).product();
            for other in [&x, &y] {
                let result = spearman_rank_correlation(&x, other).unwrap();
                assert!((result.p_value - 2.0 / total as f64).abs() < 1e-14,
                    "perfect correlation n={n}: {}", result.p_value);
            }
        }
        let cases: &[(&[f64], &[f64], u64, u64)] = &[
            (&[0.,0.,1.,2.,2.,3.,3.,4.,5.], &[2.,3.,0.,1.,5.,3.,2.,0.,4.], 295064, 362880),
            (&[0.,0.,0.,1.,1.,1.,2.,2.,2.], &[0.,0.,0.,1.,1.,1.,2.,2.,2.], 432, 362880),
            (&[0.,0.,0.,0.,0.,1.,1.,1.,1.,1.], &[0.,0.,0.,0.,0.,1.,1.,1.,1.,1.], 28800, 3628800),
        ];
        for &(x,y,extreme,total) in cases {
            for (a,b) in [(x,y),(y,x)] {
                let p = spearman_rank_correlation(a,b).unwrap().p_value;
                assert!((p - extreme as f64 / total as f64).abs() < 1e-14, "tied sample: {p}");
            }
        }
    }


    #[test]
    fn spearman_subset_work_reuses_partial_rank_sums() {
        let a: Vec<i64> = (0..11).map(|v| 2 * v - 10).collect();
        let observed: i64 = a.iter().map(|x| x*x).sum();
        let (extreme,total,transitions) = spearman_subset_counts(&a,&a,observed);
        assert_eq!((extreme,total), (2,39916800));
        assert_eq!(transitions, 484549);
        assert!(transitions < total / 50);
    }

    #[test]
    fn spearman_exact_tail_uses_only_complete_pairs_and_handles_constant_ranks() {
        let result = spearman_rank_correlation(
            &[1., 2., f64::NAN, 3.], &[3., 2., 99., 1.]).unwrap();
        assert_eq!(result.n, 3);
        assert_eq!(result.rho, -1.0);
        assert!((result.p_value - 1.0 / 3.0).abs() < 1e-14);
        let constant = spearman_rank_correlation(&[0., -0., 0.], &[1., 2., 3.]).unwrap();
        assert_eq!(constant.rho, 0.0);
        assert_eq!(constant.p_value, 1.0);
        let large = (0..12).map(|v| v as f64).collect::<Vec<_>>();
        // Preserve the existing asymptotic path outside the exact bound.
        assert_eq!(spearman_rank_correlation(&large, &large).unwrap().p_value, 0.0);
    }
}
