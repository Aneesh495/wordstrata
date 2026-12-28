//! Formal corpus stylometry, lexical richness, and register diversity metrics.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Consolidated lexical diversity and concentration profile computed from token counts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegisterRichnessProfile {
    /// Exact count when representable; saturates only this legacy output field.
    pub total_tokens_n: u64,
    pub unique_types_v: usize,
    pub hapax_legomena_v1: usize,
    pub ttr: f64,
    pub guiraud_root_ttr: f64,
    pub herdan_c: f64,
    pub honore_r: f64,
    pub yule_k: f64,
    pub simpson_d: f64,
    pub shannon_entropy_bits: f64,
}

/// Computes standard non-linearly scaled lexical richness indicators from a map of `token -> count`.
/// Uses Yule's K (1944) and Honore's R (1979) to remain invariant against moderate length drift.
pub fn compute_register_richness(counts: &BTreeMap<String, u64>) -> RegisterRichnessProfile {
    let mut n: u128 = 0;
    let mut v: usize = 0;
    let mut freq_spectrum: BTreeMap<u64, u64> = BTreeMap::new();

    for &c in counts.values() {
        if c == 0 {
            continue;
        }
        n += u128::from(c);
        v += 1;
        *freq_spectrum.entry(c).or_insert(0) += 1;
    }

    if n == 0 || v == 0 {
        return RegisterRichnessProfile {
            total_tokens_n: 0,
            unique_types_v: 0,
            hapax_legomena_v1: 0,
            ttr: 0.0,
            guiraud_root_ttr: 0.0,
            herdan_c: 0.0,
            honore_r: 0.0,
            yule_k: 0.0,
            simpson_d: 0.0,
            shannon_entropy_bits: 0.0,
        };
    }

    let n_f = n as f64;
    let v_f = v as f64;
    let v1 = freq_spectrum.get(&1).copied().unwrap_or(0) as usize;
    let ttr = v_f / n_f;
    let guiraud = v_f / n_f.sqrt();
    let herdan_c = if n > 1 { v_f.ln() / n_f.ln() } else { 0.0 };

    let denom_honore = (1.0 - (v1 as f64) / v_f).max(1e-4);
    let honore_r = if n > 1 {
        100.0 * n_f.ln() / denom_honore
    } else {
        0.0
    };

    let mut m2 = 0.0_f64;
    let mut simpson_num = 0.0_f64;
    for (&i, &v_i) in &freq_spectrum {
        let i_f = i as f64;
        let vi_f = v_i as f64;
        m2 += vi_f * i_f * i_f;
        if n > 1 {
            simpson_num += vi_f * i_f * (i_f - 1.0);
        }
    }

    let yule_k = 10_000.0 * ((m2 - n_f) / (n_f * n_f));
    let simpson_d = if n > 1 {
        simpson_num / (n_f * (n_f - 1.0))
    } else {
        1.0
    };

    let mut h_bits = 0.0_f64;
    for &c in counts.values() {
        if c > 0 {
            let p = (c as f64) / n_f;
            h_bits -= p * p.log2();
        }
    }

    RegisterRichnessProfile {
        total_tokens_n: n.min(u128::from(u64::MAX)) as u64,
        unique_types_v: v,
        hapax_legomena_v1: v1,
        ttr,
        guiraud_root_ttr: guiraud,
        herdan_c,
        honore_r,
        yule_k,
        simpson_d,
        shannon_entropy_bits: h_bits,
    }
}

/// Computes decade-over-decade Hellinger distance between two discrete normalized distributions.
pub fn hellinger_distance(dist_a: &[f64], dist_b: &[f64]) -> f64 {
    let sum_a: f64 = dist_a.iter().copied().filter(|x| *x > 0.0).sum();
    let sum_b: f64 = dist_b.iter().copied().filter(|x| *x > 0.0).sum();
    if sum_a <= 0.0 || sum_b <= 0.0 {
        return 0.0;
    }
    let sq_sum: f64 = dist_a
        .iter()
        .zip(dist_b.iter())
        .map(|(&a, &b)| {
            let pa = (a.max(0.0) / sum_a).sqrt();
            let pb = (b.max(0.0) / sum_b).sqrt();
            (pa - pb) * (pa - pb)
        })
        .sum();
    (sq_sum * 0.5).sqrt().clamp(0.0, 1.0)
}

#[cfg(test)]
mod large_register_tests {
    use super::*;
    #[test]
    fn richness_normalizes_overflowing_total_without_corrupting_probabilities() {
        let counts = BTreeMap::from([("a".into(), u64::MAX), ("b".into(), u64::MAX)]);
        let got=compute_register_richness(&counts);
        assert_eq!(got.total_tokens_n,u64::MAX);
        assert_eq!(got.shannon_entropy_bits,1.0);
        assert!((got.simpson_d-0.5).abs()<1e-12);
        assert!((got.yule_k-5000.0).abs()<1e-9);
        let singleton=compute_register_richness(&BTreeMap::from([("a".into(),u64::MAX)]));
        assert_eq!(singleton.shannon_entropy_bits,0.0);
        assert_eq!(singleton.simpson_d,1.0);
        let ordinary=compute_register_richness(&BTreeMap::from([("a".into(),2),("b".into(),2)]));
        assert_eq!(ordinary.shannon_entropy_bits,1.0);
        assert!((ordinary.simpson_d-1.0/3.0).abs()<1e-12);
    }
}
