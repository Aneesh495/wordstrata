"""Empirical scaling laws for historical lexical rank-frequency distributions.

Implements:
1. 3-parameter Zipf-Mandelbrot MLE fit: log f(r) ~ c - alpha * log(r + b)
   with non-linear least-squares & AIC against pure Zipf (b = 0).
2. Continuous power-law vs Log-Normal Vuong likelihood ratio test & Clauset KS distance.
3. Heaps' vocabulary growth law V(N) = K * N^beta estimation across corpus snapshots.
4. Renyi diversity spectrum H_q for q in {0, 0.5, 1, 2, inf}.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
from scipy.optimize import minimize


@dataclass
class ZipfMandelbrotFit:
    n_ranks: int
    zipf_alpha_pure: float
    mandelbrot_alpha: float
    mandelbrot_beta: float
    aic_pure_zipf: float
    aic_mandelbrot: float
    vuong_z_power_vs_lognorm: float
    ks_distance_tail: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "n_ranks": int(self.n_ranks),
            "zipf_alpha_pure": round(self.zipf_alpha_pure, 5),
            "mandelbrot_alpha": round(self.mandelbrot_alpha, 5),
            "mandelbrot_beta": round(self.mandelbrot_beta, 5),
            "aic_pure_zipf": round(self.aic_pure_zipf, 3),
            "aic_mandelbrot": round(self.aic_mandelbrot, 3),
            "vuong_z_power_vs_lognorm": round(self.vuong_z_power_vs_lognorm, 4),
            "ks_distance_tail": round(self.ks_distance_tail, 5),
        }


def fit_zipf_mandelbrot_and_vuong(counts_desc: Sequence[float], x_min_rank: int = 1) -> ZipfMandelbrotFit:
    """Fits pure Zipf and 3-parameter Zipf-Mandelbrot and runs tail Vuong power-vs-lognormal test."""
    vals = np.sort(np.asarray(counts_desc, dtype=float))[::-1]
    vals = vals[vals > 0.0]
    n = len(vals)
    if n < 10:
        return ZipfMandelbrotFit(n, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)

    ranks = np.arange(1, n + 1, dtype=float)
    mask = ranks >= float(max(x_min_rank, 1))
    r_sub = ranks[mask]
    y_log = np.log(vals[mask])

    # Pure Zipf OLS on log(rank)
    x_pure = np.column_stack([np.ones_like(r_sub), -np.log(r_sub)])
    b_pure, _, _, _ = np.linalg.lstsq(x_pure, y_log, rcond=None)
    res_pure = y_log - x_pure @ b_pure
    sse_pure = max(float(np.sum(res_pure**2)), 1e-12)
    aic_pure = len(r_sub) * float(np.log(sse_pure / len(r_sub))) + 2.0 * 2.0

    # Mandelbrot: y_log ~ c - alpha * log(r + beta) with beta >= 0
    def mandel_obj(theta: np.ndarray) -> float:
        alpha = float(theta[0])
        beta = float(np.exp(theta[1])) - 1e-4
        pred = -alpha * np.log(np.maximum(r_sub + beta, 1e-4))
        c = float(np.mean(y_log - pred))
        err = y_log - (c + pred)
        return float(np.dot(err, err))

    opt = minimize(
        mandel_obj,
        x0=np.array([max(float(b_pure[1]), 0.3), np.log(2.0)]),
        method="L-BFGS-B",
        bounds=[(0.1, 4.0), (-8.0, 6.0)],
    )
    alpha_m = float(opt.x[0])
    beta_m = max(0.0, float(np.exp(opt.x[1])) - 1e-4)
    sse_m = max(float(opt.fun), 1e-12)
    aic_m = len(r_sub) * float(np.log(sse_m / len(r_sub))) + 2.0 * 3.0

    # Clauset continuous power-law alpha on observed frequencies >= median threshold
    xmin = float(np.percentile(vals, 25))
    tail = vals[vals >= max(xmin, 1e-6)]
    nt = len(tail)
    vuong_z = 0.0
    ks_dist = 1.0
    if nt >= 8:
        alpha_tail = 1.0 + nt / max(float(np.sum(np.log(tail / xmin))), 1e-9)
        # Empirical CDF vs Pareto CDF
        tail_sorted = np.sort(tail)
        ecdf = np.arange(1, nt + 1, dtype=float) / float(nt)
        pareto_cdf = 1.0 - (xmin / tail_sorted) ** max(alpha_tail - 1.0, 1e-3)
        ks_dist = float(np.max(np.abs(ecdf - pareto_cdf)))

        # Pointwise log-likelihoods: Pareto vs shifted log-normal
        log_t = np.log(tail)
        mu_ln = float(np.mean(log_t))
        sd_ln = max(float(np.std(log_t, ddof=1)), 1e-6)
        ll_par = np.log(max(alpha_tail - 1.0, 1e-6)) - np.log(xmin) - alpha_tail * (log_t - np.log(xmin))
        ll_ln = -log_t - 0.5 * np.log(2.0 * np.pi) - np.log(sd_ln) - 0.5 * ((log_t - mu_ln) / sd_ln) ** 2
        lr = ll_par - ll_ln
        sd_lr = max(float(np.std(lr, ddof=1)), 1e-9)
        vuong_z = float(np.sqrt(nt) * np.mean(lr) / sd_lr)

    return ZipfMandelbrotFit(
        n_ranks=n,
        zipf_alpha_pure=float(b_pure[1]),
        mandelbrot_alpha=alpha_m,
        mandelbrot_beta=beta_m,
        aic_pure_zipf=aic_pure,
        aic_mandelbrot=aic_m,
        vuong_z_power_vs_lognorm=vuong_z,
        ks_distance_tail=ks_dist,
    )


def fit_heaps_law(token_totals: Sequence[float], vocab_sizes: Sequence[float]) -> Dict[str, float]:
    """Estimates V(N) = K * N^beta via log-log OLS across progressive corpus sizes."""
    n_arr = np.asarray(token_totals, dtype=float)
    v_arr = np.asarray(vocab_sizes, dtype=float)
    valid = (n_arr > 1.0) & (v_arr > 0.0)
    if int(np.sum(valid)) < 2:
        return {"k_const": 0.0, "beta_exponent": 0.0, "r2": 0.0}
    ln_n = np.log(n_arr[valid])
    ln_v = np.log(v_arr[valid])
    beta, log_k = np.polyfit(ln_n, ln_v, 1)
    pred = log_k + beta * ln_n
    tss = max(float(np.sum((ln_v - np.mean(ln_v)) ** 2)), 1e-12)
    rss = float(np.sum((ln_v - pred) ** 2))
    return {
        "k_const": round(float(np.exp(log_k)), 4),
        "beta_exponent": round(float(beta), 5),
        "r2": round(max(0.0, 1.0 - rss / tss), 5),
    }


def compute_renyi_entropy_spectrum(counts: Sequence[float], orders: Sequence[float] = (0.0, 0.5, 1.0, 2.0)) -> Dict[str, float]:
    """Computes Hill / Renyi entropies (in nats) across diversity sensitivity orders q."""
    arr = np.asarray(counts, dtype=float)
    arr = arr[arr > 0.0]
    if len(arr) == 0:
        return {f"q_{q}": 0.0 for q in orders}
    p = arr / float(np.sum(arr))
    out: Dict[str, float] = {}
    for q in orders:
        if abs(q - 1.0) < 1e-6:
            h = -float(np.sum(p * np.log(p)))
        elif abs(q) < 1e-6:
            h = float(np.log(len(p)))
        else:
            h = float(np.log(np.sum(p**q)) / (1.0 - q))
        out[f"q_{q}"] = round(h, 5)
    out["q_inf"] = round(-float(np.log(np.max(p))), 5)
    return out
