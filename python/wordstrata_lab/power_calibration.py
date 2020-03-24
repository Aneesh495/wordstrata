"""Minimum Detectable Effect (MDE) curves, Bayesian False Discovery Probability (BFDP),
and empirical negative-control null calibration diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class MdeResult:
    """Analytical Minimum Detectable Effect for Poisson/NB rate comparisons."""

    baseline_ppm: float
    denominator_tokens: float
    alpha: float
    target_power: float
    mde_log_rate: float
    mde_relative_pct: float
    overdispersion_phi: float


@dataclass(frozen=True)
class BfdpAssessment:
    """Wakefield (2007) Bayesian False Discovery Probability under normal log-RR prior."""

    hypothesis_id: str
    log_effect: float
    se: float
    prior_odds_null: float
    prior_sd: float
    approx_bayes_factor_null_vs_alt: float
    bfdp: float


@dataclass(frozen=True)
class NullCalibrationAudit:
    """Checks uniformity / anti-conservativeness across empirical null p-values."""

    n_nulls: int
    mean_p: float
    ks_distance_from_uniform: float
    nominal_05_false_positive_rate: float
    genomic_inflation_lambda: float
    calibrated: bool


def compute_mde_rate_shift(
    baseline_ppm: float,
    denominator_tokens: float,
    overdispersion_phi: float = 0.02,
    alpha: float = 0.05,
    power: float = 0.80,
) -> MdeResult:
    """Computes minimum detectable proportional frequency shift across two era windows
    accounting for NB2 overdispersion (`Var = mu + phi * mu^2`)."""
    mu = max(1e-6, (baseline_ppm / 1e6) * denominator_tokens)
    nb_var_factor = 1.0 + max(0.0, overdispersion_phi) * mu
    se_diff = np.sqrt(2.0 * nb_var_factor / mu)
    z_a = float(norm.ppf(1.0 - alpha / 2.0))
    z_b = float(norm.ppf(power))
    mde_log = (z_a + z_b) * float(se_diff)
    rel_pct = (np.expm1(mde_log)) * 100.0
    return MdeResult(
        baseline_ppm=round(baseline_ppm, 4),
        denominator_tokens=denominator_tokens,
        alpha=alpha,
        target_power=power,
        mde_log_rate=round(float(mde_log), 5),
        mde_relative_pct=round(float(rel_pct), 2),
        overdispersion_phi=overdispersion_phi,
    )


def wakefield_bfdp(
    hypothesis_id: str,
    log_effect: float,
    se: float,
    prior_prob_true: float = 0.25,
    prior_sd: float = 0.50,
) -> BfdpAssessment:
    """Evaluates Bayesian False Discovery Probability using Wakefield asymptotic Bayes Factor."""
    v = max(1e-10, se * se)
    w = max(1e-8, prior_sd * prior_sd)
    z2 = (log_effect * log_effect) / v
    r = w / (v + w)
    # ABF = sqrt((V + W)/V) * exp(-0.5 * z^2 * r)
    log_abf = 0.5 * np.log((v + w) / v) - 0.5 * z2 * r
    abf = float(np.exp(np.clip(log_abf, -40.0, 40.0)))
    pi0 = 1.0 - float(np.clip(prior_prob_true, 1e-4, 0.999))
    prior_odds = pi0 / (1.0 - pi0)
    bfdp = (abf * prior_odds) / (1.0 + abf * prior_odds)
    return BfdpAssessment(
        hypothesis_id=hypothesis_id,
        log_effect=round(float(log_effect), 5),
        se=round(float(se), 5),
        prior_odds_null=round(float(prior_odds), 4),
        prior_sd=prior_sd,
        approx_bayes_factor_null_vs_alt=float(abf),
        bfdp=round(float(bfdp), 6),
    )


def audit_null_p_calibration(null_p_values: Sequence[float]) -> NullCalibrationAudit:
    """Audits empirical negative-control p-values against U(0,1) calibration."""
    p = np.sort(np.clip(np.asarray(null_p_values, dtype=np.float64), 1e-15, 1.0))
    n = p.size
    if n == 0:
        return NullCalibrationAudit(0, 0.5, 0.0, 0.0, 1.0, True)
    ecdf_hi = np.arange(1, n + 1, dtype=np.float64) / float(n)
    ecdf_lo = np.arange(0, n, dtype=np.float64) / float(n)
    ks_d = float(np.max(np.maximum(np.abs(ecdf_hi - p), np.abs(p - ecdf_lo))))
    fpr_05 = float(np.mean(p <= 0.05))
    # Median chi2(1) / 0.4549 genomic inflation lambda
    chi2_vals = (norm.ppf(1.0 - p / 2.0)) ** 2
    lam = float(np.median(chi2_vals) / 0.4549364)
    calibrated = (fpr_05 <= 0.12) and (lam <= 1.35)
    return NullCalibrationAudit(
        n_nulls=int(n),
        mean_p=round(float(np.mean(p)), 4),
        ks_distance_from_uniform=round(ks_d, 4),
        nominal_05_false_positive_rate=round(fpr_05, 4),
        genomic_inflation_lambda=round(lam, 4),
        calibrated=bool(calibrated),
    )
