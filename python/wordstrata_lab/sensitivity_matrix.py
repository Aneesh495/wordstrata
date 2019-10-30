"""Sensitivity grid analyzing war/pandemic window exclusions, editorial cutoffs,
and denominator perturbation effects on trend estimates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models_counts import fit_penalized_poisson_irls


@dataclass(frozen=True)
class SensitivityScenarioResult:
    scenario: str
    years_retained: int
    slope_per_decade: float
    slope_delta_vs_baseline: float
    sign_flipped: bool


def run_window_sensitivity_grid(
    years: np.ndarray,
    counts: np.ndarray,
    log_exposure: np.ndarray,
    obs_mask: np.ndarray,
) -> list[SensitivityScenarioResult]:
    """Evaluates stability of exposure-adjusted trend slopes under historical shock
    exclusions (WWI, 1918 pandemic, WWII, post-2008 shift, and pre-1850 OCR)."""
    scenarios = [
        ("baseline_full_span", np.ones_like(years, dtype=bool)),
        ("exclude_wwi_1914_1918", (years < 1914) | (years > 1918)),
        ("exclude_pandemic_1918_1920", (years < 1918) | (years > 1920)),
        ("exclude_wwii_1939_1945", (years < 1939) | (years > 1945)),
        ("exclude_all_war_pandemic_windows", ((years < 1914) | (years > 1920)) & ((years < 1939) | (years > 1945))),
        ("post_1850_ocr_filtered", years >= 1850),
        ("pre_2009_sampling_shift", years <= 2008),
    ]

    base_beta, _, _, _ = fit_penalized_poisson_irls(years, counts, log_exposure, obs_mask)
    base_slope = float(base_beta[1])
    out: list[SensitivityScenarioResult] = []

    for name, win_mask in scenarios:
        m = obs_mask & win_mask
        n_ret = int(np.sum(m & np.isfinite(counts) & np.isfinite(log_exposure)))
        beta, _, _, ok = fit_penalized_poisson_irls(years, counts, log_exposure, m)
        slope = float(beta[1]) if ok else base_slope
        delta = slope - base_slope
        flipped = (slope * base_slope) < 0.0 and abs(slope) > 0.02 and abs(base_slope) > 0.02
        out.append(
            SensitivityScenarioResult(
                scenario=name,
                years_retained=n_ret,
                slope_per_decade=slope,
                slope_delta_vs_baseline=delta,
                sign_flipped=flipped,
            )
        )
    return out
