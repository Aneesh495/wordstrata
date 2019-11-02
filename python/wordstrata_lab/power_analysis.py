"""Monte Carlo statistical power and minimum detectable effect (MDE) curves.

Because historical corpora undergo massive exposure growth from the 18th to 21st
centuries and impose hard left-censoring thresholds (Google Books v3 threshold = 40
matches), naive normal-approximation power formulas misstate detectability of
lexical shifts. This module evaluates empirical Type I error calibration and power
under censored Negative Binomial (NB2) dynamics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
from .models_counts import fit_negbin_censored_offset


@dataclass
class PowerCurvePoint:
    true_slope_per_decade: float
    censor_floor: int
    baseline_ppm: float
    n_trials: int
    empirical_power: float
    mean_estimated_slope: float
    bias: float
    median_censored_fraction: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "true_slope_per_decade": round(self.true_slope_per_decade, 4),
            "censor_floor": int(self.censor_floor),
            "baseline_ppm": round(self.baseline_ppm, 4),
            "n_trials": int(self.n_trials),
            "empirical_power": round(self.empirical_power, 4),
            "mean_estimated_slope": round(self.mean_estimated_slope, 4),
            "bias": round(self.bias, 4),
            "median_censored_fraction": round(self.median_censored_fraction, 4),
        }


def simulate_censored_nb2_power(
    true_slope_per_decade: float,
    baseline_ppm: float = 1.5,
    n_years: int = 80,
    start_exposure: float = 1.5e8,
    end_exposure: float = 1.2e10,
    overdispersion_alpha: float = 0.08,
    censor_floor: int = 40,
    n_trials: int = 24,
    bootstrap_reps: int = 24,
    seed: int = 20260401,
) -> PowerCurvePoint:
    """Estimates empirical CI-exclusion power and bias of censored NB2 regression."""
    rng = np.random.default_rng(seed)
    years = np.arange(1900, 1900 + n_years, dtype=np.int64)
    exposure = np.geomspace(start_exposure, end_exposure, num=n_years)
    log_exposure = np.log(exposure)
    t_dec = (years.astype(float) - float(np.mean(years))) / 10.0

    # Gamma-Poisson mixture parameter shape = 1 / alpha
    shape = 1.0 / max(overdispersion_alpha, 1e-4)
    intercept = np.log(max(baseline_ppm, 1e-6) / 1e6)

    rejects = 0
    slopes: List[float] = []
    cens_fracs: List[float] = []

    for trial_idx in range(n_trials):
        eta = intercept + true_slope_per_decade * t_dec + log_exposure
        mu = np.exp(np.clip(eta, -20.0, 22.0))
        lam = rng.gamma(shape=shape, scale=mu / shape)
        counts = rng.poisson(lam)
        cens_mask = counts <= censor_floor
        obs_counts = np.where(cens_mask, float(censor_floor), counts.astype(float))
        status_codes = np.where(cens_mask, 0, 1)
        cens_fracs.append(float(np.mean(cens_mask)))

        fit = fit_negbin_censored_offset(
            years=years,
            counts=obs_counts,
            log_exposure=log_exposure,
            status_codes=status_codes,
            censor_floor_corpus=float(censor_floor),
            bootstrap_reps=bootstrap_reps,
            seed=seed + trial_idx,
        )
        slopes.append(fit.slope_per_decade)
        ci_excludes_zero = fit.slope_ci_low > 0.0 or fit.slope_ci_high < 0.0
        direction_ok = true_slope_per_decade == 0.0 or (fit.slope_per_decade * true_slope_per_decade > 0.0)
        if fit.converged and ci_excludes_zero and direction_ok:
            rejects += 1

    mean_est = float(np.mean(slopes))
    return PowerCurvePoint(
        true_slope_per_decade=true_slope_per_decade,
        censor_floor=censor_floor,
        baseline_ppm=baseline_ppm,
        n_trials=n_trials,
        empirical_power=rejects / float(n_trials),
        mean_estimated_slope=mean_est,
        bias=mean_est - true_slope_per_decade,
        median_censored_fraction=float(np.median(cens_fracs)),
    )


def compute_mde_grid(
    slopes: Sequence[float] = (0.0, 0.04, 0.08, 0.14, 0.22),
    censor_floors: Sequence[int] = (40, 200),
    n_trials: int = 30,
) -> Dict[str, object]:
    """Sweeps effect sizes and censoring floors to produce empirical power & bias tables."""
    grid: List[Dict[str, object]] = []
    for idx, floor in enumerate(censor_floors):
        for jdx, sl in enumerate(slopes):
            pt = simulate_censored_nb2_power(
                true_slope_per_decade=float(sl),
                censor_floor=int(floor),
                n_trials=n_trials,
                seed=7100 + idx * 100 + jdx,
            )
            grid.append(pt.to_dict())

    # Identify approximate 80% power MDE per censor_floor
    mde_summary: Dict[str, float | None] = {}
    for floor in censor_floors:
        passing = [
            row["true_slope_per_decade"]
            for row in grid
            if row["censor_floor"] == floor and float(row["empirical_power"]) >= 0.80 and float(row["true_slope_per_decade"]) > 0.0
        ]
        mde_summary[f"floor_{floor}"] = float(min(passing)) if passing else None

    return {"power_grid": grid, "mde_80pct": mde_summary}
