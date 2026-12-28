"""Standardized walk-forward model comparison benchmark harness.

Evaluates forecasting families (`persistence`, `damped_holt`, `linear_trend`, `kalman_rts`)
on identical strict walk-forward origin splits (no lookahead) reporting MAE, RMSE,
Diebold-Mariano significance vs persistence, and split-conformal coverage.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum
from typing import Dict, List, Sequence

import numpy as np
from .calibration_diagnostics import diebold_mariano_test, winkler_interval_score
from .state_space_ssm import run_kalman_rts_local_trend


@dataclass
class WalkForwardModelScore:
    model_name: str
    n_eval_steps: int
    mae: float
    rmse: float
    dm_vs_persistence: float
    dm_p_value: float
    winkler_80: float
    coverage_80: float
    weighting_sensitivity: Dict[str, object] | None = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "model_name": self.model_name,
            "n_eval_steps": int(self.n_eval_steps),
            "mae": round(self.mae, 5),
            "rmse": round(self.rmse, 5),
            "dm_vs_persistence": round(self.dm_vs_persistence, 4),
            "dm_p_value": float(self.dm_p_value),
            "winkler_80": round(self.winkler_80, 5),
            "coverage_80": round(self.coverage_80, 4),
            "mae_weighting_sensitivity": self.weighting_sensitivity,
        }



def decade_weighted_error_contrast(
    years: Sequence[int], actual: Sequence[float], model: Sequence[float], baseline: Sequence[float]
) -> Dict[str, object]:
    """Paired absolute-error contrast by observed year and equal observed decade.

    Sparse or partial decades get equal weight only in the second descriptive
    estimand. Neither metric changes chronology, model fit or benchmark ranking.
    """
    yr = np.asarray(years)
    truth, candidate, reference = (np.asarray(x, dtype=float) for x in (actual, model, baseline))
    if (yr.ndim != 1 or yr.dtype.kind not in "iu" or not len(yr)
            or any(x.shape != yr.shape or not np.isfinite(x).all()
                   for x in (truth, candidate, reference))):
        raise ValueError("Expected aligned finite paired forecasts and integer years")
    deltas = np.abs(truth - candidate) - np.abs(truth - reference)
    if not np.isfinite(deltas).all():
        raise ValueError("Nonfinite absolute-error contrast")
    decades = yr // 10 * 10
    groups = []
    for decade in np.unique(decades):
        values = deltas[decades == decade]
        groups.append({"decade": int(decade), "observed_targets": len(values),
                       "mean_absolute_error_delta": fsum(map(float, values)) / len(values)})
    pooled = fsum(map(float, deltas)) / len(deltas)
    balanced = fsum(g["mean_absolute_error_delta"] for g in groups) / len(groups)
    tolerance = float(64 * np.finfo(float).eps * max(1.0, np.max(np.abs(deltas))))
    reversal = ((pooled < -tolerance and balanced > tolerance)
                or (pooled > tolerance and balanced < -tolerance))
    return {"observed_year_weighted_mae_delta": pooled,
            "equal_observed_decade_mae_delta": balanced,
            "year_minus_equal_decade": pooled - balanced,
            "strict_direction_reversal": bool(reversal),
            "zero_tolerance": tolerance,
            "observed_decades": len(groups),
            "by_decade": groups,
            "scope": "Negative favors model vs persistence; observed years only, no selection change"}



def _damped_holt_forecast(train_y: np.ndarray, alpha: float = 0.45, beta: float = 0.15, phi: float = 0.85) -> float:
    if len(train_y) < 2:
        return float(train_y[-1]) if len(train_y) else 0.0
    level = float(train_y[0])
    trend = float(train_y[1] - train_y[0])
    for y in train_y[1:]:
        prev_lvl = level
        level = alpha * float(y) + (1.0 - alpha) * (level + phi * trend)
        trend = beta * (level - prev_lvl) + (1.0 - beta) * phi * trend
    return level + phi * trend


def run_walk_forward_benchmark(
    years: Sequence[int],
    log_rates: Sequence[float],
    obs_mask: Sequence[bool],
    min_train_len: int = 20,
) -> List[Dict[str, object]]:
    """Runs causal 1-step-ahead walk-forward CV across 4 models without leakage."""
    yr = np.asarray(years, dtype=int)
    y = np.asarray(log_rates, dtype=float)
    ok = np.asarray(obs_mask, dtype=bool) & np.isfinite(y)
    yr, y = yr[ok], y[ok]
    order = np.argsort(yr)
    yr, y = yr[order], y[order]

    n = len(y)
    if n <= min_train_len + 8:
        return []

    preds: Dict[str, List[float]] = {
        "persistence": [],
        "damped_holt": [],
        "local_linear_ols": [],
        "kalman_rts_ssm": [],
    }
    actuals: List[float] = []

    for split in range(min_train_len, n):
        train_yr = yr[:split]
        train_y = y[:split]
        actuals.append(float(y[split]))

        preds["persistence"].append(float(train_y[-1]))
        preds["damped_holt"].append(_damped_holt_forecast(train_y))

        # Recent 25-year local OLS slope extrapolation
        win = train_y[-25:]
        wt = np.arange(len(win), dtype=float)
        sl, ic = np.polyfit(wt, win, 1)
        preds["local_linear_ols"].append(float(ic + sl * len(win)))

        # Strictly past-only Kalman RTS smoothing state extrapolated 1 year
        sm = run_kalman_rts_local_trend(
            train_yr.tolist(),
            train_y.tolist(),
            [True] * len(train_y),
        )
        last_lvl = sm.smoothed_level[-1]
        last_ann_sl = sm.smoothed_slope_per_decade[-1] / 10.0
        preds["kalman_rts_ssm"].append(float(last_lvl + last_ann_sl))

    yt = np.asarray(actuals, dtype=float)
    p_base = np.asarray(preds["persistence"], dtype=float)
    scores: List[WalkForwardModelScore] = []

    for name, plist in preds.items():
        pm = np.asarray(plist, dtype=float)
        err = yt - pm
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err**2)))
        dm = diebold_mariano_test(yt.tolist(), pm.tolist(), p_base.tolist(), horizon_h=1)
        # Expanding split-conformal radius from first half of validation residuals (causal)
        half = max(4, len(err) // 2)
        q80 = float(np.quantile(np.abs(err[:half]), 0.80))
        eval_yt = yt[half:]
        eval_pm = pm[half:]
        wk = winkler_interval_score(eval_yt.tolist(), (eval_pm - q80).tolist(), (eval_pm + q80).tolist(), alpha=0.2)
        scores.append(
            WalkForwardModelScore(
                model_name=name,
                n_eval_steps=len(yt),
                mae=mae,
                rmse=rmse,
                dm_vs_persistence=dm.dm_stat,
                dm_p_value=dm.p_value_two_sided,
                winkler_80=wk["winkler_score"],
                coverage_80=wk["empirical_coverage"],
                weighting_sensitivity=decade_weighted_error_contrast(yr[min_train_len:], yt, pm, p_base),
            )
        )

    scores.sort(key=lambda s: s.rmse)
    return [s.to_dict() for s in scores]
