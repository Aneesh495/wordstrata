"""Isotonic PAV calibration, quantile pinball intervals, and lag permutation attribution.

Augments sequence forecasting models (`models_sequence.py` and `sequence_transformer.py`)
with strictly post-hoc distribution-free calibration evaluated solely on validation splits:
1. Exact Pool Adjacent Violators (PAV) isotonic regression mapping predicted occurrence
   probabilities to monotone calibrated empirical probabilities.
2. Pinball-loss quantile residual offsets for asymmetric `[q10, q90]` interval coverage.
3. Lag-feature permutation importance quantifying how much MSE increases when each
   lookback offset or cohort covariate is shuffled across test windows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence

import numpy as np


@dataclass
class IsotonicModel:
    knots_x: np.ndarray
    knots_y: np.ndarray

    def predict(self, scores: Sequence[float]) -> np.ndarray:
        arr = np.asarray(scores, dtype=float)
        if len(self.knots_x) == 0:
            return np.clip(arr, 0.0, 1.0)
        return np.interp(arr, self.knots_x, self.knots_y)


def fit_isotonic_pav(pred_probs: Sequence[float], binary_targets: Sequence[int]) -> IsotonicModel:
    """Fits exact O(N log N) Pool Adjacent Violators isotonic calibration curve."""
    x = np.asarray(pred_probs, dtype=float)
    y = np.asarray(binary_targets, dtype=float)
    n = len(x)
    if n == 0:
        return IsotonicModel(np.array([0.0, 1.0]), np.array([0.0, 1.0]))

    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ys = y[order]

    # Stack of [sum_y, count, sum_x] blocks ensuring monotonic non-decreasing block means
    blocks: List[List[float]] = []
    for xi, yi in zip(xs, ys):
        blocks.append([float(yi), 1.0, float(xi)])
        while len(blocks) >= 2:
            b1 = blocks[-2]
            b2 = blocks[-1]
            if (b1[0] / b1[1]) > (b2[0] / b2[1]):
                b1[0] += b2[0]
                b1[1] += b2[1]
                b1[2] += b2[2]
                blocks.pop()
            else:
                break

    # Expand block means across unique sorted x coordinates
    kx = np.array([b[2] / b[1] for b in blocks], dtype=float)
    ky = np.clip(np.array([b[0] / b[1] for b in blocks], dtype=float), 0.0, 1.0)
    return IsotonicModel(knots_x=kx, knots_y=ky)


def brier_and_ece(probs: Sequence[float], targets: Sequence[int], n_bins: int = 8) -> Dict[str, float]:
    """Computes Brier score, Expected Calibration Error (ECE), and log-loss."""
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    y = np.asarray(targets, dtype=float)
    if len(p) == 0:
        return {"brier": 0.0, "ece": 0.0, "log_loss": 0.0}

    brier = float(np.mean((p - y) ** 2))
    logloss = -float(np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(p))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        cnt = int(np.sum(in_bin))
        if cnt > 0:
            acc = float(np.mean(y[in_bin]))
            conf = float(np.mean(p[in_bin]))
            ece += (cnt / n) * abs(acc - conf)
    return {"brier": round(brier, 5), "ece": round(ece, 5), "log_loss": round(logloss, 5)}


def asymmetric_quantile_residuals(
    val_preds: Sequence[float],
    val_targets: Sequence[float],
    q_low: float = 0.1,
    q_high: float = 0.9,
) -> Dict[str, float]:
    """Computes split-conformal asymmetric residual offsets around point predictions."""
    r = np.asarray(val_targets, dtype=float) - np.asarray(val_preds, dtype=float)
    if len(r) == 0:
        return {"offset_low": 0.0, "offset_high": 0.0, "median_bias": 0.0}
    return {
        "offset_low": round(float(np.quantile(r, q_low)), 5),
        "offset_high": round(float(np.quantile(r, q_high)), 5),
        "median_bias": round(float(np.median(r)), 5),
    }


def pinball_loss(y_true: Sequence[float], y_pred_q: Sequence[float], quantile: float) -> float:
    """Computes mean quantile pinball check loss."""
    e = np.asarray(y_true, dtype=float) - np.asarray(y_pred_q, dtype=float)
    return float(np.mean(np.maximum(quantile * e, (quantile - 1.0) * e)))


def permutation_feature_importance(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: Sequence[str],
    n_repeats: int = 8,
    seed: int = 2026,
) -> List[Dict[str, object]]:
    """Measures delta-RMSE when each column of `X_test` is randomly permuted."""
    rng = np.random.default_rng(seed)
    base_pred = predict_fn(X_test)
    base_rmse = float(np.sqrt(np.mean((base_pred - y_test) ** 2)))
    out: List[Dict[str, object]] = []
    for col in range(X_test.shape[1]):
        rmses = []
        X_perm = X_test.copy()
        for _ in range(n_repeats):
            X_perm[:, col] = rng.permutation(X_test[:, col])
            p_col = predict_fn(X_perm)
            rmses.append(float(np.sqrt(np.mean((p_col - y_test) ** 2))))
        mean_rmse = float(np.mean(rmses))
        out.append(
            {
                "feature": feature_names[col] if col < len(feature_names) else f"f_{col}",
                "delta_rmse": round(mean_rmse - base_rmse, 5),
                "relative_rmse_ratio": round(mean_rmse / max(base_rmse, 1e-8), 4),
            }
        )
    out.sort(key=lambda r: float(r["delta_rmse"]), reverse=True)
    return out
