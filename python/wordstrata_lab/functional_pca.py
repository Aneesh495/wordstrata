"""Functional Data Analysis (P-spline smoothing, Functional PCA, and silhouette clustering).

Represents a cohort of irregularly observed historical trajectories (with missing or
censored years) on a shared functional domain using penalized cubic B-splines (Eilers &
Marx P-splines), extracts orthogonal Functional Principal Components via SVD of centered
coefficients, and clusters words by normalized trajectory shape.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np


@dataclass
class FunctionalPcaResult:
    n_curves: int
    grid_years: List[int]
    explained_variance_ratios: List[float]
    eigenfunctions: np.ndarray  # shape (n_components, T)
    scores: np.ndarray  # shape (n_curves, n_components)
    cluster_assignments: List[int]

    def to_dict(self) -> Dict[str, object]:
        return {
            "n_curves": int(self.n_curves),
            "grid_span": [int(self.grid_years[0]), int(self.grid_years[-1])] if self.grid_years else [],
            "explained_variance_ratios": [round(float(x), 4) for x in self.explained_variance_ratios],
            "cluster_counts": {
                int(c): int(sum(1 for x in self.cluster_assignments if x == c))
                for c in sorted(set(self.cluster_assignments))
            },
        }


def _bspline_basis_cubic(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Evaluates uniform degree-3 Cox-de Boor B-spline design matrix B(x)."""
    # Pad knots at both boundaries by degree d = 3
    d = 3
    t_aug = np.concatenate(
        [
            np.repeat(knots[0], d),
            knots,
            np.repeat(knots[-1], d),
        ]
    )
    m = len(t_aug) - 1
    n_obs = len(x)
    B = np.zeros((n_obs, m), dtype=float)
    for j in range(m):
        lo, hi = t_aug[j], t_aug[j + 1]
        if j == m - d - 1:
            B[:, j] = ((x >= lo) & (x <= hi)).astype(float)
        else:
            B[:, j] = ((x >= lo) & (x < hi)).astype(float)

    for k in range(1, d + 1):
        cols = m - k
        B_next = np.zeros((n_obs, cols), dtype=float)
        for j in range(cols):
            den1 = t_aug[j + k] - t_aug[j]
            den2 = t_aug[j + k + 1] - t_aug[j + 1]
            left = ((x - t_aug[j]) / den1) * B[:, j] if den1 > 1e-12 else 0.0
            right = ((t_aug[j + k + 1] - x) / den2) * B[:, j + 1] if den2 > 1e-12 else 0.0
            B_next[:, j] = left + right
        B = B_next
    return B


def smooth_pspline_curve(
    years: Sequence[int],
    values: Sequence[float],
    obs_mask: Sequence[bool],
    eval_grid: np.ndarray,
    n_knots: int = 12,
    penalty_lambda: float = 2.0,
) -> np.ndarray:
    """Fits second-difference penalized B-spline over observed years and evaluates on `eval_grid`."""
    yr = np.asarray(years, dtype=float)
    y = np.asarray(values, dtype=float)
    ok = np.asarray(obs_mask, dtype=bool) & np.isfinite(y)
    if int(np.sum(ok)) < 4:
        return np.zeros(len(eval_grid), dtype=float)

    t_min, t_max = float(eval_grid[0]), float(eval_grid[-1])
    span = max(t_max - t_min, 1.0)
    x_obs = np.clip((yr[ok] - t_min) / span, 0.0, 1.0)
    x_eval = np.clip((eval_grid.astype(float) - t_min) / span, 0.0, 1.0)

    knots = np.linspace(0.0, 1.0, max(n_knots, 5))
    B_obs = _bspline_basis_cubic(x_obs, knots)
    B_eval = _bspline_basis_cubic(x_eval, knots)
    p = B_obs.shape[1]

    # Second-order difference penalty matrix D2
    D2 = np.diff(np.eye(p), n=2, axis=0)
    P = penalty_lambda * (D2.T @ D2) + 1e-6 * np.eye(p)
    coef = np.linalg.solve(B_obs.T @ B_obs + P, B_obs.T @ y[ok])
    return B_eval @ coef


def run_functional_pca_cohort(
    grid_years: Sequence[int],
    curves_values: Sequence[Sequence[float]],
    curves_masks: Sequence[Sequence[bool]],
    n_components: int = 3,
    n_clusters: int = 3,
    seed: int = 42,
) -> FunctionalPcaResult:
    """Smooths each lexical trajectory, normalizes amplitude, extracts FPCA modes, and clusters."""
    grid = np.asarray(grid_years, dtype=int)
    n_c = len(curves_values)
    if n_c < 3 or len(grid) < 6:
        return FunctionalPcaResult(n_c, grid.tolist(), [], np.zeros((0, len(grid))), np.zeros((n_c, 0)), [0] * n_c)

    smoothed = np.vstack(
        [
            smooth_pspline_curve(grid, vals, mask, grid.astype(float))
            for vals, mask in zip(curves_values, curves_masks)
        ]
    )
    # Center and unit-norm per curve to isolate temporal trajectory shapes
    means = np.mean(smoothed, axis=1, keepdims=True)
    stds = np.maximum(np.std(smoothed, axis=1, keepdims=True), 1e-6)
    Z = (smoothed - means) / stds

    mean_fn = np.mean(Z, axis=0, keepdims=True)
    Zc = Z - mean_fn
    _, s, vt = np.linalg.svd(Zc, full_matrices=False)
    tot_var = max(float(np.sum(s * s)), 1e-12)
    k = min(n_components, len(s))
    expl = [(float(s[i] * s[i]) / tot_var) for i in range(k)]
    eigenfuncs = vt[:k]
    scores = Zc @ eigenfuncs.T

    # Deterministic k-means on FPCA scores
    rng = np.random.default_rng(seed)
    c_k = min(max(n_clusters, 1), n_c)
    init_idx = np.linspace(0, n_c - 1, c_k, dtype=int)
    centroids = scores[init_idx].copy()
    labels = np.zeros(n_c, dtype=int)
    for _ in range(25):
        dists = np.sum((scores[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        new_lbl = np.argmin(dists, axis=1)
        if np.array_equal(new_lbl, labels):
            break
        labels = new_lbl
        for cid in range(c_k):
            m = labels == cid
            if np.any(m):
                centroids[cid] = np.mean(scores[m], axis=0)
            else:
                centroids[cid] = scores[rng.integers(0, n_c)]

    return FunctionalPcaResult(
        n_curves=n_c,
        grid_years=grid.tolist(),
        explained_variance_ratios=expl,
        eigenfunctions=eigenfuncs,
        scores=scores,
        cluster_assignments=labels.tolist(),
    )
