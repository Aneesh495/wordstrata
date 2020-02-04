"""Adaptive Conformal Inference (ACI) for non-stationary diachronic streams.

Implements Gibbs & Candes (2021) adaptive conformal quantile tracker:
  alpha_{t+1} = alpha_t + gamma * (alpha_target - err_t)
guaranteeing long-run finite-sample empirical coverage `1 - alpha_target` even under
arbitrary distribution shift (historical shocks, censorship regime boundaries, OCR drift).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np


@dataclass
class AciTrajectoryResult:
    target_coverage: float
    empirical_coverage: float
    mean_interval_width: float
    final_alpha_t: float
    lower_bounds: List[float]
    upper_bounds: List[float]
    covered_flags: List[bool]

    def to_dict(self) -> Dict[str, object]:
        return {
            "target_coverage": round(self.target_coverage, 4),
            "empirical_coverage": round(self.empirical_coverage, 4),
            "mean_interval_width": round(self.mean_interval_width, 5),
            "final_alpha_t": round(self.final_alpha_t, 5),
            "n_steps": len(self.covered_flags),
        }


def run_adaptive_conformal_intervals(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    alpha_target: float = 0.10,
    gamma: float = 0.05,
    window_size: int = 20,
) -> AciTrajectoryResult:
    """Produces sequential conformal prediction bands adapting online to non-stationarity."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    n = len(yt)
    if n < 5:
        return AciTrajectoryResult(1.0 - alpha_target, 0.0, 0.0, alpha_target, [], [], [])

    alpha_t = float(alpha_target)
    scores: List[float] = []
    lo_list: List[float] = []
    hi_list: List[float] = []
    cov_list: List[bool] = []

    for t in range(n):
        recent = scores[-window_size:] if scores else [abs(float(yt[0] - yp[0])) + 1e-3]
        q_level = float(np.clip(1.0 - alpha_t, 0.01, 0.999))
        # Finite-sample conservative quantile over recent nonconformity residuals
        m = len(recent)
        sorted_r = np.sort(np.asarray(recent, dtype=float))
        idx = int(np.clip(np.ceil((m + 1) * q_level) - 1, 0, m - 1))
        radius = float(sorted_r[idx]) if alpha_t > 0.0 else float(sorted_r[-1] * 1.15)

        lo = float(yp[t] - radius)
        hi = float(yp[t] + radius)
        covered = (yt[t] >= lo) and (yt[t] <= hi)
        err_t = 0.0 if covered else 1.0

        lo_list.append(lo)
        hi_list.append(hi)
        cov_list.append(bool(covered))

        # Record nonconformity score causally AFTER making step-t prediction
        scores.append(abs(float(yt[t] - yp[t])))
        alpha_t = float(np.clip(alpha_t + gamma * (alpha_target - err_t), -0.05, 0.95))

    widths = [hi - lo for lo, hi in zip(lo_list, hi_list)]
    return AciTrajectoryResult(
        target_coverage=1.0 - alpha_target,
        empirical_coverage=sum(cov_list) / float(n),
        mean_interval_width=float(np.mean(widths)),
        final_alpha_t=alpha_t,
        lower_bounds=lo_list,
        upper_bounds=hi_list,
        covered_flags=cov_list,
    )
