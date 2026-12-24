"""Adaptive Conformal Inference (ACI) for non-stationary diachronic streams.

Implements Gibbs & Candes (2021) adaptive conformal quantile tracker:
  alpha_{t+1} = alpha_t + gamma * (alpha_target - err_t)
The clipped finite-window implementation below is heuristic, not the original
unbounded ACI guarantee. Reports distinguish finite rank support from empirical
coverage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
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
    finite_rank_supported_flags: List[bool] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        supported = [covered for covered, valid in zip(self.covered_flags, self.finite_rank_supported_flags) if valid]
        return {
            "target_coverage": round(self.target_coverage, 4),
            "empirical_coverage": round(self.empirical_coverage, 4),
            "mean_interval_width": round(self.mean_interval_width, 5),
            "final_alpha_t": round(self.final_alpha_t, 5),
            "n_steps": len(self.covered_flags),
            "finite_rank_supported_steps": len(supported),
            "unsupported_steps": len(self.covered_flags) - len(supported),
            "supported_empirical_coverage": round(sum(supported) / len(supported), 4) if supported else None,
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
    if (yt.ndim != 1 or yp.shape != yt.shape or not np.isfinite(yt).all()
            or not np.isfinite(yp).all()):
        raise ValueError("Expected aligned finite one-dimensional series")
    if not 0 < alpha_target < 1 or not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("Expected alpha in (0,1) and positive finite gamma")
    if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 1:
        raise ValueError("window_size must be a positive integer")
    n = len(yt)
    if n < 5:
        return AciTrajectoryResult(1.0 - alpha_target, 0.0, 0.0, alpha_target, [], [], [])

    alpha_t = float(alpha_target)
    scores: List[float] = []
    lo_list: List[float] = []
    hi_list: List[float] = []
    cov_list: List[bool] = []
    support_list: List[bool] = []

    for t in range(n):
        recent = scores[-window_size:]
        q_level = float(np.clip(1.0 - alpha_t, 0.01, 0.999))
        m = len(recent)
        # Never observe the current outcome to construct its band. A finite
        # cold-start band is a placeholder, not a calibrated prediction.
        rank = int(np.ceil((m + 1) * q_level))
        supported = m > 0 and 0 < alpha_t < 1 and 1 <= rank <= m and q_level == 1.0 - alpha_t
        support_list.append(supported)
        if not recent:
            radius = 0.0
        else:
            sorted_r = np.sort(np.asarray(recent, dtype=float))
            idx = max(0, min(rank - 1, m - 1))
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
        finite_rank_supported_flags=support_list,
    )
