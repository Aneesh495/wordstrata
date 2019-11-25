"""Spectral periodicity, Fisher's g harmonic test, and SSA trajectory decomposition.

Quantifies cyclical publishing rhythms (such as quadrennial political election cycles
in State of the Union / Inaugural prose or decadal editorial bursts) versus long-run
secular trend variance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np


@dataclass
class SpectralAnalysisResult:
    n_years: int
    dominant_period_years: float | None
    dominant_power_share: float
    fishers_g_stat: float
    fishers_g_p_approx: float
    low_freq_trend_share: float
    high_freq_cycle_share: float
    ssa_first_component_r2: float
    top_periods: List[Dict[str, float]]

    def to_dict(self) -> Dict[str, object]:
        return {
            "n_years": int(self.n_years),
            "dominant_period_years": round(self.dominant_period_years, 2) if self.dominant_period_years is not None else None,
            "dominant_power_share": round(self.dominant_power_share, 4),
            "fishers_g_stat": round(self.fishers_g_stat, 4),
            "fishers_g_p_approx": float(self.fishers_g_p_approx),
            "low_freq_trend_share": round(self.low_freq_trend_share, 4),
            "high_freq_cycle_share": round(self.high_freq_cycle_share, 4),
            "ssa_first_component_r2": round(self.ssa_first_component_r2, 4),
            "top_periods": self.top_periods,
        }


def _hankel_ssa_rank1_share(y_detrended: np.ndarray, window_l: int = 12) -> float:
    """Computes fraction of detrended variance explained by leading Singular Spectrum mode."""
    n = len(y_detrended)
    L = max(3, min(window_l, n // 3))
    K = n - L + 1
    if K < 3:
        return 0.0
    traj = np.column_stack([y_detrended[i : i + L] for i in range(K)])
    _, s, _ = np.linalg.svd(traj, full_matrices=False)
    tot = float(np.sum(s * s))
    return float((s[0] * s[0]) / max(tot, 1e-12)) if len(s) > 0 else 0.0


def analyze_periodogram_and_ssa(
    years: Sequence[int],
    values: Sequence[float],
    ssa_window: int = 12,
) -> SpectralAnalysisResult:
    """Runs linearly-detrended Hann-windowed FFT periodogram and Fisher's exact g test."""
    yr = np.asarray(years, dtype=float)
    y = np.asarray(values, dtype=float)
    valid = np.isfinite(y)
    yr = yr[valid]
    y = y[valid]
    order = np.argsort(yr)
    yr = yr[order]
    y = y[order]

    n = len(y)
    if n < 12:
        return SpectralAnalysisResult(n, None, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, [])

    # Linearly detrend before tapering so secular ramp does not mask short-period peaks
    tc = yr - float(np.mean(yr))
    slope, intercept = np.polyfit(tc, y, 1)
    y_det = y - (intercept + slope * tc)

    window = np.hanning(n)
    w_norm = float(np.sum(window * window))
    y_tap = y_det * window
    fft_vals = np.fft.rfft(y_tap)
    freqs = np.fft.rfftfreq(n, d=1.0)
    # Exclude DC frequency 0
    pos_mask = freqs > 0.0
    freqs = freqs[pos_mask]
    powers = (np.abs(fft_vals[pos_mask]) ** 2) / max(w_norm, 1e-12)
    m = len(powers)
    if m == 0 or float(np.sum(powers)) <= 1e-12:
        return SpectralAnalysisResult(n, None, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, [])

    total_pow = float(np.sum(powers))
    # Fisher's g statistic: max(I_k) / sum(I_k) with finite-m Bonferroni upper bound
    max_idx = int(np.argmax(powers))
    g_stat = float(powers[max_idx] / total_pow)
    p_approx = min(1.0, float(m * ((1.0 - g_stat) ** max(m - 1, 1))))

    periods = 1.0 / freqs
    top_order = np.argsort(-powers)[:5]
    top_list = [
        {
            "period_years": round(float(periods[i]), 2),
            "power_share": round(float(powers[i] / total_pow), 4),
        }
        for i in top_order
    ]

    # Split low-frequency (>=12 yr period) vs high-frequency (<12 yr period) variance
    low_share = float(np.sum(powers[periods >= 12.0]) / total_pow)
    high_share = float(np.sum(powers[periods < 12.0]) / total_pow)
    ssa_r2 = _hankel_ssa_rank1_share(y_det, window_l=ssa_window)

    return SpectralAnalysisResult(
        n_years=n,
        dominant_period_years=float(periods[max_idx]),
        dominant_power_share=g_stat,
        fishers_g_stat=g_stat,
        fishers_g_p_approx=p_approx,
        low_freq_trend_share=low_share,
        high_freq_cycle_share=high_share,
        ssa_first_component_r2=ssa_r2,
        top_periods=top_list,
    )
