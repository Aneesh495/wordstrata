"""Regional lexical divergence indices: Hellinger convergence curves and
transatlantic spelling-family alignment half-life estimators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class TransatlanticDivergenceReport:
    """Measures convergence/divergence across paired US vs UK spelling families."""

    pair_label: str
    mean_hellinger: float
    early_era_hellinger: float
    late_era_hellinger: float
    net_convergence_delta: float
    americanization_slope_per_decade: float
    crossover_year_50pct: int | None


def hellinger_divergence(p: Sequence[float], q: Sequence[float]) -> float:
    """Hellinger distance in `[0, 1]` between two non-negative distributions."""
    pa = np.maximum(0.0, np.asarray(p, dtype=np.float64))
    qa = np.maximum(0.0, np.asarray(q, dtype=np.float64))
    sa = float(np.sum(pa))
    sb = float(np.sum(qa))
    if sa <= 0.0 or sb <= 0.0:
        return 0.0
    pa /= sa
    qa /= sb
    return float(np.clip(np.sqrt(0.5 * np.sum((np.sqrt(pa) - np.sqrt(qa)) ** 2)), 0.0, 1.0))


def analyze_regional_convergence(
    pair_label: str,
    years: Sequence[int],
    us_variant_in_us: Sequence[float],
    gb_variant_in_us: Sequence[float],
    us_variant_in_gb: Sequence[float],
    gb_variant_in_gb: Sequence[float],
) -> TransatlanticDivergenceReport:
    """Tracks annual regional Hellinger divergence and British-corpus Americanization slope."""
    yrs = np.asarray(years, dtype=np.float64)
    u_us = np.maximum(0.0, np.asarray(us_variant_in_us, dtype=np.float64))
    g_us = np.maximum(0.0, np.asarray(gb_variant_in_us, dtype=np.float64))
    u_gb = np.maximum(0.0, np.asarray(us_variant_in_gb, dtype=np.float64))
    g_gb = np.maximum(0.0, np.asarray(gb_variant_in_gb, dtype=np.float64))

    if yrs.size < 4:
        return TransatlanticDivergenceReport(pair_label, 0.0, 0.0, 0.0, 0.0, 0.0, None)

    dists: list[float] = []
    us_share_in_gb: list[float] = []
    valid_yrs: list[float] = []

    for i in range(yrs.size):
        tot_us = u_us[i] + g_us[i]
        tot_gb = u_gb[i] + g_gb[i]
        if tot_us <= 0.0 or tot_gb <= 0.0:
            continue
        hd = hellinger_divergence([u_us[i], g_us[i]], [u_gb[i], g_gb[i]])
        dists.append(hd)
        us_share_in_gb.append(float(u_gb[i] / tot_gb))
        valid_yrs.append(float(yrs[i]))

    if len(dists) < 4:
        return TransatlanticDivergenceReport(pair_label, 0.0, 0.0, 0.0, 0.0, 0.0, None)

    split = len(dists) // 3
    early_h = float(np.mean(dists[: max(1, split)]))
    late_h = float(np.mean(dists[-max(1, split) :]))
    vy = np.asarray(valid_yrs, dtype=np.float64)
    sh = np.asarray(us_share_in_gb, dtype=np.float64)
    t_dec = (vy - float(np.mean(vy))) / 10.0
    slope = float(np.cov(t_dec, sh, bias=True)[0, 1] / max(1e-9, float(np.var(t_dec))))
    intercept = float(np.mean(sh))

    crossover: int | None = None
    if abs(slope) > 0.005:
        yr_c = int(round(float(np.mean(vy)) + ((0.5 - intercept) / slope) * 10.0))
        if int(vy.min()) - 30 <= yr_c <= int(vy.max()) + 30:
            crossover = yr_c

    return TransatlanticDivergenceReport(
        pair_label=pair_label,
        mean_hellinger=round(float(np.mean(dists)), 4),
        early_era_hellinger=round(early_h, 4),
        late_era_hellinger=round(late_h, 4),
        net_convergence_delta=round(late_h - early_h, 4),
        americanization_slope_per_decade=round(slope, 5),
        crossover_year_50pct=crossover,
    )
