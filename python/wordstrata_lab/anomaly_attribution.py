"""Spike anomaly detection and artifact vs cultural-burst attribution.

Distinguishes single-book scanning/cataloging spikes (`high match/volume ratio`,
abrupt isolated 1-year outlier) from genuine socio-cultural adoption surges
(diffuse multi-volume growth and sustained Hampel positive shift).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np


@dataclass
class AnomalyEvent:
    year: int
    ppm: float
    hampel_z: float
    match_to_volume_ratio: float
    attribution: str  # "broad_volume_surge" | "concentrated_reprint_or_ocr_spike"

    def to_dict(self) -> Dict[str, object]:
        return {
            "year": int(self.year),
            "ppm": round(self.ppm, 5),
            "hampel_z": round(self.hampel_z, 3),
            "match_to_volume_ratio": round(self.match_to_volume_ratio, 3),
            "attribution": self.attribution,
        }


def detect_and_attribute_spikes(
    years: Sequence[int],
    ppm: Sequence[float],
    match_counts: Sequence[float],
    volume_counts: Sequence[float],
    half_window: int = 5,
    z_threshold: float = 3.5,
) -> Dict[str, object]:
    """Applies rolling Hampel filter and separates diffuse bursts from concentrated artifacts."""
    yr = np.asarray(years, dtype=int)
    x = np.asarray(ppm, dtype=float)
    mc = np.asarray(match_counts, dtype=float)
    vc = np.asarray(volume_counts, dtype=float)
    valid = np.isfinite(x) & (vc > 0)
    yr, x, mc, vc = yr[valid], x[valid], mc[valid], vc[valid]
    order = np.argsort(yr)
    yr, x, mc, vc = yr[order], x[order], mc[order], vc[order]

    n = len(yr)
    if n < 7:
        return {"events": [], "baseline_mv_ratio": 0.0, "anomaly_rate": 0.0}

    mv_ratio = mc / np.maximum(vc, 1.0)
    baseline_mv = float(np.median(mv_ratio))
    mad_mv = max(float(np.median(np.abs(mv_ratio - baseline_mv))) * 1.4826, 0.25)

    events: List[AnomalyEvent] = []
    for i in range(n):
        lo = max(0, i - half_window)
        hi = min(n, i + half_window + 1)
        win = x[lo:hi]
        med = float(np.median(win))
        mad = max(float(np.median(np.abs(win - med))) * 1.4826, 1e-6)
        z = (x[i] - med) / mad
        if z >= z_threshold and x[i] > 1.25 * med:
            # Check neighbor persistence vs isolated spike + abnormal match/volume density
            prev_hi = i > 0 and x[i - 1] > 1.3 * med
            next_hi = i + 1 < n and x[i + 1] > 1.3 * med
            mv_z = (mv_ratio[i] - baseline_mv) / mad_mv
            if mv_z > 3.0 and not (prev_hi or next_hi):
                attr = "concentrated_reprint_or_ocr_spike"
            else:
                attr = "broad_volume_surge"
            events.append(
                AnomalyEvent(
                    year=int(yr[i]),
                    ppm=float(x[i]),
                    hampel_z=float(z),
                    match_to_volume_ratio=float(mv_ratio[i]),
                    attribution=attr,
                )
            )

    return {
        "events": [e.to_dict() for e in events],
        "baseline_mv_ratio": round(baseline_mv, 3),
        "anomaly_rate": round(len(events) / float(n), 4),
    }
