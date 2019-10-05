"""OCR artifact quantification, medial-s confusion decay, author/volume concentration,
and sensitivity analyses for editorial/reprint lag."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .denominators import parse_series_arrays


@dataclass(frozen=True)
class OcrMedialSReport:
    artifact_term: str
    clean_term: str
    corpus: str
    pre_1820_artifact_share: float | None
    mid_1850_artifact_share: float | None
    post_1900_artifact_share: float | None
    transition_midpoint_year: int | None
    caveat: str


@dataclass(frozen=True)
class ConcentrationMetrics:
    term: str
    corpus: str
    mean_matches_per_volume: float
    p95_matches_per_volume: float
    max_matches_per_volume: float
    peak_burst_year: int | None
    freq_vs_vol_spearman_r: float | None


def analyze_medial_s_confusion(
    artifact_series: dict[str, Any],
    clean_series: dict[str, Any],
) -> OcrMedialSReport:
    """Quantifies historical long-s OCR confusion (e.g., `beft` vs `best`) across eras.
    Explicitly states that aggregate series cannot isolate reprint editions or resolve
    ambiguous lexical collisions (`fame` vs `same`) without page-level images."""
    y_a, m_a, _, p_a, st_a = parse_series_arrays(artifact_series)
    y_c, m_c, _, p_c, st_c = parse_series_arrays(clean_series)

    common_years = sorted(set(y_a.tolist()) & set(y_c.tolist()))
    idx_a = {int(y): i for i, y in enumerate(y_a)}
    idx_c = {int(y): i for i, y in enumerate(y_c)}

    shares: list[tuple[int, float]] = []
    for y in common_years:
        ia, ic = idx_a[y], idx_c[y]
        if st_a[ia] == 1 and st_c[ic] == 1:
            denom = m_a[ia] + m_c[ic]
            if denom > 0:
                shares.append((y, float(m_a[ia] / denom)))

    def era_mean(y0: int, y1: int) -> float | None:
        vals = [s for yr, s in shares if y0 <= yr <= y1]
        return float(np.mean(vals)) if vals else None

    # Find last year where artifact share >= 0.05 (5% of combined pair)
    above = [yr for yr, s in shares if s >= 0.05]
    midpoint = int(max(above)) if above else None

    return OcrMedialSReport(
        artifact_term=artifact_series["canonical_term"],
        clean_term=clean_series["canonical_term"],
        corpus=artifact_series["corpus"],
        pre_1820_artifact_share=era_mean(1700, 1820),
        mid_1850_artifact_share=era_mean(1840, 1870),
        post_1900_artifact_share=era_mean(1900, 2019),
        transition_midpoint_year=midpoint,
        caveat=(
            "Aggregate ngram counts cannot separate original-edition long-s typography from "
            "later reprints with misdated publication metadata, nor disambiguate homographs "
            "such as OCR 'fame' vs legitimate noun 'fame'."
        ),
    )


def analyze_volume_concentration(series_dict: dict[str, Any]) -> ConcentrationMetrics:
    """Measures match-per-volume burstiness and frequency-vs-volume rank divergence."""
    years, matches, vols, ppm, st = parse_series_arrays(series_dict)
    valid = (st == 1) & (vols > 0) & (matches > 0)
    if not np.any(valid):
        return ConcentrationMetrics(
            term=series_dict["canonical_term"],
            corpus=series_dict["corpus"],
            mean_matches_per_volume=0.0,
            p95_matches_per_volume=0.0,
            max_matches_per_volume=0.0,
            peak_burst_year=None,
            freq_vs_vol_spearman_r=None,
        )
    ratios = matches[valid] / vols[valid]
    valid_years = years[valid]
    peak_idx = int(np.argmax(ratios))

    # Spearman rank correlation between ppm and volume_count across observed years
    from scipy.stats import spearmanr

    r_val: float | None = None
    if np.sum(valid) >= 5:
        r_res = spearmanr(ppm[valid], vols[valid])
        if np.isfinite(r_res.statistic):
            r_val = float(r_res.statistic)

    return ConcentrationMetrics(
        term=series_dict["canonical_term"],
        corpus=series_dict["corpus"],
        mean_matches_per_volume=float(np.mean(ratios)),
        p95_matches_per_volume=float(np.percentile(ratios, 95)),
        max_matches_per_volume=float(np.max(ratios)),
        peak_burst_year=int(valid_years[peak_idx]),
        freq_vs_vol_spearman_r=r_val,
    )
