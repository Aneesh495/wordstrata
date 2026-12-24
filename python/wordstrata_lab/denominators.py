"""Denominator auditing, corpus composition shifts, and exposure offsets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class DenominatorAudit:
    corpus: str
    year_min: int
    year_max: int
    active_years: int
    zero_denominator_years: list[int]
    total_tokens_sum: int
    total_volumes_sum: int
    median_tokens_per_volume: float
    p95_tokens_per_volume: float
    pre_1900_share: float
    post_2000_share: float
    war_dip_1914_1918_pct: float | None
    war_dip_1939_1945_pct: float | None
    post_2009_shift_pct: float | None


def parse_series_arrays(
    query_series_dict: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extracts aligned NumPy arrays `(years, matches, volumes, ppm, obs_mask)`
    strictly preserving missing/censored/unavailable masking (never zero-filling)."""
    rows = query_series_dict["series"]
    n = len(rows)
    years = np.empty(n, dtype=np.int32)
    matches = np.full(n, np.nan, dtype=np.float64)
    volumes = np.full(n, np.nan, dtype=np.float64)
    ppm = np.full(n, np.nan, dtype=np.float64)
    status_codes = np.empty(n, dtype=np.int8)  # 1=observed, 0=censored, -1=unavail, 2=meas_zero

    for i, item in enumerate(rows):
        years[i] = int(item["year"])
        st = item["status"]
        kind = st["status"]
        if kind == "observed":
            matches[i] = float(st["match_count"])
            volumes[i] = float(st["volume_count"])
            ppm[i] = float(st["ppm"])
            status_codes[i] = 1
        elif kind == "measurable_zero":
            matches[i] = 0.0
            volumes[i] = 0.0
            ppm[i] = 0.0
            status_codes[i] = 2
        elif kind == "censored_below_threshold":
            status_codes[i] = 0
        elif kind == "unavailable":
            status_codes[i] = -1
        else:
            raise ValueError(f"year {years[i]} has an unknown observation status: {kind!r}")

    return years, matches, volumes, ppm, status_codes


def reconstruct_denominators_from_observed(
    years: np.ndarray, matches: np.ndarray, ppm: np.ndarray, status_codes: np.ndarray
) -> np.ndarray:
    """Independently infers year exposure E_t = match_count / (ppm * 1e-6) from observed rows."""
    exposure = np.full_like(ppm, np.nan)
    mask = (status_codes == 1) & (ppm > 0) & (matches > 0)
    exposure[mask] = matches[mask] / (ppm[mask] * 1e-6)
    return exposure


def audit_denominator_series(
    corpus: str, denom_rows: list[dict[str, Any]]
) -> DenominatorAudit:
    """Computes structural shifts, war-window dips, and book-length composition ratios."""
    sorted_rows = sorted(denom_rows, key=lambda r: int(r["year"]))
    years = np.array([int(r["year"]) for r in sorted_rows], dtype=np.int32)
    token_counts = [int(r["match_count"]) for r in sorted_rows]
    volume_counts = [int(r["volume_count"]) for r in sorted_rows]
    # Quantile and window statistics use floating point; audited raw totals
    # must preserve integer counts, even beyond the exact float64 range.
    tokens = np.array(token_counts, dtype=np.float64)
    vols = np.array(volume_counts, dtype=np.float64)

    zero_years = [int(y) for y, t in zip(years, tokens) if t <= 0]
    pos_mask = (tokens > 0) & (vols > 0)
    tpv = tokens[pos_mask] / vols[pos_mask]
    med_tpv = float(np.median(tpv)) if tpv.size else 0.0
    p95_tpv = float(np.percentile(tpv, 95)) if tpv.size else 0.0

    tot_sum = sum(token_counts)
    pre_1900 = float(np.sum(tokens[years < 1900])) / max(1.0, tot_sum)
    post_2000 = float(np.sum(tokens[years >= 2000])) / max(1.0, tot_sum)

    def window_pct_change(a0: int, a1: int, b0: int, b1: int) -> float | None:
        m_a = tokens[(years >= a0) & (years <= a1)]
        m_b = tokens[(years >= b0) & (years <= b1)]
        if m_a.size == 0 or m_b.size == 0 or np.mean(m_a) <= 0:
            return None
        return float(((np.mean(m_b) - np.mean(m_a)) / np.mean(m_a)) * 100.0)

    return DenominatorAudit(
        corpus=corpus,
        year_min=int(years.min()) if years.size else 0,
        year_max=int(years.max()) if years.size else 0,
        active_years=int(np.sum(tokens > 0)),
        zero_denominator_years=zero_years,
        total_tokens_sum=tot_sum,
        total_volumes_sum=sum(volume_counts),
        median_tokens_per_volume=med_tpv,
        p95_tokens_per_volume=p95_tpv,
        pre_1900_share=pre_1900,
        post_2000_share=post_2000,
        war_dip_1914_1918_pct=window_pct_change(1909, 1913, 1914, 1918),
        war_dip_1939_1945_pct=window_pct_change(1934, 1938, 1939, 1945),
        post_2009_shift_pct=window_pct_change(2004, 2008, 2009, 2019),
    )


def compute_log_exposure_offset(denominators_by_year: dict[int, int], years: np.ndarray) -> np.ndarray:
    """Returns log(E_t) in millions of tokens, preserving NaN where E_t <= 0."""
    out = np.full(years.shape, np.nan, dtype=np.float64)
    for i, y in enumerate(years):
        e = denominators_by_year.get(int(y), 0)
        if e > 0:
            out[i] = np.log(e / 1_000_000.0)
    return out
