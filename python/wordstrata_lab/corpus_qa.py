"""Automated historical corpus denominator QA diagnostics probing digitization jumps,
1923 copyright discontinuities, WWII volume contractions, and 2009 collection shifts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class EpochRegimeScorecard:
    """Quantifies structural denominator discontinuities for a single historical corpus."""

    corpus: str
    min_year: int
    max_year: int
    total_years: int
    post_1923_jump_pct: float | None
    wwii_contraction_pct: float | None
    post_2009_shift_pct: float | None
    max_yoy_jump_year: int | None
    max_yoy_jump_pct: float
    monotonic_volume_growth_share: float
    qa_passed: bool


def audit_denominator_epochs(
    corpus: str,
    denominator_rows: Sequence[Mapping[str, Any]],
) -> EpochRegimeScorecard:
    """Inspects annual `DenominatorRow` records for known historical corpus discontinuities."""
    clean = sorted(
        [
            (
                int(r["year"] if not isinstance(r.get("year"), dict) else r["year"].get("0", 0)),
                float(r.get("match_count", 0)),
            )
            for r in denominator_rows
            if float(r.get("match_count", 0)) > 0
        ],
        key=lambda x: x[0],
    )
    if not clean:
        return EpochRegimeScorecard(corpus, 0, 0, 0, None, None, None, None, 0.0, 0.0, False)

    by_yr = dict(clean)
    yrs = [y for y, _ in clean]
    vals = np.array([v for _, v in clean], dtype=np.float64)

    def window_mean(lo: int, hi: int) -> float | None:
        sub = [by_yr[y] for y in range(lo, hi + 1) if y in by_yr]
        return float(np.mean(sub)) if sub else None

    def rel_change(a: float | None, b: float | None) -> float | None:
        if a is None or b is None or a <= 0.0:
            return None
        return round(((b - a) / a) * 100.0, 2)

    jump_1923 = rel_change(window_mean(1918, 1922), window_mean(1924, 1928))
    wwii_dip = rel_change(window_mean(1934, 1938), window_mean(1940, 1945))
    shift_2009 = rel_change(window_mean(2004, 2008), window_mean(2010, 2014))

    max_yoy = 0.0
    max_yoy_yr: int | None = None
    pos_steps = 0
    for i in range(1, len(clean)):
        prev_v = clean[i - 1][1]
        cur_yr, cur_v = clean[i]
        if cur_v >= prev_v:
            pos_steps += 1
        pct = abs((cur_v - prev_v) / max(1.0, prev_v)) * 100.0
        if pct > max_yoy:
            max_yoy = pct
            max_yoy_yr = cur_yr

    mono_share = pos_steps / float(max(1, len(clean) - 1))
    qa_ok = (len(clean) >= 15) and bool(np.all(vals > 0.0)) and (max_yoy < 5000.0)

    return EpochRegimeScorecard(
        corpus=corpus,
        min_year=min(yrs),
        max_year=max(yrs),
        total_years=len(clean),
        post_1923_jump_pct=jump_1923,
        wwii_contraction_pct=wwii_dip,
        post_2009_shift_pct=shift_2009,
        max_yoy_jump_year=max_yoy_yr,
        max_yoy_jump_pct=round(max_yoy, 2),
        monotonic_volume_growth_share=round(mono_share, 4),
        qa_passed=qa_ok,
    )
