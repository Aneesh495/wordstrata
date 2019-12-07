"""Structured synthesis registry unifying econometric, scaling, and ML study outputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np

from .autocorrelation_glm import fit_gee_ar1_poisson, fit_newey_west_poisson
from .bayesian_changepoint import detect_bayesian_changepoints
from .distribution_laws import fit_zipf_mandelbrot_and_vuong
from .panel_econometrics import fit_twoway_within_fe
from .seasonal_spectral import analyze_periodogram_and_ssa
from .spell_assimilation import fit_wright_fisher_selection
from .structural_breaks import detect_bai_perron_breaks


@dataclass
class IntegratedAuditConfig:
    hazard_prob: float = 0.03
    max_breaks: int = 3
    min_segment_len: int = 6


def run_multi_method_series_audit(
    term: str,
    years: List[int],
    counts: List[float],
    exposure: List[float],
    is_observed: List[bool],
    cfg: IntegratedAuditConfig | None = None,
) -> Dict[str, Any]:
    """Runs HAC/GEE autocorrelation, exact Bayesian changepoints, Bai-Perron DP,
    and spectral periodogram across observed slices of a historical word trajectory."""
    c = cfg or IntegratedAuditConfig()
    yr = [int(y) for y, ok in zip(years, is_observed) if ok]
    y_cnt = [float(v) for v, ok in zip(counts, is_observed) if ok]
    exp = [max(float(e), 1.0) for e, ok in zip(exposure, is_observed) if ok]
    ppm = [1e6 * yc / ex for yc, ex in zip(y_cnt, exp)]

    if len(yr) < 12:
        return {"term": term, "n_observed": len(yr), "insufficient_observations": True}

    hac = fit_newey_west_poisson(yr, y_cnt, exp)
    gee = fit_gee_ar1_poisson(yr, y_cnt, exp)
    bayes_cp = detect_bayesian_changepoints(
        yr, y_cnt, exp, hazard_prob=c.hazard_prob, min_segment_len=c.min_segment_len
    )
    bp = detect_bai_perron_breaks(
        yr, ppm, max_breaks=c.max_breaks, min_segment_len=c.min_segment_len
    )
    spec = analyze_periodogram_and_ssa(yr, ppm)
    return {
        "term": term,
        "n_observed": len(yr),
        "newey_west_hac": hac.to_dict(),
        "gee_ar1": gee.to_dict(),
        "bayesian_changepoints": bayes_cp.to_dict(),
        "bai_perron": bp.to_dict(),
        "spectral_ssa": spec.to_dict(),
    }


def synthesize_spelling_pair_audit(
    us_label: str,
    gb_label: str,
    years: List[int],
    counts_us: List[float],
    counts_gb: List[float],
) -> Dict[str, Any]:
    """Combines Wright-Fisher replicator fit and two-way panel divergence summary."""
    wf = fit_wright_fisher_selection(years, counts_us, counts_gb, pair_label=f"{us_label}_vs_{gb_label}")
    # Entity 0 = GB (-1 treatment), Entity 1 = US (+1 treatment) on log(1 + count)
    ents = [0] * len(years) + [1] * len(years)
    yrs = list(years) + list(years)
    y_out = [float(np.log1p(v)) for v in counts_gb] + [float(np.log1p(v)) for v in counts_us]
    x_tr = [0.0] * len(years) + [1.0] * len(years)
    panel = fit_twoway_within_fe(ents, yrs, y_out, x_tr)
    return {
        "pair": f"{us_label}/{gb_label}",
        "wright_fisher": wf.to_dict(),
        "twoway_panel_fe": panel.to_dict(),
    }


def summarize_rank_distribution(top_counts_desc: List[float]) -> Dict[str, Any]:
    """Summarizes Zipf-Mandelbrot shape & Pareto vs Log-Normal Vuong statistic."""
    return fit_zipf_mandelbrot_and_vuong(top_counts_desc).to_dict()
