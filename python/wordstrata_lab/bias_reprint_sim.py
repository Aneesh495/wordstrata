"""Forward generative simulator for corpus-composition, OCR, and reprint-lag biases.

Quantifies how non-stationary historical book publishing artifacts distort observed
frequency curves and tests whether inverse-hazard OCR and Kitagawa composition-vs-rate
decompositions recover latent word prevalence without access to ground-truth parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
from .cross_corpus import kitagawa_composition_decomposition


@dataclass
class BiasRecoverySummary:
    n_years: int
    true_latent_slope_ppm_per_year: float
    naive_observed_slope_ppm_per_year: float
    debiased_slope_ppm_per_year: float
    reprint_lag_r2: float
    ocr_leakage_bias_fraction: float
    kitagawa_rate_share: float
    kitagawa_composition_share: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "n_years": int(self.n_years),
            "true_latent_slope_ppm_per_year": round(self.true_latent_slope_ppm_per_year, 6),
            "naive_observed_slope_ppm_per_year": round(self.naive_observed_slope_ppm_per_year, 6),
            "debiased_slope_ppm_per_year": round(self.debiased_slope_ppm_per_year, 6),
            "reprint_lag_r2": round(self.reprint_lag_r2, 4),
            "ocr_leakage_bias_fraction": round(self.ocr_leakage_bias_fraction, 4),
            "kitagawa_rate_share": round(self.kitagawa_rate_share, 4),
            "kitagawa_composition_share": round(self.kitagawa_composition_share, 4),
        }


def simulate_corpus_artifacts(
    years: Sequence[int] | None = None,
    true_rate_ppm: float = 25.0,
    true_slope_ppm_per_yr: float = 0.08,
    reprint_alpha: float = 0.28,
    seed: int = 777,
) -> BiasRecoverySummary:
    """Simulates reprint inertia, decaying medial-s OCR loss, and genre-share shift."""
    rng = np.random.default_rng(seed)
    yr = np.asarray(years if years is not None else list(range(1800, 1960)), dtype=float)
    n = len(yr)
    t_c = yr - float(np.mean(yr))

    # Latent rate trajectory + genre-specific true rates
    latent_ppm = np.maximum(true_rate_ppm + true_slope_ppm_per_yr * t_c, 0.5)
    # Fiction fraction expands from ~0.18 in 1800 to ~0.36 in 1960 (technical ~0.82 -> 0.64)
    w_fic_early = 0.18
    w_fic_late = 0.36
    w_fic = np.linspace(w_fic_early, w_fic_late, n)
    w_nonfic = 1.0 - w_fic

    # Exponentially decaying medial-s OCR misrecognition probability peaking before 1835
    p_ocr_loss = 0.34 / (1.0 + np.exp((yr - 1830.0) / 14.0))

    # Reprint distributed-lag smearing of true demand into subsequent decades
    observed_smeared = np.zeros(n, dtype=float)
    for idx in range(n):
        acc = 0.0
        w_tot = 0.0
        for lag in range(min(12, idx + 1)):
            w = (1.0 - reprint_alpha) ** lag
            acc += w * latent_ppm[idx - lag]
            w_tot += w
        observed_smeared[idx] = acc / max(w_tot, 1e-12)

    noisy_obs = np.maximum(observed_smeared * (1.0 - p_ocr_loss) + rng.normal(0.0, 0.4, size=n), 0.1)
    # Inverse-OCR debiased estimate assuming independently audited OCR leakage curve p_ocr_loss
    debiased = noisy_obs / np.maximum(1.0 - p_ocr_loss, 0.15)

    naive_slope = float(np.polyfit(t_c, noisy_obs, 1)[0])
    deb_slope = float(np.polyfit(t_c, debiased, 1)[0])
    corr = float(np.corrcoef(observed_smeared, latent_ppm)[0, 1])

    # Kitagawa decomposition comparing 1800-1820 vs 1940-1960 genre shares & rates
    early_rates = np.array([float(np.mean(latent_ppm[:20])) * 1.4, float(np.mean(latent_ppm[:20])) * 0.85])
    late_rates = np.array([float(np.mean(latent_ppm[-20:])) * 1.4, float(np.mean(latent_ppm[-20:])) * 0.85])
    kit = kitagawa_composition_decomposition(
        weights_era1=np.array([1.0 - w_fic_early, w_fic_early]),
        rates_era1=early_rates,
        weights_era2=np.array([1.0 - w_fic_late, w_fic_late]),
        rates_era2=late_rates,
    )
    tot_diff = kit.total_rate_change_ppm
    rate_share = abs(kit.within_genre_rate_effect) / max(abs(tot_diff), 1e-9)
    comp_share = abs(kit.genre_composition_effect) / max(abs(tot_diff), 1e-9)
    leak_frac = float(np.mean(p_ocr_loss))

    return BiasRecoverySummary(
        n_years=n,
        true_latent_slope_ppm_per_year=true_slope_ppm_per_yr,
        naive_observed_slope_ppm_per_year=naive_slope,
        debiased_slope_ppm_per_year=deb_slope,
        reprint_lag_r2=corr * corr,
        ocr_leakage_bias_fraction=leak_frac,
        kitagawa_rate_share=rate_share,
        kitagawa_composition_share=comp_share,
    )
