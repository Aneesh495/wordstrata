"""Tests for multi-corpus VAR spillover, Censored EM, conformity law, and walk-forward CV."""

from __future__ import annotations

import numpy as np

from wordstrata_lab.censored_em import fit_left_censored_poisson_em
from wordstrata_lab.granger_network import fit_var_spillover_network
from wordstrata_lab.model_benchmarks import run_walk_forward_benchmark
from wordstrata_lab.semantic_shift import compute_genre_dispersion_dp, fit_law_of_conformity


def test_var_spillover_detects_primary_transmitter() -> None:
    rng = np.random.default_rng(313)
    T = 120
    # System: corpus_0 (openalex) transmits shock to corpus_1 (us) and corpus_2 (gb)
    Y = np.zeros((T, 3), dtype=float)
    shocks = rng.normal(0.0, 1.0, (T, 3))
    for t in range(1, T):
        Y[t, 0] = 0.2 * Y[t - 1, 0] + shocks[t, 0]
        Y[t, 1] = 0.7 * Y[t - 1, 0] + 0.1 * Y[t - 1, 1] + 0.4 * shocks[t, 1]
        Y[t, 2] = 0.5 * Y[t - 1, 0] + 0.2 * Y[t - 1, 2] + 0.4 * shocks[t, 2]

    sp = fit_var_spillover_network(["openalex", "eng_us", "eng_gb"], Y, lag_p=1, horizon_h=6)
    assert sp.net_transmitter_pct["openalex"] > 0.0
    assert sp.total_spillover_index_pct > 15.0


def test_censored_em_reduces_zero_fill_distortion() -> None:
    rng = np.random.default_rng(404)
    years = list(range(1900, 1980))
    exposure = np.geomspace(2e7, 2e9, len(years))
    t_dec = (np.asarray(years) - 1939.5) / 10.0
    mu = np.exp(-13.8 + 0.12 * t_dec + np.log(exposure))
    counts = rng.poisson(mu)
    cens = counts <= 40
    obs = np.where(cens, 40.0, counts.astype(float))

    em = fit_left_censored_poisson_em(years, obs.tolist(), exposure.tolist(), cens.tolist(), censor_floor=40)
    assert em.converged
    # Zero-filling early censored observations severely exaggerates positive slope vs true 0.12
    assert abs(em.em_slope_per_decade - 0.12) < abs(em.zero_fill_naive_slope - 0.12)


def test_law_of_conformity_dispersion_and_walk_forward() -> None:
    freqs = [1.0, 5.0, 20.0, 80.0, 300.0, 1000.0]
    drifts = [0.65, 0.45, 0.28, 0.16, 0.08, 0.04]
    conf = fit_law_of_conformity(freqs, drifts)
    assert conf.frequency_elasticity_beta < -0.25
    assert conf.p_value < 0.01

    assert compute_genre_dispersion_dp([100, 100, 100], [1000, 1000, 1000]) < 0.01
    assert compute_genre_dispersion_dp([300, 0, 0], [1000, 1000, 1000]) > 0.99

    years = list(range(1940, 2000))
    y = np.cumsum(np.full(len(years), 0.05) + np.sin(np.arange(len(years)) * 0.2) * 0.04)
    scores = run_walk_forward_benchmark(years, y.tolist(), [True] * len(years), min_train_len=20)
    assert len(scores) == 4


def test_hurdle_poisson_tiny_positive_rate_likelihood(monkeypatch):
    import math
    from types import SimpleNamespace
    from wordstrata_lab import models_sparse

    objectives = []

    def evaluate_at_fixed_parameters(fun, x0, **kwargs):
        value = fun(np.asarray(x0, dtype=float))
        objectives.append(value)
        return SimpleNamespace(x=np.asarray(x0, dtype=float), fun=value, success=True)

    monkeypatch.setattr(models_sparse, "minimize", evaluate_at_fixed_parameters)
    for eta in (-18.0, -12.0, -10.0):
        models_sparse.fit_hurdle_poisson_offset(
            np.arange(6), np.ones(6), np.full(6, eta), np.ones(6, dtype=bool)
        )
        lam = math.exp(eta)
        # P(Y=1 | Y>0) = lambda/expm1(lambda).
        # Integrate the positive Taylor series for exp(lambda*t) over t in [0,1].
        tail = sum(lam**k / math.factorial(k + 1) for k in range(1, 9))
        expected = 6 * math.log1p(tail)
        assert abs(objectives[-1] / expected - 1.0) < 1e-8
