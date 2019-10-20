"""Tests for sparse Hurdle models, Empirical Bayes shrinkage, and 3-seed sequence learner."""

from __future__ import annotations

import pathlib
import tempfile

import numpy as np

from wordstrata_lab.models_sequence import (
    SequenceSample,
    SequenceTrainConfig,
    build_ablation_suite,
    split_samples_isolated,
    train_and_evaluate_sequence,
)
from wordstrata_lab.models_sparse import (
    compare_window_lengths,
    empirical_bayes_shrinkage,
    fit_hurdle_poisson_offset,
)
from wordstrata_lab.sequence_transformer import (
    CausalGatedSequenceEncoder,
    compute_split_conformal_intervals,
    permutation_feature_importance,
)


def _make_synthetic_samples(n_terms: int = 40) -> list[SequenceSample]:
    rng = np.random.default_rng(2026)
    samples: list[SequenceSample] = []
    for t_idx in range(n_terms):
        fam_id = t_idx
        for w_end in range(1955, 2006, 5):
            # True signal: positive trailing drift predicts growth in horizon
            drift = rng.normal(0.0, 0.5)
            seq = np.zeros((20, 5), dtype=np.float64)
            t_axis = np.linspace(-1.0, 1.0, 20)
            traj = 1.5 + drift * t_axis + rng.normal(0.0, 0.15, size=20)
            seq[:, 0] = np.maximum(0.1, traj)
            seq[:, 1] = 0.5 + 0.2 * np.abs(drift)
            seq[:, 2] = 1.0
            seq[:, 4] = 8.0

            prob_grow = 1.0 / (1.0 + np.exp(-3.0 * drift))
            label = int(rng.random() < prob_grow)
            delta_log = float(0.4 * drift + rng.normal(0.0, 0.1))
            static_f = np.array(
                [float(np.mean(seq[:, 0])), drift, float(np.std(seq[:, 0])), 0.0, 1.0, 8.0],
                dtype=np.float64,
            )
            samples.append(
                SequenceSample(
                    term=f"term_{t_idx}",
                    family_id=fam_id,
                    corpus="synthetic-oracle",
                    window_end_year=w_end,
                    horizon_end_year=w_end + 10,
                    seq_features=seq,
                    static_features=static_f,
                    label_growth=label,
                    target_delta_log_ppm=delta_log,
                    is_rare=(t_idx % 3 == 0),
                )
            )
    return samples


def test_sequence_learner_isolation_seeds_and_null_control() -> None:
    samples = _make_synthetic_samples(40)
    splits = split_samples_isolated(samples, train_cutoff=1975, val_cutoff=1989)

    # Verify strict temporal and family isolation
    assert all(s.horizon_end_year <= 1975 and (s.family_id % 10) < 8 for s in splits["train"])
    assert all(s.horizon_end_year > 1989 and (s.family_id % 10) < 8 for s in splits["temporal_holdout"])
    train_fams = {s.family_id for s in splits["train"]}
    hold_fams = {s.family_id for s in splits["family_holdout"]}
    assert train_fams.isdisjoint(hold_fams)

    with tempfile.TemporaryDirectory() as td:
        aurocs = []
        for seed in (101, 202, 303):
            cfg = SequenceTrainConfig(seed=seed, epochs=25, hidden_dim=16)
            res = train_and_evaluate_sequence(
                splits, cfg, checkpoint_path=pathlib.Path(td) / f"ckpt_{seed}.npz"
            )
            assert res["param_l2_delta"] > 0.1
            assert res["mean_grad_norm_epoch0"] > 0.0
            assert res["loss_final"] < res["loss_initial"]
            aurocs.append(res["evaluations"]["temporal_holdout"]["auroc"])
            assert (pathlib.Path(td) / f"ckpt_{seed}.npz").exists()

        assert min(aurocs) > 0.72

        # Null label-shuffle control must collapse toward chance (~0.50)
        null_res = train_and_evaluate_sequence(
            splits, SequenceTrainConfig(seed=101, epochs=25, shuffle_labels_null=True)
        )
        assert null_res["evaluations"]["temporal_holdout"]["auroc"] < 0.65

    suite = build_ablation_suite(SequenceTrainConfig())
    assert len(suite) >= 20


def test_hurdle_eb_shrinkage_and_multiwindow() -> None:
    rng = np.random.default_rng(5)
    years = np.arange(1950, 2010, dtype=np.int32)
    log_exp = np.full(len(years), 2.0)
    counts = np.where(years < 1975, 0.0, rng.poisson(5.0, size=len(years)).astype(np.float64))
    fit = fit_hurdle_poisson_offset(years, counts, log_exp, np.ones(len(years), dtype=bool))
    assert fit.zero_fraction > 0.3
    assert fit.zero_gate_slope > 0.0

    shrunk, prior_m, _ = empirical_bayes_shrinkage(
        np.array([0.1, 0.2, 2.5, 0.15]), np.array([0.05, 0.05, 1.5, 0.05])
    )
    assert shrunk[2] < 2.5  # noisy outlier pulled toward cohort prior
    assert abs(prior_m - 0.175) < 0.1

    slopes = compare_window_lengths(years, np.exp(0.02 * (years - 1950)), np.ones(len(years), dtype=bool))
    assert set(slopes.keys()) == {5, 10, 20, 40}


def test_causal_gated_encoder_bptt_and_conformal() -> None:
    samples = _make_synthetic_samples(25)
    X_seq = np.stack([s.seq_features for s in samples[:80]], axis=0)
    y_c = np.array([s.label_growth for s in samples[:80]], dtype=np.float64)
    y_r = np.array([s.target_delta_log_ppm for s in samples[:80]], dtype=np.float64)

    enc = CausalGatedSequenceEncoder(in_channels=5, conv_channels=8, hidden_dim=12, seed=101)
    l0, g0 = enc.train_epoch(X_seq, y_c, y_r, lr=3e-3, batch_size=16, seed=1)
    l_end = l0
    for ep in range(6):
        l_end, _ = enc.train_epoch(X_seq, y_c, y_r, lr=3e-3, batch_size=16, seed=ep + 2)
    assert g0 > 0.0
    assert l_end <= l0 + 0.05

    _, pred_r, _ = enc.forward_sequence(X_seq)
    ci = compute_split_conformal_intervals(y_r[:40], pred_r[:40], y_r[40:], pred_r[40:], alpha=0.10)
    assert ci.quantile_radius > 0.0
    assert 0.5 <= ci.empirical_coverage <= 1.0
