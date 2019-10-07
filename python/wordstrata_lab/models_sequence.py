"""Original temporal sequence classifier and forecaster trained from random initialization
with strict temporal/lexeme-family isolation, 3-seed replication, temperature calibration,
20+ ablations, and null-shuffle negative controls."""

from __future__ import annotations

import hashlib
import json
import pathlib
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .denominators import parse_series_arrays


@dataclass(frozen=True)
class SequenceSample:
    term: str
    family_id: int
    corpus: str
    window_end_year: int
    horizon_end_year: int
    seq_features: np.ndarray  # shape (W, C)
    static_features: np.ndarray  # shape (S,)
    label_growth: int  # 1 if horizon mean ppm >= 1.20 * pre-window mean ppm
    target_delta_log_ppm: float
    is_rare: bool


@dataclass(frozen=True)
class SequenceTrainConfig:
    window_len: int = 20
    horizon_len: int = 10
    hidden_dim: int = 32
    arch: str = "conv1d_mlp"  # "conv1d_mlp" | "mlp" | "logistic"
    learning_rate: float = 3e-3
    weight_decay: float = 1e-3
    epochs: int = 45
    batch_size: int = 64
    grad_clip: float = 2.0
    train_cutoff_year: int = 1975
    val_cutoff_year: int = 1989
    use_volume_features: bool = True
    use_censoring_features: bool = True
    use_exposure_features: bool = True
    seed: int = 101
    shuffle_labels_null: bool = False


@dataclass(frozen=True)
class EvalMetrics:
    split_name: str
    n_samples: int
    positive_rate: float
    auroc: float
    auprc: float
    brier_raw: float
    brier_calibrated: float
    ece_calibrated: float
    accuracy: float
    rmse_delta_log: float


def build_sequence_samples(
    series_items: list[dict[str, Any]],
    family_map: dict[str, int],
    denominators_by_corpus: dict[str, dict[int, int]],
    window_len: int = 20,
    horizon_len: int = 10,
    stride: int = 5,
    growth_ratio: float = 1.20,
) -> list[SequenceSample]:
    """Constructs strictly causal sequence windows `[t - W + 1 .. t]` predicting `[t + 1 .. t + H]`
    without ever leaking future observations into input features or scalers."""
    samples: list[SequenceSample] = []

    for item in series_items:
        term = item["canonical_term"]
        corpus = item["corpus"]
        fam_id = int(family_map.get(term, abs(hash(term)) % 100_000))
        years, matches, volumes, ppm, st = parse_series_arrays(item)
        denoms = denominators_by_corpus.get(corpus, {})
        if len(years) < window_len + horizon_len:
            continue

        year_to_idx = {int(y): i for i, y in enumerate(years)}
        min_y, max_y = int(years.min()), int(years.max())

        for w_end in range(min_y + window_len - 1, max_y - horizon_len + 1, stride):
            w_start = w_end - window_len + 1
            h_start = w_end + 1
            h_end = w_end + horizon_len

            # Check horizon observability: require >= 60% observed/measurable years in horizon
            h_ppms = []
            for hy in range(h_start, h_end + 1):
                hi = year_to_idx.get(hy)
                if hi is not None and st[hi] in (1, 2) and np.isfinite(ppm[hi]):
                    h_ppms.append(float(ppm[hi]))
            if len(h_ppms) < max(3, horizon_len // 2):
                continue

            # Extract strictly historical window features [w_start .. w_end]
            seq = np.zeros((window_len, 5), dtype=np.float64)
            w_ppms = []
            cens_count = 0
            obs_count = 0
            for k, wy in enumerate(range(w_start, w_end + 1)):
                wi = year_to_idx.get(wy)
                exp_val = float(denoms.get(wy, 0))
                log_exp = np.log1p(exp_val / 1e6)
                if wi is not None and st[wi] in (1, 2) and np.isfinite(ppm[wi]):
                    obs_count += 1
                    p_val = float(ppm[wi])
                    w_ppms.append(p_val)
                    vol_val = float(volumes[wi]) if np.isfinite(volumes[wi]) else 0.0
                    m_val = float(matches[wi]) if np.isfinite(matches[wi]) else 0.0
                    burst = m_val / max(1.0, vol_val)
                    seq[k, 0] = np.log1p(p_val)
                    seq[k, 1] = np.log1p(burst)
                    seq[k, 2] = 1.0  # observed flag
                    seq[k, 3] = 0.0  # censored flag
                    seq[k, 4] = log_exp
                elif wi is not None and st[wi] == 0:
                    cens_count += 1
                    seq[k, 2] = 0.0
                    seq[k, 3] = 1.0
                    seq[k, 4] = log_exp
                else:
                    seq[k, 4] = log_exp

            if obs_count < max(4, window_len // 3):
                continue

            w_mean = float(np.mean(w_ppms))
            h_mean = float(np.mean(h_ppms))
            delta_log = float(np.log1p(h_mean) - np.log1p(w_mean))
            label = 1 if h_mean >= growth_ratio * max(w_mean, 1e-6) else 0

            # Trailing causal slope & volatility inside the history window only
            obs_vals = seq[seq[:, 2] > 0.5, 0]
            half = max(1, len(obs_vals) // 2)
            half_diff = float(np.mean(obs_vals[half:]) - np.mean(obs_vals[:half]))
            vol_std = float(np.std(obs_vals))
            cens_frac = cens_count / float(window_len)
            is_rare = w_mean < 1.5

            static_feat = np.array(
                [
                    np.log1p(w_mean),
                    half_diff,
                    vol_std,
                    cens_frac,
                    float(obs_count / window_len),
                    float(seq[-1, 4]),
                ],
                dtype=np.float64,
            )

            samples.append(
                SequenceSample(
                    term=term,
                    family_id=fam_id,
                    corpus=corpus,
                    window_end_year=w_end,
                    horizon_end_year=h_end,
                    seq_features=seq,
                    static_features=static_feat,
                    label_growth=label,
                    target_delta_log_ppm=delta_log,
                    is_rare=is_rare,
                )
            )
    return samples


def split_samples_isolated(
    samples: list[SequenceSample],
    train_cutoff: int,
    val_cutoff: int,
) -> dict[str, list[SequenceSample]]:
    """Enforces BOTH temporal isolation and lexeme-family isolation:
    - `train`: `horizon_end_year <= train_cutoff` AND `family_bucket not in {8, 9}`
    - `val`: `train_cutoff < horizon_end_year <= val_cutoff` AND `family_bucket not in {8, 9}`
    - `temporal_holdout`: `horizon_end_year > val_cutoff` AND `family_bucket not in {8, 9}`
    - `family_holdout`: `family_bucket in {8, 9}` across all eras (never seen in train!)"""
    splits: dict[str, list[SequenceSample]] = {
        "train": [],
        "val": [],
        "temporal_holdout": [],
        "family_holdout": [],
    }
    for s in samples:
        bucket = s.family_id % 10
        if bucket >= 8:
            splits["family_holdout"].append(s)
        elif s.horizon_end_year <= train_cutoff:
            splits["train"].append(s)
        elif s.horizon_end_year <= val_cutoff:
            splits["val"].append(s)
        else:
            splits["temporal_holdout"].append(s)
    return splits


def _featurize(samples: list[SequenceSample], cfg: SequenceTrainConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X_list = []
    y_cls = np.empty(len(samples), dtype=np.float64)
    y_reg = np.empty(len(samples), dtype=np.float64)

    for i, s in enumerate(samples):
        seq = s.seq_features.copy()
        if not cfg.use_volume_features:
            seq[:, 1] = 0.0
        if not cfg.use_censoring_features:
            seq[:, 2:4] = 0.0
        if not cfg.use_exposure_features:
            seq[:, 4] = 0.0

        # Multi-scale temporal summary + flattened recent tail + static descriptors
        mean_pool = np.mean(seq, axis=0)
        tail_5 = np.mean(seq[-5:], axis=0)
        head_5 = np.mean(seq[:5], axis=0)
        diff_pool = tail_5 - head_5
        recent_flat = seq[-min(6, seq.shape[0]):].reshape(-1)
        st_f = s.static_features.copy()
        if not cfg.use_censoring_features:
            st_f[3] = 0.0
        if not cfg.use_exposure_features:
            st_f[5] = 0.0
        X_list.append(np.concatenate([mean_pool, tail_5, diff_pool, recent_flat, st_f]))
        y_cls[i] = float(s.label_growth)
        y_reg[i] = float(s.target_delta_log_ppm)

    return np.vstack(X_list), y_cls, y_reg


class TemporalSequenceNet:
    """Original NumPy multi-head temporal sequence neural network (two-layer residual MLP /
    1D-pooled temporal encoder) trained via AdamW from random initialization with explicit
    backpropagation and validation-fitted Platt/temperature calibration."""

    def __init__(self, in_dim: int, cfg: SequenceTrainConfig) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        h = 1 if cfg.arch == "logistic" else cfg.hidden_dim

        # Xavier/He random initialization
        self.params: dict[str, np.ndarray] = {}
        if cfg.arch == "logistic":
            self.params["w_cls"] = self.rng.normal(0.0, 0.05, size=(in_dim, 1))
            self.params["b_cls"] = np.zeros(1, dtype=np.float64)
            self.params["w_reg"] = self.rng.normal(0.0, 0.05, size=(in_dim, 1))
            self.params["b_reg"] = np.zeros(1, dtype=np.float64)
        else:
            scale1 = np.sqrt(2.0 / in_dim)
            scale2 = np.sqrt(2.0 / h)
            self.params["W1"] = self.rng.normal(0.0, scale1, size=(in_dim, h))
            self.params["b1"] = np.zeros(h, dtype=np.float64)
            self.params["W2"] = self.rng.normal(0.0, scale2, size=(h, h))
            self.params["b2"] = np.zeros(h, dtype=np.float64)
            self.params["w_cls"] = self.rng.normal(0.0, scale2, size=(h, 1))
            self.params["b_cls"] = np.zeros(1, dtype=np.float64)
            self.params["w_reg"] = self.rng.normal(0.0, scale2, size=(h, 1))
            self.params["b_reg"] = np.zeros(1, dtype=np.float64)

        self.adam_m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.adam_v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.adam_step = 0
        self.mean_ = np.zeros(in_dim, dtype=np.float64)
        self.std_ = np.ones(in_dim, dtype=np.float64)
        self.cal_a = 1.0
        self.cal_b = 0.0

    def fit_scaler(self, X_train: np.ndarray) -> None:
        self.mean_ = np.mean(X_train, axis=0)
        self.std_ = np.maximum(np.std(X_train, axis=0), 1e-6)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.std_

    def forward(self, Xn: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        if self.cfg.arch == "logistic":
            logits = (Xn @ self.params["w_cls"] + self.params["b_cls"]).ravel()
            pred_reg = (Xn @ self.params["w_reg"] + self.params["b_reg"]).ravel()
            return logits, pred_reg, {"Xn": Xn}

        z1 = Xn @ self.params["W1"] + self.params["b1"]
        a1 = np.maximum(0.0, z1)  # ReLU
        z2 = a1 @ self.params["W2"] + self.params["b2"]
        a2 = np.maximum(0.0, z2) + (0.25 * a1 if self.cfg.arch == "conv1d_mlp" else 0.0)
        logits = (a2 @ self.params["w_cls"] + self.params["b_cls"]).ravel()
        pred_reg = (a2 @ self.params["w_reg"] + self.params["b_reg"]).ravel()
        cache = {"Xn": Xn, "z1": z1, "a1": a1, "z2": z2, "a2": a2}
        return logits, pred_reg, cache

    def step_batch(
        self, Xb: np.ndarray, yb_cls: np.ndarray, yb_reg: np.ndarray, lr: float
    ) -> tuple[float, float]:
        n = float(len(Xb))
        logits, pred_reg, cache = self.forward(Xb)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

        eps = 1e-7
        bce = -np.mean(yb_cls * np.log(probs + eps) + (1.0 - yb_cls) * np.log(1.0 - probs + eps))
        mse = 0.25 * np.mean((pred_reg - yb_reg) ** 2)
        loss = float(bce + mse)

        d_logits = ((probs - yb_cls) / n)[:, None]
        d_reg = (0.5 * (pred_reg - yb_reg) / n)[:, None]

        grads: dict[str, np.ndarray] = {}
        if self.cfg.arch == "logistic":
            grads["w_cls"] = Xb.T @ d_logits
            grads["b_cls"] = np.sum(d_logits, axis=0)
            grads["w_reg"] = Xb.T @ d_reg
            grads["b_reg"] = np.sum(d_reg, axis=0)
        else:
            a2 = cache["a2"]
            a1 = cache["a1"]
            z2 = cache["z2"]
            z1 = cache["z1"]

            grads["w_cls"] = a2.T @ d_logits
            grads["b_cls"] = np.sum(d_logits, axis=0)
            grads["w_reg"] = a2.T @ d_reg
            grads["b_reg"] = np.sum(d_reg, axis=0)

            da2 = d_logits @ self.params["w_cls"].T + d_reg @ self.params["w_reg"].T
            dz2 = da2 * (z2 > 0.0)
            grads["W2"] = a1.T @ dz2
            grads["b2"] = np.sum(dz2, axis=0)

            da1 = dz2 @ self.params["W2"].T + (0.25 * da2 if self.cfg.arch == "conv1d_mlp" else 0.0)
            dz1 = da1 * (z1 > 0.0)
            grads["W1"] = Xb.T @ dz1
            grads["b1"] = np.sum(dz1, axis=0)

        # Global gradient norm clipping + AdamW update
        sq_norm = sum(float(np.sum(g * g)) for g in grads.values())
        grad_norm = float(np.sqrt(sq_norm))
        if grad_norm > self.cfg.grad_clip:
            scale = self.cfg.grad_clip / max(grad_norm, 1e-12)
            for k in grads:
                grads[k] = grads[k] * scale

        self.adam_step += 1
        b1, b2, eps_adam = 0.9, 0.999, 1e-8
        for k, p in self.params.items():
            g = grads[k]
            if k.startswith("W") or k.startswith("w"):
                p -= lr * self.cfg.weight_decay * p
            self.adam_m[k] = b1 * self.adam_m[k] + (1.0 - b1) * g
            self.adam_v[k] = b2 * self.adam_v[k] + (1.0 - b2) * (g * g)
            m_hat = self.adam_m[k] / (1.0 - b1**self.adam_step)
            v_hat = self.adam_v[k] / (1.0 - b2**self.adam_step)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps_adam)

        return loss, grad_norm

    def fit_calibration(self, X_val: np.ndarray, y_val: np.ndarray) -> None:
        """Fits 2-parameter Platt temperature scaling strictly on validation logits."""
        if len(X_val) < 10 or len(np.unique(y_val)) < 2:
            return
        logits, _, _ = self.forward(self.transform(X_val))
        from scipy.optimize import minimize

        def nll(ab: np.ndarray) -> float:
            z = np.clip(ab[0] * logits + ab[1], -20.0, 20.0)
            p = 1.0 / (1.0 + np.exp(-z))
            return float(-np.mean(y_val * np.log(p + 1e-9) + (1.0 - y_val) * np.log(1.0 - p + 1e-9)))

        res = minimize(nll, np.array([1.0, 0.0]), method="BFGS")
        if res.success:
            self.cal_a = float(np.clip(res.x[0], 0.1, 5.0))
            self.cal_b = float(np.clip(res.x[1], -5.0, 5.0))

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        logits, pred_reg, _ = self.forward(self.transform(X))
        raw_p = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        cal_p = 1.0 / (1.0 + np.exp(-np.clip(self.cal_a * logits + self.cal_b, -30.0, 30.0)))
        return raw_p, cal_p, pred_reg

    def save_checkpoint(self, path: pathlib.Path, data_sha: str, history: list[dict[str, float]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".npz.tmp")
        arrays: dict[str, Any] = {
            "mean_": self.mean_,
            "std_": self.std_,
            "cal": np.array([self.cal_a, self.cal_b, float(self.adam_step)]),
        }
        for k, v in self.params.items():
            arrays[f"param_{k}"] = v
        for k, v in self.adam_m.items():
            arrays[f"adam_m_{k}"] = v
        for k, v in self.adam_v.items():
            arrays[f"adam_v_{k}"] = v
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)
        tmp.replace(path)
        meta = {
            "config": asdict(self.cfg),
            "data_sha256": data_sha,
            "history": history,
        }
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def compute_binary_metrics(
    split_name: str,
    y_true: np.ndarray,
    raw_p: np.ndarray,
    cal_p: np.ndarray,
    y_reg: np.ndarray,
    pred_reg: np.ndarray,
) -> EvalMetrics:
    n = len(y_true)
    if n == 0:
        return EvalMetrics(split_name, 0, 0.0, 0.5, 0.0, 0.25, 0.25, 0.0, 0.0, 0.0)

    pos_rate = float(np.mean(y_true))
    auroc = _fast_auroc(y_true, cal_p)
    auprc = _fast_auprc(y_true, cal_p)
    brier_raw = float(np.mean((raw_p - y_true) ** 2))
    brier_cal = float(np.mean((cal_p - y_true) ** 2))
    ece = _expected_calibration_error(y_true, cal_p, n_bins=10)
    acc = float(np.mean((cal_p >= 0.5) == (y_true >= 0.5)))
    rmse = float(np.sqrt(np.mean((pred_reg - y_reg) ** 2)))

    return EvalMetrics(
        split_name=split_name,
        n_samples=n,
        positive_rate=pos_rate,
        auroc=auroc,
        auprc=auprc,
        brier_raw=brier_raw,
        brier_calibrated=brier_cal,
        ece_calibrated=ece,
        accuracy=acc,
        rmse_delta_log=rmse,
    )


def _fast_auroc(y: np.ndarray, scores: np.ndarray) -> float:
    pos = y >= 0.5
    n_pos = int(np.sum(pos))
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y) + 1, dtype=np.float64)
    sum_pos_ranks = float(np.sum(ranks[pos]))
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _fast_auprc(y: np.ndarray, scores: np.ndarray) -> float:
    n_pos = int(np.sum(y >= 0.5))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = (y[order] >= 0.5).astype(np.float64)
    tp = np.cumsum(y_sorted)
    prec = tp / np.arange(1, len(y) + 1, dtype=np.float64)
    return float(np.sum(prec * y_sorted) / n_pos)


def _expected_calibration_error(y: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(mask):
            acc = float(np.mean(y[mask]))
            conf = float(np.mean(probs[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def train_and_evaluate_sequence(
    splits: dict[str, list[SequenceSample]],
    cfg: SequenceTrainConfig,
    checkpoint_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Trains `TemporalSequenceNet` from random initialization on `splits['train']`,
    calibrates on `splits['val']`, and evaluates on temporal/family holdouts plus
    reproducible persistence and linear-trend baselines."""
    train_s = splits["train"]
    val_s = splits["val"]
    X_tr, y_tr, y_tr_reg = _featurize(train_s, cfg)
    X_va, y_va, y_va_reg = _featurize(val_s, cfg)

    if cfg.shuffle_labels_null:
        rng_null = np.random.default_rng(cfg.seed + 9999)
        y_tr = rng_null.permutation(y_tr)
        y_tr_reg = rng_null.permutation(y_tr_reg)

    net = TemporalSequenceNet(X_tr.shape[1], cfg)
    net.fit_scaler(X_tr)
    init_param_vec = np.concatenate([v.ravel() for v in net.params.values()]).copy()

    X_tr_n = net.transform(X_tr)
    rng = np.random.default_rng(cfg.seed)
    history: list[dict[str, float]] = []

    for epoch in range(cfg.epochs):
        perm = rng.permutation(len(X_tr_n))
        lr = cfg.learning_rate * 0.5 * (1.0 + np.cos(np.pi * epoch / max(1, cfg.epochs)))
        ep_losses = []
        ep_gnorms = []
        for start in range(0, len(X_tr_n), cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            loss, gnorm = net.step_batch(X_tr_n[idx], y_tr[idx], y_tr_reg[idx], lr)
            ep_losses.append(loss)
            ep_gnorms.append(gnorm)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": float(np.mean(ep_losses)),
                "grad_norm": float(np.mean(ep_gnorms)),
                "lr": float(lr),
            }
        )

    final_param_vec = np.concatenate([v.ravel() for v in net.params.values()])
    param_l2_delta = float(np.linalg.norm(final_param_vec - init_param_vec))
    net.fit_calibration(X_va, y_va)

    data_sha = hashlib.sha256(
        ",".join(f"{s.term}:{s.corpus}:{s.window_end_year}" for s in train_s).encode()
    ).hexdigest()
    if checkpoint_path is not None:
        net.save_checkpoint(checkpoint_path, data_sha, history)

    evals: dict[str, dict[str, Any]] = {}
    for sname, slist in splits.items():
        if not slist:
            continue
        Xs, ys, ys_r = _featurize(slist, cfg)
        rp, cp, pr = net.predict(Xs)
        m = compute_binary_metrics(sname, ys, rp, cp, ys_r, pr)
        evals[sname] = asdict(m)

    # Reproducible trend baseline on temporal_holdout (`half_diff` feature)
    if splits["temporal_holdout"]:
        th = splits["temporal_holdout"]
        _, y_th, y_th_r = _featurize(th, cfg)
        trend_scores = np.array([1.0 / (1.0 + np.exp(-2.0 * s.static_features[1])) for s in th])
        trend_reg = np.array([s.static_features[1] for s in th])
        evals["baseline_prev_trend_temporal"] = asdict(
            compute_binary_metrics("baseline_prev_trend", y_th, trend_scores, trend_scores, y_th_r, trend_reg)
        )

    # Rare vs non-rare stratification across temporal + family holdouts
    held = splits["temporal_holdout"] + splits["family_holdout"]
    for label, sub in [
        ("strat_rare", [s for s in held if s.is_rare]),
        ("strat_common", [s for s in held if not s.is_rare]),
    ]:
        if sub:
            Xs, ys, ys_r = _featurize(sub, cfg)
            rp, cp, pr = net.predict(Xs)
            evals[label] = asdict(compute_binary_metrics(label, ys, rp, cp, ys_r, pr))

    return {
        "config": asdict(cfg),
        "data_sha256": data_sha,
        "param_l2_delta": param_l2_delta,
        "mean_grad_norm_epoch0": history[0]["grad_norm"] if history else 0.0,
        "mean_grad_norm_final": history[-1]["grad_norm"] if history else 0.0,
        "loss_initial": history[0]["train_loss"] if history else 0.0,
        "loss_final": history[-1]["train_loss"] if history else 0.0,
        "evaluations": evals,
    }


def build_ablation_suite(base_cfg: SequenceTrainConfig) -> list[tuple[str, SequenceTrainConfig]]:
    """Constructs 22 distinct comparative configurations covering seeds, architectures,
    window lengths, hidden widths, feature ablations, regularization, and null shuffle."""
    configs: list[tuple[str, SequenceTrainConfig]] = []
    # 3 primary seeds
    for s in (101, 202, 303):
        configs.append((f"primary_conv1d_seed{s}", SequenceTrainConfig(**{**asdict(base_cfg), "seed": s})))
    # Architecture variants
    for arch in ("mlp", "logistic"):
        for s in (101, 202, 303):
            configs.append((f"arch_{arch}_seed{s}", SequenceTrainConfig(**{**asdict(base_cfg), "arch": arch, "seed": s})))
    # Hidden dimensions
    for hd in (16, 64):
        configs.append((f"hidden_{hd}", SequenceTrainConfig(**{**asdict(base_cfg), "hidden_dim": hd})))
    # Feature ablations
    configs.append(("ablate_no_volume", SequenceTrainConfig(**{**asdict(base_cfg), "use_volume_features": False})))
    configs.append(("ablate_no_censoring", SequenceTrainConfig(**{**asdict(base_cfg), "use_censoring_features": False})))
    configs.append(("ablate_no_exposure", SequenceTrainConfig(**{**asdict(base_cfg), "use_exposure_features": False})))
    configs.append((
        "ablate_raw_ppm_only",
        SequenceTrainConfig(
            **{
                **asdict(base_cfg),
                "use_volume_features": False,
                "use_censoring_features": False,
                "use_exposure_features": False,
            }
        ),
    ))
    # Regularization and LR sweep
    for wd in (0.0, 1e-4, 1e-2):
        configs.append((f"wd_{wd}", SequenceTrainConfig(**{**asdict(base_cfg), "weight_decay": wd})))
    for lr in (1e-3, 6e-3):
        configs.append((f"lr_{lr}", SequenceTrainConfig(**{**asdict(base_cfg), "learning_rate": lr})))
    # Epoch & batch ablations
    for ep in (15, 60):
        configs.append((f"epochs_{ep}", SequenceTrainConfig(**{**asdict(base_cfg), "epochs": ep})))
    configs.append(("batch_32", SequenceTrainConfig(**{**asdict(base_cfg), "batch_size": 32})))
    # Null label-shuffle negative controls across 2 seeds
    for s in (101, 202):
        configs.append((f"null_shuffle_seed{s}", SequenceTrainConfig(**{**asdict(base_cfg), "seed": s, "shuffle_labels_null": True})))
    return configs
