"""Causal 1D Convolution + Gated Recurrent Unit (GRU) temporal sequence encoder with
exact backpropagation through time (BPTT), conformal forecast intervals, and
permutation feature importance."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ConformalIntervalResult:
    target_alpha: float
    quantile_radius: float
    empirical_coverage: float
    mean_width: float


class CausalGatedSequenceEncoder:
    """Pure-NumPy Causal 1D-Conv + Gated Recurrent Cell (GRU-style) trained end-to-end
    via exact BPTT on raw `(batch, W, C)` annual lexical trajectories."""

    def __init__(self, in_channels: int, conv_channels: int = 12, hidden_dim: int = 16, seed: int = 101) -> None:
        self.in_channels = in_channels
        self.conv_channels = conv_channels
        self.hidden_dim = hidden_dim
        rng = np.random.default_rng(seed)

        # Kernel width 3 causal conv: (3 * in_channels, conv_channels)
        self.W_conv = rng.normal(0.0, np.sqrt(2.0 / (3 * in_channels)), size=(3 * in_channels, conv_channels))
        self.b_conv = np.zeros(conv_channels, dtype=np.float64)

        # Gated recurrent step: update gate z, reset gate r, candidate h_tilde
        concat_dim = conv_channels + hidden_dim
        s_g = np.sqrt(1.0 / concat_dim)
        self.W_z = rng.normal(0.0, s_g, size=(concat_dim, hidden_dim))
        self.b_z = np.zeros(hidden_dim, dtype=np.float64)
        self.W_r = rng.normal(0.0, s_g, size=(concat_dim, hidden_dim))
        self.b_r = np.zeros(hidden_dim, dtype=np.float64)
        self.W_h = rng.normal(0.0, s_g, size=(concat_dim, hidden_dim))
        self.b_h = np.zeros(hidden_dim, dtype=np.float64)

        # Classification and delta-log regression readout heads
        s_out = np.sqrt(1.0 / hidden_dim)
        self.W_cls = rng.normal(0.0, s_out, size=(hidden_dim, 1))
        self.b_cls = np.zeros(1, dtype=np.float64)
        self.W_reg = rng.normal(0.0, s_out, size=(hidden_dim, 1))
        self.b_reg = np.zeros(1, dtype=np.float64)

    def _param_dict(self) -> dict[str, np.ndarray]:
        return {
            "W_conv": self.W_conv,
            "b_conv": self.b_conv,
            "W_z": self.W_z,
            "b_z": self.b_z,
            "W_r": self.W_r,
            "b_r": self.b_r,
            "W_h": self.W_h,
            "b_h": self.b_h,
            "W_cls": self.W_cls,
            "b_cls": self.b_cls,
            "W_reg": self.W_reg,
            "b_reg": self.b_reg,
        }

    def forward_sequence(
        self, X_seq: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
        """`X_seq` shape `(B, W, C)`. Returns `(logits, pred_reg, cache)`."""
        B, W, C = X_seq.shape
        padded = np.pad(X_seq, ((0, 0), (2, 0), (0, 0)), mode="constant")
        conv_inputs = np.empty((B, W, 3 * C), dtype=np.float64)
        conv_out = np.empty((B, W, self.conv_channels), dtype=np.float64)

        for t in range(W):
            patch = padded[:, t : t + 3, :].reshape(B, 3 * C)
            conv_inputs[:, t, :] = patch
            conv_out[:, t, :] = np.maximum(0.0, patch @ self.W_conv + self.b_conv)

        h_states = np.zeros((B, W + 1, self.hidden_dim), dtype=np.float64)
        z_gates = np.empty((B, W, self.hidden_dim), dtype=np.float64)
        r_gates = np.empty((B, W, self.hidden_dim), dtype=np.float64)
        h_cands = np.empty((B, W, self.hidden_dim), dtype=np.float64)

        for t in range(W):
            xt = conv_out[:, t, :]
            hp = h_states[:, t, :]
            cat = np.concatenate([xt, hp], axis=1)
            z = 1.0 / (1.0 + np.exp(-np.clip(cat @ self.W_z + self.b_z, -15.0, 15.0)))
            r = 1.0 / (1.0 + np.exp(-np.clip(cat @ self.W_r + self.b_r, -15.0, 15.0)))
            cat_r = np.concatenate([xt, r * hp], axis=1)
            h_tilde = np.tanh(np.clip(cat_r @ self.W_h + self.b_h, -15.0, 15.0))
            h_next = (1.0 - z) * hp + z * h_tilde

            z_gates[:, t, :] = z
            r_gates[:, t, :] = r
            h_cands[:, t, :] = h_tilde
            h_states[:, t + 1, :] = h_next

        h_final = h_states[:, W, :]
        logits = (h_final @ self.W_cls + self.b_cls).ravel()
        pred_reg = (h_final @ self.W_reg + self.b_reg).ravel()
        cache = {
            "conv_inputs": conv_inputs,
            "conv_out": conv_out,
            "h_states": h_states,
            "z_gates": z_gates,
            "r_gates": r_gates,
            "h_cands": h_cands,
        }
        return logits, pred_reg, cache

    def train_epoch(
        self,
        X_seq: np.ndarray,
        y_cls: np.ndarray,
        y_reg: np.ndarray,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 32,
        seed: int = 0,
    ) -> tuple[float, float]:
        """Executes one full epoch of mini-batch SGD+momentum BPTT across time steps."""
        rng = np.random.default_rng(seed)
        n = len(X_seq)
        perm = rng.permutation(n)
        losses = []
        gnorms = []

        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            Xb = X_seq[idx]
            yc = y_cls[idx]
            yr = y_reg[idx]
            B, W, _ = Xb.shape

            logits, pred_reg, cache = self.forward_sequence(Xb)
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
            bce = -np.mean(yc * np.log(probs + 1e-7) + (1.0 - yc) * np.log(1.0 - probs + 1e-7))
            mse = 0.25 * np.mean((pred_reg - yr) ** 2)
            losses.append(float(bce + mse))

            d_logits = ((probs - yc) / B)[:, None]
            d_reg = (0.5 * (pred_reg - yr) / B)[:, None]

            h_states = cache["h_states"]  # type: ignore[assignment]
            z_gates = cache["z_gates"]  # type: ignore[assignment]
            r_gates = cache["r_gates"]  # type: ignore[assignment]
            h_cands = cache["h_cands"]  # type: ignore[assignment]
            conv_out = cache["conv_out"]  # type: ignore[assignment]
            conv_inputs = cache["conv_inputs"]  # type: ignore[assignment]

            grads = {k: np.zeros_like(v) for k, v in self._param_dict().items()}
            h_final = h_states[:, W, :]
            grads["W_cls"] = h_final.T @ d_logits
            grads["b_cls"] = np.sum(d_logits, axis=0)
            grads["W_reg"] = h_final.T @ d_reg
            grads["b_reg"] = np.sum(d_reg, axis=0)

            dh = d_logits @ self.W_cls.T + d_reg @ self.W_reg.T
            dconv_out = np.zeros_like(conv_out)

            for t in range(W - 1, -1, -1):
                z = z_gates[:, t, :]
                r = r_gates[:, t, :]
                ht = h_cands[:, t, :]
                hp = h_states[:, t, :]
                xt = conv_out[:, t, :]

                dh_tilde = dh * z * (1.0 - ht * ht)
                dz = dh * (ht - hp) * z * (1.0 - z)
                dh_prev = dh * (1.0 - z)

                cat_r = np.concatenate([xt, r * hp], axis=1)
                grads["W_h"] += cat_r.T @ dh_tilde
                grads["b_h"] += np.sum(dh_tilde, axis=0)

                d_cat_r = dh_tilde @ self.W_h.T
                dxt = d_cat_r[:, : self.conv_channels]
                dr_hp = d_cat_r[:, self.conv_channels :]
                dr = dr_hp * hp * r * (1.0 - r)
                dh_prev += dr_hp * r

                cat = np.concatenate([xt, hp], axis=1)
                grads["W_z"] += cat.T @ dz
                grads["b_z"] += np.sum(dz, axis=0)
                grads["W_r"] += cat.T @ dr
                grads["b_r"] += np.sum(dr, axis=0)

                d_cat = dz @ self.W_z.T + dr @ self.W_r.T
                dxt += d_cat[:, : self.conv_channels]
                dh_prev += d_cat[:, self.conv_channels :]
                dconv_out[:, t, :] = dxt
                dh = dh_prev

            for t in range(W):
                dz_c = dconv_out[:, t, :] * (conv_out[:, t, :] > 0.0)
                grads["W_conv"] += conv_inputs[:, t, :].T @ dz_c
                grads["b_conv"] += np.sum(dz_c, axis=0)

            gnorm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads.values())))
            gnorms.append(gnorm)
            clip_s = min(1.0, 2.0 / max(gnorm, 1e-12))
            for k, p in self._param_dict().items():
                if k.startswith("W_"):
                    p -= lr * weight_decay * p
                p -= lr * clip_s * grads[k]

        return float(np.mean(losses)), float(np.mean(gnorms))


def compute_split_conformal_intervals(
    y_cal: np.ndarray,
    pred_cal: np.ndarray,
    y_test: np.ndarray,
    pred_test: np.ndarray,
    alpha: float = 0.10,
) -> ConformalIntervalResult:
    """Computes distribution-free split conformal prediction intervals `[pred - q, pred + q]`
    calibrated strictly on validation residuals and measured on frozen test samples."""
    if len(y_cal) < 5 or len(y_test) == 0:
        return ConformalIntervalResult(alpha, 0.0, 0.0, 0.0)
    res_cal = np.abs(y_cal - pred_cal)
    n = len(res_cal)
    q_level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    q = float(np.quantile(res_cal, q_level))
    covered = np.abs(y_test - pred_test) <= q
    return ConformalIntervalResult(
        target_alpha=alpha,
        quantile_radius=q,
        empirical_coverage=float(np.mean(covered)),
        mean_width=2.0 * q,
    )


def permutation_feature_importance(
    predict_fn,
    X: np.ndarray,
    y: np.ndarray,
    metric_fn,
    feature_names: list[str],
    seed: int = 11,
) -> list[dict[str, float | str]]:
    """Computes drop in validation/holdout metric when each feature column is permuted."""
    base_score = float(metric_fn(y, predict_fn(X)))
    rng = np.random.default_rng(seed)
    out: list[dict[str, float | str]] = []
    for j, fname in enumerate(feature_names):
        Xp = X.copy()
        Xp[:, j] = rng.permutation(Xp[:, j])
        perm_score = float(metric_fn(y, predict_fn(Xp)))
        out.append(
            {
                "feature": fname,
                "baseline_score": base_score,
                "permuted_score": perm_score,
                "importance_drop": base_score - perm_score,
            }
        )
    out.sort(key=lambda d: float(d["importance_drop"]), reverse=True)
    return out
