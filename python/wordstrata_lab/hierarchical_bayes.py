"""Empirical Hierarchical Poisson-Normal GLMM (Laplace EM) across word cohorts
and Posterior Predictive Checks (PPC) for dispersion and censoring rates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HierarchicalTermEstimate:
    term: str
    intercept_post: float
    slope_post: float
    se_intercept: float
    se_slope: float


@dataclass(frozen=True)
class HierarchicalCohortFit:
    fixed_intercept: float
    fixed_slope: float
    tau_intercept: float
    tau_slope: float
    em_iterations: int
    term_estimates: list[HierarchicalTermEstimate]
    ppc_dispersion_observed: float
    ppc_dispersion_simulated_mean: float
    ppc_p_value: float


def fit_hierarchical_poisson_cohort(
    cohort_series: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    em_iters: int = 8,
    seed: int = 42,
) -> HierarchicalCohortFit:
    """Fits a two-level random-intercept + random-slope Poisson-Normal GLMM via Laplace
    approximation + EM variance-component updates across a cohort of words:
      log(mu_{i,t}) = log(E_t) + (beta_0 + u_{i,0}) + (beta_1 + u_{i,1}) * x_t
    Input tuples: `(term, years, counts, log_exposure, obs_mask)`."""
    if not cohort_series:
        return HierarchicalCohortFit(0.0, 0.0, 0.5, 0.2, 0, [], 1.0, 1.0, 0.5)

    beta = np.array([0.0, 0.0], dtype=np.float64)
    tau2 = np.array([1.0, 0.15], dtype=np.float64)
    n_terms = len(cohort_series)
    u_modes = np.zeros((n_terms, 2), dtype=np.float64)
    post_vars = np.ones((n_terms, 2), dtype=np.float64) * 0.1

    prepared = []
    for term, yrs, cnts, off, mask in cohort_series:
        v = mask & np.isfinite(cnts) & np.isfinite(off) & (cnts >= 0)
        if np.sum(v) < 3:
            continue
        t_mid = float(np.mean(yrs[v]))
        x = (yrs[v] - t_mid) / 10.0
        prepared.append((term, cnts[v], off[v], x))

    if not prepared:
        return HierarchicalCohortFit(0.0, 0.0, 0.5, 0.2, 0, [], 1.0, 1.0, 0.5)

    n_valid = len(prepared)
    u_modes = np.zeros((n_valid, 2), dtype=np.float64)
    post_vars = np.ones((n_valid, 2), dtype=np.float64) * 0.1

    for _ in range(em_iters):
        prec = np.diag(1.0 / np.maximum(tau2, 1e-4))
        for idx, (_t, y, off, x) in enumerate(prepared):
            u = u_modes[idx].copy()
            X = np.column_stack([np.ones_like(x), x])
            for _nr in range(10):
                theta = beta + u
                eta = np.clip(off + X @ theta, -18.0, 18.0)
                mu = np.exp(eta)
                grad = X.T @ (y - mu) - prec @ u
                H = -(X.T * mu) @ X - prec
                try:
                    step = np.linalg.solve(-H, grad)
                except np.linalg.LinAlgError:
                    break
                u += 0.8 * step
                if np.max(np.abs(step)) < 1e-5:
                    break
            u_modes[idx] = u
            theta = beta + u
            eta = np.clip(off + X @ theta, -18.0, 18.0)
            mu = np.exp(eta)
            H_pos = (X.T * mu) @ X + prec
            try:
                cov = np.linalg.inv(H_pos)
                post_vars[idx] = np.maximum(1e-6, np.diag(cov))
            except np.linalg.LinAlgError:
                pass

        # M-step updates for fixed effects & variance components (including Laplace variance trace)
        beta = beta + np.mean(u_modes, axis=0)
        u_modes = u_modes - np.mean(u_modes, axis=0)
        tau2 = np.maximum(1e-4, np.mean(u_modes**2 + post_vars, axis=0))

    estimates = [
        HierarchicalTermEstimate(
            term=prepared[i][0],
            intercept_post=float(beta[0] + u_modes[i, 0]),
            slope_post=float(beta[1] + u_modes[i, 1]),
            se_intercept=float(np.sqrt(post_vars[i, 0])),
            se_slope=float(np.sqrt(post_vars[i, 1])),
        )
        for i in range(n_valid)
    ]

    # Posterior Predictive Check on Pearson dispersion across all cohort cells
    obs_chi2_sum = 0.0
    tot_cells = 0
    mu_all: list[np.ndarray] = []
    for i, (_t, y, off, x) in enumerate(prepared):
        X = np.column_stack([np.ones_like(x), x])
        theta = beta + u_modes[i]
        mu = np.exp(np.clip(off + X @ theta, -18.0, 18.0))
        obs_chi2_sum += float(np.sum(((y - mu) ** 2) / np.maximum(mu, 1e-6)))
        tot_cells += len(y)
        mu_all.append(mu)

    obs_disp = obs_chi2_sum / max(1, tot_cells - 2 * n_valid)
    rng = np.random.default_rng(seed)
    sim_disps = []
    for _ in range(40):
        s_chi2 = 0.0
        for mu in mu_all:
            sim_y = rng.poisson(np.clip(mu, 1e-6, 1e8))
            s_chi2 += float(np.sum(((sim_y - mu) ** 2) / np.maximum(mu, 1e-6)))
        sim_disps.append(s_chi2 / max(1, tot_cells - 2 * n_valid))
    ppc_p = float(np.mean(np.asarray(sim_disps) >= obs_disp))

    return HierarchicalCohortFit(
        fixed_intercept=float(beta[0]),
        fixed_slope=float(beta[1]),
        tau_intercept=float(np.sqrt(tau2[0])),
        tau_slope=float(np.sqrt(tau2[1])),
        em_iterations=em_iters,
        term_estimates=estimates,
        ppc_dispersion_observed=float(obs_disp),
        ppc_dispersion_simulated_mean=float(np.mean(sim_disps)),
        ppc_p_value=ppc_p,
    )
