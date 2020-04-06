"""Right-censored Kaplan-Meier persistence curves and Mixture-Cure Weibull survival models
separating permanently institutionalized neologisms from transient vogue fads."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class KaplanMeierStep:
    """Single step in a right-censored Kaplan-Meier survival curve."""

    duration: int
    at_risk: int
    events: int
    censored: int
    survival_prob: float
    ci95_low: float
    ci95_high: float


@dataclass(frozen=True)
class MixtureCureFit:
    """Weibull Mixture-Cure model: S(t) = pi_cured + (1 - pi_cured) * exp(-(lambda * t)^kappa)."""

    cured_fraction: float
    susceptible_fraction: float
    weibull_scale_years: float
    weibull_shape_k: float
    median_susceptible_half_life: float
    log_likelihood: float
    aic: float
    n_subjects: int
    n_events: int
    n_right_censored: int


def kaplan_meier_censored(
    durations: Sequence[int | float],
    events: Sequence[bool | int],
) -> list[KaplanMeierStep]:
    """Computes Greenwood-CI Kaplan-Meier survival curve handling censoring cleanly.

    `events[i] == True` denotes fade-out / fall below observability floor (`<=40`);
    `events[i] == False` denotes right-censored persistence at the end of observation span.
    """
    d_arr = np.asarray(durations, dtype=np.float64)
    e_arr = np.asarray(events, dtype=bool)
    if d_arr.size == 0 or d_arr.size != e_arr.size:
        return []

    unique_times = sorted(set(int(max(1, round(x))) for x in d_arr))
    n_total = len(d_arr)
    at_risk = n_total
    surv = 1.0
    greenwood_sum = 0.0
    steps: list[KaplanMeierStep] = []

    for t in unique_times:
        mask_t = np.rint(d_arr).astype(int) == t
        d_i = int(np.sum(mask_t & e_arr))
        c_i = int(np.sum(mask_t & (~e_arr)))
        if d_i > 0 and at_risk > 0:
            surv *= 1.0 - float(d_i) / float(at_risk)
            if at_risk > d_i:
                greenwood_sum += float(d_i) / float(at_risk * (at_risk - d_i))
        se = surv * np.sqrt(max(0.0, greenwood_sum))
        lo = float(np.clip(surv - 1.96 * se, 0.0, 1.0))
        hi = float(np.clip(surv + 1.96 * se, 0.0, 1.0))
        steps.append(
            KaplanMeierStep(
                duration=t,
                at_risk=at_risk,
                events=d_i,
                censored=c_i,
                survival_prob=round(float(surv), 6),
                ci95_low=round(lo, 6),
                ci95_high=round(hi, 6),
            )
        )
        at_risk -= d_i + c_i
    return steps


def fit_weibull_mixture_cure(
    durations: Sequence[float],
    events: Sequence[bool | int],
) -> MixtureCureFit:
    """Maximum likelihood Weibull Mixture-Cure survival fit for lexicon durability.

    Models cohort survival as `S_pop(t) = pi + (1 - pi) * S_u(t)` where `pi` is the
    estimated probability a newly observed form achieves permanent long-run fixation.
    """
    t = np.maximum(1.0, np.asarray(durations, dtype=np.float64))
    ev = np.asarray(events, dtype=bool)
    n_events = int(np.sum(ev))
    n_cens = int(t.size - n_events)

    if t.size < 4:
        raise ValueError("Need at least 4 subjects for mixture cure fit")

    def neg_ll(theta: np.ndarray) -> float:
        logit_pi, log_lam, log_k = theta
        pi = 1.0 / (1.0 + np.exp(-np.clip(logit_pi, -8.0, 8.0)))
        lam = np.exp(np.clip(log_lam, -8.0, 2.0))
        k = np.exp(np.clip(log_k, -2.0, 2.0))

        u = np.clip((lam * t) ** k, 1e-12, 80.0)
        s_u = np.exp(-u)
        f_u = k * lam * ((lam * t) ** (k - 1.0)) * s_u

        lik_ev = np.maximum(1e-15, (1.0 - pi) * f_u)
        lik_ce = np.maximum(1e-15, pi + (1.0 - pi) * s_u)
        ll = np.sum(np.where(ev, np.log(lik_ev), np.log(lik_ce)))
        # Mild L2 prior keeps optimization well-conditioned when events are scarce
        prior = 0.05 * (logit_pi ** 2 + (log_k ** 2))
        return float(-ll + prior)

    init_pi = np.clip(float(n_cens) / float(max(1, t.size)), 0.08, 0.92)
    init = np.array(
        [np.log(init_pi / (1.0 - init_pi)), np.log(1.0 / max(2.0, float(np.median(t)))), 0.1],
        dtype=np.float64,
    )
    opt = minimize(neg_ll, init, method="L-BFGS-B", bounds=[(-6.0, 6.0), (-7.0, 1.5), (-1.5, 1.5)])
    logit_pi, log_lam, log_k = opt.x
    pi = float(1.0 / (1.0 + np.exp(-logit_pi)))
    lam = float(np.exp(log_lam))
    k = float(np.exp(log_k))
    ll = float(-opt.fun)
    median_half = (np.log(2.0) ** (1.0 / max(0.1, k))) / max(1e-9, lam)

    return MixtureCureFit(
        cured_fraction=round(pi, 6),
        susceptible_fraction=round(1.0 - pi, 6),
        weibull_scale_years=round(1.0 / max(1e-9, lam), 4),
        weibull_shape_k=round(k, 4),
        median_susceptible_half_life=round(float(median_half), 4),
        log_likelihood=round(ll, 4),
        aic=round(2.0 * 3.0 - 2.0 * ll, 4),
        n_subjects=int(t.size),
        n_events=n_events,
        n_right_censored=n_cens,
    )


def cohort_persistence_from_series(series_list: Sequence[dict[str, Any]], threshold_ppm: float = 0.25) -> dict[str, Any]:
    """Derives survival durations & fade-out events directly from Wordstrata series payloads."""
    durations: list[int] = []
    events: list[bool] = []
    terms: list[str] = []

    for item in series_list:
        term = str(item.get("query", item.get("canonical_term", "")))
        obs_years = []
        all_years = []
        for row in item.get("series", []):
            yr = int(row["year"])
            all_years.append(yr)
            st = row.get("status")
            if isinstance(st, dict):
                if st.get("status") == "observed" and float(st.get("ppm", 0.0)) >= threshold_ppm:
                    obs_years.append(yr)
            elif st == "observed" and float(row.get("ppm", 0.0)) >= threshold_ppm:
                obs_years.append(yr)
        if not obs_years:
            continue
        first_yr = min(obs_years)
        last_yr = max(obs_years)
        max_corpus_yr = max(all_years)
        span = max(1, last_yr - first_yr + 1)
        faded = last_yr < (max_corpus_yr - 4)
        durations.append(span)
        events.append(faded)
        terms.append(term)

    if len(durations) < 4:
        return {"n_subjects": len(durations), "km_steps": [], "cure_fit": None}

    km = kaplan_meier_censored(durations, events)
    cure = fit_weibull_mixture_cure(durations, events)
    return {
        "terms_included": terms,
        "n_subjects": len(durations),
        "threshold_ppm": threshold_ppm,
        "km_steps": [s.__dict__ for s in km],
        "cure_fit": cure.__dict__,
    }
