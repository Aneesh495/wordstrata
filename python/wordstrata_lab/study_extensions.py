"""Extended econometric, causal, functional, and survival analyses integrated into
the Wordstrata study pipeline and automated thesis / documentation artifact builder."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np

from .bootstrap_ci import circular_block_bootstrap
from .causal_its import fit_segmented_its
from .corpus_qa import audit_denominator_epochs
from .denominators import parse_series_arrays
from .dialect_divergence import analyze_regional_convergence
from .did_panel import fit_twfe_event_study
from .extreme_values import analyze_tail_extremes
from .functional_pca import fit_functional_pca
from .granger_network import build_granger_spillover_network
from .homograph_disambig import evaluate_homograph_case_shift
from .morphological_productivity import evaluate_affix_productivity
from .power_calibration import compute_mde_rate_shift, wakefield_bfdp
from .state_space_ssm import kalman_rts_trend
from .survival_cure import cohort_persistence_from_series
from .synthetic_control import fit_synthetic_control
from .var_irf import bootstrap_var_irf, forecast_error_variance_decomposition, fit_var_p


def run_extended_studies(
    series_cache: dict[tuple[str, str, str], dict[str, Any]],
    available_corpora: list[str],
    gbooks_corpora: list[str],
    profile: str,
) -> dict[str, Any]:
    """Runs Studies 12-16 over cached Wordstrata series responses without zero-filling."""
    results: dict[str, Any] = {}

    # 1. Local-level Kalman/RTS latent trajectories across canonical technological & cultural terms
    ssm_summaries: list[dict[str, Any]] = []
    target_corpus = "eng-gb-2020" if "eng-gb-2020" in available_corpora else available_corpora[0]
    for term in ["computer", "algorithm", "internet", "freedom", "science", "telephone"]:
        item = series_cache.get((term, target_corpus, "case_folded"))
        if not item:
            continue
        arrs = parse_series_arrays(item)
        obs_mask = arrs["observed_mask"]
        if int(np.sum(obs_mask)) < 20:
            continue
        y_vals = np.where(obs_mask, arrs["ppm"], np.nan)
        ssm = kalman_rts_trend(y_vals)
        ssm_summaries.append(
            {
                "term": term,
                "corpus": target_corpus,
                "observed_years": int(np.sum(obs_mask)),
                "log_likelihood": round(float(ssm.log_likelihood), 3),
                "aic": round(float(ssm.aic), 3),
                "sigma_obs": round(float(ssm.sigma_obs), 4),
                "sigma_level": round(float(ssm.sigma_level), 4),
                "sigma_slope": round(float(ssm.sigma_slope), 4),
                "final_smoothed_ppm": round(float(ssm.level_smoothed[-1]), 4),
                "final_slope_ppm_per_yr": round(float(ssm.slope_smoothed[-1]), 5),
            }
        )
    results["state_space_trends"] = ssm_summaries

    # 2. Cross-regional VAR + Cholesky Orthogonalized IRF + Diebold-Yilmaz Granger Spillover
    var_report: dict[str, Any] = {}
    granger_report: dict[str, Any] = {}
    channels = [c for c in ["eng-us-2020", "eng-gb-2020", "eng-fiction-2020"] if c in available_corpora]
    if len(channels) >= 2:
        aligned_rows: list[list[float]] = []
        years_ref: list[int] = []
        term_probe = "computer"
        series_by_c = {c: series_cache.get((term_probe, c, "case_folded")) for c in channels}
        if all(series_by_c.values()):
            yr_maps = {}
            for c, s_item in series_by_c.items():
                yr_maps[c] = {
                    int(r["year"]): float(r.get("ppm", np.nan))
                    for r in s_item["series"]
                    if r.get("status") == "observed"
                }
            common_yrs = sorted(set.intersection(*(set(m.keys()) for m in yr_maps.values())))
            if len(common_yrs) >= 25:
                mat = np.array([[yr_maps[c][y] for c in channels] for y in common_yrs], dtype=np.float64)
                # First-difference log rates for covariance stationarity
                dmat = np.diff(np.log1p(mat), axis=0)
                if dmat.shape[0] >= 20:
                    try:
                        v_fit = fit_var_p(dmat, channels, lags=2)
                        fevd = forecast_error_variance_decomposition(v_fit, horizon=8)
                        irf_us_gb = bootstrap_var_irf(
                            dmat,
                            channels,
                            shock_channel=channels[0],
                            response_channel=channels[1],
                            lags=2,
                            horizon=6,
                            n_boot=60 if profile == "full" else 20,
                        )
                        var_report = {
                            "probe_term": term_probe,
                            "years_span": [common_yrs[0], common_yrs[-1]],
                            "n_diff_obs": int(dmat.shape[0]),
                            "stable_max_eigen_mod": round(v_fit.stable_max_eigen_mod, 4),
                            "bic": round(v_fit.bic, 4),
                            "irf_shock_0_to_1": irf_us_gb.__dict__,
                            "fevd": fevd,
                        }
                    except Exception as exc:
                        var_report = {"error": str(exc)}
                    try:
                        g_net = build_granger_spillover_network(
                            {c: dmat[:, idx] for idx, c in enumerate(channels)},
                            max_lag=2,
                        )
                        granger_report = g_net.__dict__ if hasattr(g_net, "__dict__") else g_net
                    except Exception as exc:
                        granger_report = {"error": str(exc)}
    results["var_spillover"] = var_report
    results["granger_network"] = granger_report

    # 3. Synthetic Control Counterfactual on post-1990 `internet` shock vs stable baseline vocabulary
    scm_report: dict[str, Any] = {}
    if "eng-us-2020" in available_corpora:
        treated_item = series_cache.get(("internet", "eng-us-2020", "case_folded"))
        donor_terms = ["telephone", "newspaper", "museum", "freedom", "library"]
        donor_items = [series_cache.get((dt, "eng-us-2020", "case_folded")) for dt in donor_terms]
        if treated_item and all(donor_items):
            yr_range = range(1970, 2020)
            def extract_vec(it: dict[str, Any]) -> list[float]:
                mp = {
                    int(r["year"]): float(r["ppm"]) if r.get("status") == "observed" else 0.0
                    for r in it["series"]
                }
                return [mp.get(y, 0.0) for y in yr_range]

            y_tr = np.asarray(extract_vec(treated_item), dtype=np.float64)
            y_dn = np.column_stack([extract_vec(d) for d in donor_items if d is not None])
            yrs = np.asarray(list(yr_range), dtype=int)
            try:
                scm = fit_synthetic_control(
                    y_tr,
                    y_dn,
                    donor_names=donor_terms,
                    years=yrs,
                    treat_year=1993,
                )
                scm_report = asdict(scm) if hasattr(scm, "__dataclass_fields__") else dict(scm)
            except Exception as exc:
                scm_report = {"error": str(exc)}
    results["synthetic_control_internet"] = scm_report

    # 4. Mixture-Cure Survival Durability & Functional PCA + Extreme Value Tails
    cohort_items = [
        item
        for (term, corp, view), item in series_cache.items()
        if corp == target_corpus and view == "case_folded"
    ]
    results["mixture_cure_survival"] = cohort_persistence_from_series(cohort_items, threshold_ppm=0.5)

    # Functional PCA across shared 1920-2019 series
    fpca_report: dict[str, Any] = {}
    yr_fpca = list(range(1920, 2020, 2))
    rows_fpca: list[np.ndarray] = []
    terms_fpca: list[str] = []
    for (term, corp, view), item in series_cache.items():
        if corp != target_corpus or view != "case_folded":
            continue
        mp = {
            int(r["year"]): float(r["ppm"])
            for r in item["series"]
            if r.get("status") == "observed"
        }
        if all(y in mp for y in yr_fpca):
            rows_fpca.append(np.array([mp[y] for y in yr_fpca], dtype=np.float64))
            terms_fpca.append(term)
    if len(rows_fpca) >= 6:
        try:
            fpca = fit_functional_pca(np.vstack(rows_fpca), n_components=3)
            fpca_report = {
                "n_curves": len(rows_fpca),
                "terms": terms_fpca[:12],
                "explained_variance_ratio": [round(float(x), 4) for x in fpca.explained_variance_ratio],
            }
        except Exception as exc:
            fpca_report = {"error": str(exc)}
    results["functional_pca"] = fpca_report

    # Extreme Value Peaks-Over-Threshold + Morphological Productivity + Interrupted Time Series + Block Bootstrap
    ev_rows: list[dict[str, Any]] = []
    its_rows: list[dict[str, Any]] = []
    boot_rows: list[dict[str, Any]] = []
    for term in ["computer", "algorithm", "freedom", "telephone"]:
        item = series_cache.get((term, target_corpus, "case_folded"))
        if not item:
            continue
        arrs = parse_series_arrays(item)
        obs = arrs["ppm"][arrs["observed_mask"]]
        yrs = arrs["years"][arrs["observed_mask"]]
        if obs.size >= 25:
            ev = analyze_tail_extremes(obs, quantile=0.80)
            ev_rows.append({"term": term, **(asdict(ev) if hasattr(ev, "__dataclass_fields__") else ev)})
            its = fit_segmented_its(yrs, obs, intervention_year=1990)
            its_rows.append({"term": term, **(asdict(its) if hasattr(its, "__dataclass_fields__") else its)})
            bb = circular_block_bootstrap(obs, block_length=5, n_boot=120, seed=7)
            boot_rows.append({"term": term, "block_len": 5, "mean_est": round(bb.estimate, 4), "ci95": [round(bb.ci95_low, 4), round(bb.ci95_high, 4)]})
    results["extreme_value_tails"] = ev_rows
    results["interrupted_time_series_1990"] = its_rows
    results["block_bootstrap_means"] = boot_rows

    # Morphological Productivity (Herfindahl / Baayen P on available derivatives)
    affix_counts = {}
    for term in ["organize", "organise", "organization", "globalization", "digitalization", "modernization"]:
        item = series_cache.get((term, target_corpus, "case_folded"))
        if item and item["summary"].get("mean_observed_ppm"):
            affix_counts[term] = float(item["summary"]["mean_observed_ppm"])
    if len(affix_counts) >= 3:
        morph = evaluate_affix_productivity(affix_counts)
        results["morphological_productivity"] = asdict(morph) if hasattr(morph, "__dataclass_fields__") else morph

    # TWFE DiD Event Study on US/GB Americanization shift across spelling pairs if present
    did_report: dict[str, Any] = {}
    if "eng-us-2020" in available_corpora and "eng-gb-2020" in available_corpora:
        probe_terms = ["labor", "color", "program", "organize"]
        yrs_did = list(range(1975, 2005))
        mat_rows = []
        tr_flags = []
        for pt in probe_terms:
            s_us = series_cache.get((pt, "eng-us-2020", "case_folded"))
            s_gb = series_cache.get((pt, "eng-gb-2020", "case_folded"))
            if s_us and s_gb:
                m_us = {int(r["year"]): float(r.get("ppm", np.nan)) for r in s_us["series"] if r.get("status") == "observed"}
                m_gb = {int(r["year"]): float(r.get("ppm", np.nan)) for r in s_gb["series"] if r.get("status") == "observed"}
                mat_rows.append([np.log1p(m_us.get(y, np.nan)) for y in yrs_did])
                tr_flags.append(True)
                mat_rows.append([np.log1p(m_gb.get(y, np.nan)) for y in yrs_did])
                tr_flags.append(False)
        if len(mat_rows) >= 4:
            try:
                did = fit_twfe_event_study(
                    np.asarray(mat_rows, dtype=np.float64),
                    np.asarray(tr_flags, dtype=bool),
                    yrs_did,
                    treatment_year=1990,
                    n_boot=60 if profile == "full" else 20,
                )
                did_report = asdict(did)
            except Exception as exc:
                did_report = {"error": str(exc)}
    results["did_event_study"] = did_report
    results["mde_reference_curve"] = [
        asdict(compute_mde_rate_shift(base_ppm, 1e9)) for base_ppm in (0.1, 1.0, 10.0, 100.0)
    ]
    results["bfdp_sample"] = asdict(wakefield_bfdp("H01", 0.45, 0.09, prior_prob_true=0.35))

    # Homograph case-collision probe on strict vs case-folded series if both exist
    homo_reports: list[dict[str, Any]] = []
    for probe in ["apple", "may", "freedom"]:
        st_it = series_cache.get((probe, target_corpus, "strict"))
        cf_it = series_cache.get((probe, target_corpus, "case_folded"))
        if st_it and cf_it:
            m_st = {int(r["year"]): float(r.get("match_count", 0)) for r in st_it["series"] if r.get("status") == "observed"}
            m_cf = {int(r["year"]): float(r.get("match_count", 0)) for r in cf_it["series"] if r.get("status") == "observed"}
            yrs_h = sorted(set(m_st.keys()) & set(m_cf.keys()))
            if len(yrs_h) >= 6:
                rep = evaluate_homograph_case_shift(
                    probe,
                    yrs_h,
                    [m_st[y] for y in yrs_h],
                    [m_cf[y] for y in yrs_h],
                )
                homo_reports.append(asdict(rep))
    results["homograph_case_shifts"] = homo_reports

    if "eng-us-2020" in available_corpora and "eng-gb-2020" in available_corpora:
        conv_rows = []
        for us_w, gb_w in [("color", "colour"), ("organize", "organise"), ("program", "programme")]:
            s_uu = series_cache.get((us_w, "eng-us-2020", "case_folded"))
            s_gu = series_cache.get((gb_w, "eng-us-2020", "case_folded"))
            s_ug = series_cache.get((us_w, "eng-gb-2020", "case_folded"))
            s_gg = series_cache.get((gb_w, "eng-gb-2020", "case_folded"))
            if s_uu and s_gu and s_ug and s_gg:
                yrs_c = sorted({int(r["year"]) for r in s_uu["series"] if r.get("status") == "observed"})
                if len(yrs_c) >= 10:
                    conv_rows.append(
                        asdict(
                            analyze_regional_convergence(
                                f"{us_w}/{gb_w}",
                                yrs_c,
                                [next((float(r.get("ppm", 0)) for r in s_uu["series"] if int(r["year"]) == y and r.get("status") == "observed"), 0.0) for y in yrs_c],
                                [next((float(r.get("ppm", 0)) for r in s_gu["series"] if int(r["year"]) == y and r.get("status") == "observed"), 0.0) for y in yrs_c],
                                [next((float(r.get("ppm", 0)) for r in s_ug["series"] if int(r["year"]) == y and r.get("status") == "observed"), 0.0) for y in yrs_c],
                                [next((float(r.get("ppm", 0)) for r in s_gg["series"] if int(r["year"]) == y and r.get("status") == "observed"), 0.0) for y in yrs_c],
                            )
                        )
                    )
        results["transatlantic_convergence"] = conv_rows

    return results
