"""Extended econometric, causal, functional, and survival analyses integrated into
the Wordstrata study pipeline and automated thesis / documentation artifact builder."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np

from .bootstrap_ci import run_stationary_block_bootstrap
from .causal_its import fit_interrupted_time_series
from .denominators import parse_series_arrays
from .dialect_divergence import analyze_regional_convergence
from .did_panel import fit_twfe_event_study
from .extreme_values import fit_peaks_over_threshold_gpd
from .functional_pca import run_functional_pca_cohort
from .granger_network import fit_var_spillover_network
from .homograph_disambig import evaluate_homograph_case_shift
from .morphological_productivity import score_affix_family_productivity
from .power_calibration import compute_mde_rate_shift, wakefield_bfdp
from .state_space_ssm import run_kalman_rts_local_trend
from .survival_cure import cohort_persistence_from_series
from .synthetic_control import fit_synthetic_control
from .var_irf import bootstrap_var_irf, forecast_error_variance_decomposition, fit_var_p


def _observed_ppm_by_year(item: dict[str, Any]) -> dict[int, float]:
    years, _m, _v, ppm, codes = parse_series_arrays(item)
    return {int(y): float(p) for y, p, c in zip(years, ppm, codes) if c == 1 and np.isfinite(p)}


def _observed_matches_by_year(item: dict[str, Any]) -> dict[int, float]:
    years, matches, _v, _p, codes = parse_series_arrays(item)
    return {int(y): float(m) for y, m, c in zip(years, matches, codes) if c == 1 and np.isfinite(m)}


def run_extended_studies(
    series_cache: dict[tuple[str, str, str], dict[str, Any]],
    available_corpora: list[str],
    gbooks_corpora: list[str],
    profile: str,
) -> dict[str, Any]:
    """Runs Studies 13-16 over cached Wordstrata series responses without zero-filling."""
    results: dict[str, Any] = {}
    if not available_corpora:
        return results

    # 1. Local-level Kalman/RTS latent trajectories across canonical technological & cultural terms
    ssm_summaries: list[dict[str, Any]] = []
    target_corpus = "eng-gb-2020" if "eng-gb-2020" in available_corpora else available_corpora[0]
    for term in ["computer", "algorithm", "internet", "freedom", "science", "telephone"]:
        item = series_cache.get((term, target_corpus, "case_folded"))
        if not item:
            continue
        years, _m, _v, ppm, codes = parse_series_arrays(item)
        obs_mask = (codes == 1) & np.isfinite(ppm)
        if int(np.sum(obs_mask)) < 20:
            continue
        log_rates = np.where(obs_mask, np.log1p(np.maximum(0.0, np.nan_to_num(ppm, nan=0.0))), 0.0)
        ssm = run_kalman_rts_local_trend(
            years=years.tolist(),
            log_rates=log_rates.tolist(),
            observed_mask=obs_mask.tolist(),
        )
        ssm_summaries.append(
            {
                "term": term,
                "corpus": target_corpus,
                "observed_years": int(np.sum(obs_mask)),
                "log_likelihood": round(float(ssm.innovation_loglik), 3),
                "sigma_obs": round(float(np.sqrt(max(0.0, ssm.obs_var))), 4),
                "sigma_level": round(float(np.sqrt(max(0.0, ssm.process_level_var))), 4),
                "sigma_slope": round(float(np.sqrt(max(0.0, ssm.process_slope_var))), 4),
                "final_smoothed_ppm": round(float(np.expm1(ssm.smoothed_level[-1])), 4) if ssm.smoothed_level else 0.0,
                "final_slope_ppm_per_yr": round(float(ssm.smoothed_slope_per_decade[-1] / 10.0), 5)
                if ssm.smoothed_slope_per_decade
                else 0.0,
            }
        )
    results["state_space_trends"] = ssm_summaries

    # 2. Cross-regional VAR + Cholesky Orthogonalized IRF + Diebold-Yilmaz Granger Spillover
    var_report: dict[str, Any] = {}
    granger_report: dict[str, Any] = {}
    channels = [c for c in ["eng-us-2020", "eng-gb-2020", "eng-fiction-2020"] if c in available_corpora]
    if len(channels) >= 2:
        term_probe = "computer"
        series_by_c = {c: series_cache.get((term_probe, c, "case_folded")) for c in channels}
        if all(series_by_c.values()):
            yr_maps = {c: _observed_ppm_by_year(s_item) for c, s_item in series_by_c.items() if s_item}
            common_yrs = sorted(set.intersection(*(set(m.keys()) for m in yr_maps.values())))
            if len(common_yrs) >= 25:
                mat = np.array([[yr_maps[c][y] for c in channels] for y in common_yrs], dtype=np.float64)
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
                        g_net = fit_var_spillover_network(channels, dmat, lag_p=2, horizon_h=6)
                        granger_report = g_net.to_dict() if hasattr(g_net, "to_dict") else asdict(g_net)
                    except Exception as exc:
                        granger_report = {"error": str(exc)}
    results["var_spillover"] = var_report
    results["granger_network"] = granger_report

    # 3. Synthetic Control Counterfactual on post-1993 `internet` shock vs baseline vocabulary
    scm_report: dict[str, Any] = {}
    if "eng-us-2020" in available_corpora:
        treated_item = series_cache.get(("internet", "eng-us-2020", "case_folded"))
        donor_terms = ["telephone", "newspaper", "museum", "freedom", "library"]
        donor_items = [series_cache.get((dt, "eng-us-2020", "case_folded")) for dt in donor_terms]
        if treated_item and all(donor_items):
            yr_range = list(range(1970, 2020))
            tr_mp = _observed_ppm_by_year(treated_item)
            dn_mps = [_observed_ppm_by_year(d) for d in donor_items if d is not None]
            y_tr = np.asarray([tr_mp.get(y, 0.0) for y in yr_range], dtype=np.float64)
            y_dn = np.column_stack([[mp.get(y, 0.0) for y in yr_range] for mp in dn_mps])
            try:
                scm = fit_synthetic_control(
                    years=yr_range,
                    treated_series=y_tr.tolist(),
                    donor_matrix=y_dn,
                    donor_labels=donor_terms,
                    event_year=1993,
                    treated_label="internet",
                    run_placebo=True,
                )
                scm_report = scm.to_dict() if hasattr(scm, "to_dict") else asdict(scm)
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

    fpca_report: dict[str, Any] = {}
    yr_fpca = list(range(1920, 2020, 2))
    curves_vals: list[list[float]] = []
    curves_masks: list[list[bool]] = []
    terms_fpca: list[str] = []
    for (term, corp, view), item in series_cache.items():
        if corp != target_corpus or view != "case_folded":
            continue
        mp = _observed_ppm_by_year(item)
        if sum(1 for y in yr_fpca if y in mp) >= len(yr_fpca) // 2:
            curves_vals.append([mp.get(y, 0.0) for y in yr_fpca])
            curves_masks.append([y in mp for y in yr_fpca])
            terms_fpca.append(term)
    if len(curves_vals) >= 4:
        try:
            fpca = run_functional_pca_cohort(yr_fpca, curves_vals, curves_masks, n_components=3, n_clusters=3)
            fpca_report = {
                "n_curves": fpca.n_curves,
                "terms": terms_fpca[:12],
                "explained_variance_ratios": [round(float(x), 4) for x in fpca.explained_variance_ratios],
                "cluster_assignments": fpca.cluster_assignments[:12],
            }
        except Exception as exc:
            fpca_report = {"error": str(exc)}
    results["functional_pca"] = fpca_report

    # Extreme Value Peaks-Over-Threshold + Interrupted Time Series + Block Bootstrap
    ev_rows: list[dict[str, Any]] = []
    its_rows: list[dict[str, Any]] = []
    boot_rows: list[dict[str, Any]] = []
    for term in ["computer", "algorithm", "freedom", "telephone"]:
        item = series_cache.get((term, target_corpus, "case_folded"))
        if not item:
            continue
        years, _m, _v, ppm, codes = parse_series_arrays(item)
        obs_mask = (codes == 1) & np.isfinite(ppm)
        obs = ppm[obs_mask]
        yrs = years[obs_mask]
        if obs.size >= 25:
            ev = fit_peaks_over_threshold_gpd(obs.tolist(), threshold_quantile=0.80)
            ev_rows.append({"term": term, **asdict(ev)})
            its = fit_interrupted_time_series(yrs.tolist(), obs.tolist(), intervention_year=1990)
            its_rows.append({"term": term, **asdict(its)})
            bb = run_stationary_block_bootstrap(
                obs, lambda x: float(np.mean(x)), mean_block_length=5.0, n_replicates=120, seed=7
            )
            boot_rows.append(
                {
                    "term": term,
                    "block_len": 5,
                    "mean_est": round(bb.point_estimate, 4),
                    "ci95": [round(bb.percentile_ci95[0], 4), round(bb.percentile_ci95[1], 4)],
                }
            )
    results["extreme_value_tails"] = ev_rows
    results["interrupted_time_series_1990"] = its_rows
    results["block_bootstrap_means"] = boot_rows

    # Morphological Productivity
    affix_counts = {}
    for term in ["organize", "organise", "organization", "globalization", "digitalization", "modernization"]:
        item = series_cache.get((term, target_corpus, "case_folded"))
        if item and item["summary"].get("mean_observed_ppm"):
            affix_counts[term] = float(item["summary"]["mean_observed_ppm"])
    if len(affix_counts) >= 3:
        results["morphological_productivity"] = score_affix_family_productivity(affix_counts)

    # TWFE DiD Event Study on US/GB Americanization shift across spelling pairs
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
                m_us = _observed_ppm_by_year(s_us)
                m_gb = _observed_ppm_by_year(s_gb)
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

    homo_reports: list[dict[str, Any]] = []
    for probe in ["apple", "may", "freedom"]:
        st_it = series_cache.get((probe, target_corpus, "strict"))
        cf_it = series_cache.get((probe, target_corpus, "case_folded"))
        if st_it and cf_it:
            m_st = _observed_matches_by_year(st_it)
            m_cf = _observed_matches_by_year(cf_it)
            yrs_h = sorted(set(m_st.keys()) & set(m_cf.keys()))
            if len(yrs_h) >= 6:
                rep = evaluate_homograph_case_shift(
                    probe, yrs_h, [m_st[y] for y in yrs_h], [m_cf[y] for y in yrs_h]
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
                m_uu = _observed_ppm_by_year(s_uu)
                m_gu = _observed_ppm_by_year(s_gu)
                m_ug = _observed_ppm_by_year(s_ug)
                m_gg = _observed_ppm_by_year(s_gg)
                yrs_c = sorted(m_uu.keys())
                if len(yrs_c) >= 10:
                    conv_rows.append(
                        asdict(
                            analyze_regional_convergence(
                                f"{us_w}/{gb_w}",
                                yrs_c,
                                [m_uu.get(y, 0.0) for y in yrs_c],
                                [m_gu.get(y, 0.0) for y in yrs_c],
                                [m_ug.get(y, 0.0) for y in yrs_c],
                                [m_gg.get(y, 0.0) for y in yrs_c],
                            )
                        )
                    )
        results["transatlantic_convergence"] = conv_rows

    return results
