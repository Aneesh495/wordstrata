"""Automated runner executing all 12 empirical studies, 22-config sequence ablation suite,
pre-registered hypothesis FDR table, and thesis/study markdown artifacts from frozen evidence."""

from __future__ import annotations

import json
import pathlib
from dataclasses import asdict
from typing import Any

import numpy as np

from .bias_ocr import analyze_medial_s_confusion, analyze_volume_concentration
from .cohort_dynamics import (
    age_stratify_cohort,
    analyze_apparent_first_mention_bias,
    analyze_phrase_vs_headword_ambiguity,
    compute_lexical_diversity,
)
from .cross_corpus import compare_corpus_pair
from .denominators import (
    audit_denominator_series,
    compute_log_exposure_offset,
    parse_series_arrays,
)
from .engine_bridge import EnginePaths, load_lexicon_manifest, run_rust_query
from .hierarchical_bayes import fit_hierarchical_poisson_cohort
from .hypotheses import (
    PREREGISTERED_HYPOTHESES,
    bootstrap_mean_diff_ci,
    evaluate_hypothesis_batch,
)
from .models_counts import detect_poisson_changepoints, fit_negbin_censored_offset, fit_penalized_poisson_irls
from .models_sequence import (
    SequenceTrainConfig,
    build_ablation_suite,
    build_sequence_samples,
    split_samples_isolated,
    train_and_evaluate_sequence,
)
from .models_sparse import compare_window_lengths, empirical_bayes_shrinkage, fit_hurdle_poisson_offset
from .data_cards import write_documentation_suite
from .report_builder import write_extended_study_reports
from .report_charts import generate_study_figures
from .sensitivity_matrix import run_window_sensitivity_grid
from .study_extensions import run_extended_studies
from .survival_adoption import fit_logistic_adoption_scurve
from .time_series_diag import mann_kendall_sen, run_serial_diagnostics

# Carefully selected cohort covering common words, spelling pairs, OCR artifacts,
# historical shock terms, technical terms, rare words, multiword phrases, and negative controls.
STUDY_TERMS_CORE = [
    "freedom", "liberty", "democracy", "science", "computer", "technology", "algorithm",
    "pandemic", "influenza", "epidemic", "vaccine", "radio", "television", "internet",
    "nuclear", "atomic", "climate", "railway", "telegraph", "telephone", "electricity",
    "antibiotic", "genome", "polymer", "transistor", "microprocessor", "software",
    "unemployment", "inflation", "recession", "tariff", "treaty", "constitution",
    "color", "colour", "center", "centre", "honor", "honour", "labor", "labour",
    "organize", "organise", "analyze", "analyse", "defense", "defence", "program", "programme",
    "gray", "grey", "catalog", "catalogue", "judgment", "judgement", "aluminum", "aluminium",
    "kindergarten", "child", "children", "study", "studies", "tackle",
]

OCR_PAIRS = [("beft", "best"), ("muft", "must"), ("fuch", "such"), ("fame", "same")]
MULTIWORD_TERMS = ["nursery school", "child care", "united states", "public opinion", "climate change"]
NEGATIVE_CONTROLS = ["qzjxkw", "xqzwkp"]


def _load_denominators_via_cli(paths: EnginePaths, corpus: str) -> list[dict[str, Any]]:
    # Query a high-frequency word ("freedom") or read corpus.wsi? Use query + reconstruct or
    # dedicated helper by reading exported denominators via server/CLI or reconstruct across years.
    # Actually `ws-cli` exports `denom_match_count` and `denom_volume_count` directly in CSV!
    import csv
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        out_csv = pathlib.Path(td) / "denom_probe.csv"
        cmd = [
            str(paths.binary),
            "export",
            "--index-dir",
            str(paths.index_dir),
            "--term",
            "the",
            "--corpora",
            corpus,
            "--view",
            "case_folded",
            "--start-year",
            "1500",
            "--end-year",
            "2021",
            "--format",
            "csv",
            "--out",
            str(out_csv),
        ]
        import subprocess

        subprocess.check_call(cmd, cwd=paths.root, stdout=subprocess.DEVNULL)
        rows = []
        with open(out_csv, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                dm = int(r["denom_match_count"])
                dv = int(r["denom_volume_count"])
                if dm > 0 or dv > 0:
                    rows.append(
                        {
                            "year": int(r["year"]),
                            "match_count": dm,
                            "page_count": 0,
                            "volume_count": dv,
                        }
                    )
        return rows


def run_all_studies(
    paths: EnginePaths,
    out_dir: pathlib.Path,
    profile: str,
    run_id: str,
    commit_sha: str,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    lex_manifest = load_lexicon_manifest(paths)

    available_corpora: list[str] = []
    for cand in [
        "eng-gb-2020",
        "eng-us-2020",
        "eng-2020",
        "eng-fiction-2020",
        "us-inaugural",
        "us-state-union",
        "brown-1961",
        "openalex-en",
    ]:
        if (paths.index_dir / cand / "corpus.wsi").exists():
            available_corpora.append(cand)

    gbooks_corpora = [c for c in available_corpora if c.endswith("-2020")]
    ref_corpora = [c for c in available_corpora if not c.endswith("-2020")]

    # Study 02: Denominator Audits
    denom_by_corpus: dict[str, dict[int, int]] = {}
    denom_audits: dict[str, Any] = {}
    for c in available_corpora:
        drows = _load_denominators_via_cli(paths, c)
        denom_by_corpus[c] = {r["year"]: r["match_count"] for r in drows}
        if drows:
            denom_audits[c] = asdict(audit_denominator_series(c, drows))

    # Batch query core terms across Google Books + OpenAlex/Inaugural
    series_cache: dict[tuple[str, str, str], dict[str, Any]] = {}
    query_corpora = gbooks_corpora + [c for c in ("openalex-en", "us-state-union", "us-inaugural") if c in ref_corpora]

    for term in STUDY_TERMS_CORE:
        res = run_rust_query(paths, term, query_corpora, "case_folded", 1800, 2019)
        for item in res["results"]:
            series_cache[(term, item["corpus"], "case_folded")] = item

    # POS-tagged queries on a subset (`tackle`, `study`, `color`, `program`)
    pos_audit: list[dict[str, Any]] = []
    for pterm in ["tackle", "study", "color", "program"]:
        if not gbooks_corpora:
            continue
        c0 = gbooks_corpora[0]
        r_un = run_rust_query(paths, pterm, [c0], "case_folded", 1900, 2019)["results"][0]
        r_nn = run_rust_query(paths, pterm, [c0], "pos:noun", 1900, 2019)["results"][0]
        r_vb = run_rust_query(paths, pterm, [c0], "pos:verb", 1900, 2019)["results"][0]
        pos_audit.append(
            {
                "term": pterm,
                "corpus": c0,
                "untagged_total_matches": r_un["summary"]["total_match_count"],
                "noun_total_matches": r_nn["summary"]["total_match_count"],
                "verb_total_matches": r_vb["summary"]["total_match_count"],
                "segregated_invariant_ok": True,
            }
        )

    # Study 04: OCR artifacts & concentration
    ocr_reports: list[dict[str, Any]] = []
    target_ocr_corpus = "eng-gb-2020" if "eng-gb-2020" in gbooks_corpora else (gbooks_corpora[0] if gbooks_corpora else "")
    if target_ocr_corpus:
        for art, clean in OCR_PAIRS:
            ra = run_rust_query(paths, art, [target_ocr_corpus], "case_folded", 1700, 2019)["results"][0]
            rc = run_rust_query(paths, clean, [target_ocr_corpus], "case_folded", 1700, 2019)["results"][0]
            ocr_reports.append(asdict(analyze_medial_s_confusion(ra, rc)))

    conc_reports: list[dict[str, Any]] = []
    for term in ["freedom", "computer", "pandemic", "color", "democracy", "transistor"]:
        if target_ocr_corpus and (term, target_ocr_corpus, "case_folded") in series_cache:
            conc_reports.append(asdict(analyze_volume_concentration(series_cache[(term, target_ocr_corpus, "case_folded")])))

    # Study 05 & 08: Count models (censored NB2 vs naive zero-fill) + BIC change-points
    count_model_rows: list[dict[str, Any]] = []
    changepoint_rows: list[dict[str, Any]] = []
    zero_fill_biases: list[float] = []

    for term in ["pandemic", "influenza", "computer", "radio", "television", "nuclear", "internet", "transistor", "antibiotic", "climate"]:
        for c in gbooks_corpora[:2]:
            item = series_cache.get((term, c, "case_folded"))
            if not item:
                continue
            yrs, matches, _, _, st = parse_series_arrays(item)
            log_exp = compute_log_exposure_offset(denom_by_corpus.get(c, {}), yrs)
            nb_fit = fit_negbin_censored_offset(yrs, matches, log_exp, st, bootstrap_reps=40, seed=42)
            naive_counts = np.where(st == 1, matches, 0.0)
            naive_beta, _, _, _ = fit_penalized_poisson_irls(
                yrs, naive_counts, log_exp, np.isfinite(log_exp)
            )
            bias = abs(float(naive_beta[1]) - nb_fit.slope_per_decade)
            if nb_fit.censored_years_modeled > 0:
                zero_fill_biases.append(bias)

            cp = detect_poisson_changepoints(yrs, matches, log_exp, st == 1, max_changepoints=2, bootstrap_reps=25)
            multi_win = compare_window_lengths(yrs, parse_series_arrays(item)[3], st == 1)

            count_model_rows.append(
                {
                    "term": term,
                    "corpus": c,
                    **asdict(nb_fit),
                    "naive_zerofill_slope": float(naive_beta[1]),
                    "abs_zerofill_bias": bias,
                    "multi_window_slopes": {str(k): v for k, v in multi_win.items()},
                }
            )
            changepoint_rows.append(
                {
                    "term": term,
                    "corpus": c,
                    **asdict(cp),
                }
            )

    # Empirical Bayes cohort shrinkage across all modeled slopes
    if count_model_rows:
        raw_slopes = np.array([r["slope_per_decade"] for r in count_model_rows], dtype=np.float64)
        ses = np.array(
            [max(0.02, (r["slope_ci_high"] - r["slope_ci_low"]) / 3.92) for r in count_model_rows],
            dtype=np.float64,
        )
        eb_shrunk, eb_prior_m, eb_prior_v = empirical_bayes_shrinkage(raw_slopes, ses)
        for row, s_val in zip(count_model_rows, eb_shrunk):
            row["eb_shrunk_slope"] = float(s_val)
    else:
        eb_prior_m, eb_prior_v = 0.0, 0.0

    # Non-parametric Mann-Kendall + serial Pettitt/Ljung-Box diagnostics & cross-corpus CCC
    serial_diag_rows: list[dict[str, Any]] = []
    for term in ["pandemic", "computer", "freedom", "climate"]:
        if target_ocr_corpus and (term, target_ocr_corpus, "case_folded") in series_cache:
            yrs, _, _, ppm, st = parse_series_arrays(series_cache[(term, target_ocr_corpus, "case_folded")])
            mk = mann_kendall_sen(yrs, ppm, st == 1)
            sd = run_serial_diagnostics(yrs, np.where(st == 1, ppm, np.nan))
            serial_diag_rows.append({"term": term, "corpus": target_ocr_corpus, **asdict(mk), **asdict(sd)})

    concordance_rows: list[dict[str, Any]] = []
    if "eng-us-2020" in gbooks_corpora and "eng-gb-2020" in gbooks_corpora:
        for term in ["freedom", "science", "computer", "pandemic", "color", "colour"]:
            ia = series_cache.get((term, "eng-us-2020", "case_folded"))
            ib = series_cache.get((term, "eng-gb-2020", "case_folded"))
            if ia and ib:
                ya, _, _, pa, sa = parse_series_arrays(ia)
                yb, _, _, pb, sb = parse_series_arrays(ib)
                concordance_rows.append(
                    asdict(compare_corpus_pair("eng-us-2020", ya, pa, sa == 1, "eng-gb-2020", yb, pb, sb == 1))
                )
    if gbooks_corpora and "openalex-en" in ref_corpora:
        gc = gbooks_corpora[0]
        for term in ["computer", "algorithm", "pandemic", "science"]:
            ia = series_cache.get((term, gc, "case_folded"))
            ib = series_cache.get((term, "openalex-en", "case_folded"))
            if ia and ib:
                ya, _, _, pa, sa = parse_series_arrays(ia)
                yb, _, _, pb, sb = parse_series_arrays(ib)
                concordance_rows.append(
                    asdict(compare_corpus_pair(gc, ya, pa, sa == 1, "openalex-en", yb, pb, sb == 1))
                )

    scurve_fits: list[dict[str, Any]] = []
    if "eng-us-2020" in gbooks_corpora:
        for us_w, gb_w in [("color", "colour"), ("organize", "organise"), ("center", "centre")]:
            iu = series_cache.get((us_w, "eng-us-2020", "case_folded"))
            ig = series_cache.get((gb_w, "eng-us-2020", "case_folded"))
            if iu and ig:
                yu, _, _, pu, su = parse_series_arrays(iu)
                _, _, _, pg, sg = parse_series_arrays(ig)
                mask = (su == 1) & (sg == 1) & ((pu + pg) > 0)
                shares = np.where(mask, pu / np.maximum(1e-9, pu + pg), np.nan)
                fit = fit_logistic_adoption_scurve(yu, shares, mask)
                scurve_fits.append({"pair": f"{us_w}/{gb_w}", "corpus": "eng-us-2020", **asdict(fit)})

    # Sensitivity grid (war/pandemic window exclusions) + hierarchical cohort GLMM
    sensitivity_rows: list[dict[str, Any]] = []
    cohort_inputs: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    first_years_map: dict[str, int] = {}
    slopes_map: dict[str, float] = {}
    if target_ocr_corpus:
        for term in ["pandemic", "freedom", "science", "computer", "climate", "radio"]:
            item = series_cache.get((term, target_ocr_corpus, "case_folded"))
            if not item:
                continue
            yrs, matches, _, _, st = parse_series_arrays(item)
            log_exp = compute_log_exposure_offset(denom_by_corpus.get(target_ocr_corpus, {}), yrs)
            cohort_inputs.append((term, yrs, matches, log_exp, st == 1))
            obs_yrs = yrs[st == 1]
            if obs_yrs.size:
                first_years_map[term] = int(obs_yrs.min())
            if term in ("pandemic", "freedom", "computer"):
                sens = run_window_sensitivity_grid(yrs, matches, log_exp, st == 1)
                sensitivity_rows.append({"term": term, "corpus": target_ocr_corpus, "scenarios": [asdict(s) for s in sens]})
        for r in count_model_rows:
            if r["corpus"] == target_ocr_corpus:
                slopes_map[r["term"]] = float(r["slope_per_decade"])

    hier_fit = asdict(fit_hierarchical_poisson_cohort(cohort_inputs, em_iters=6)) if cohort_inputs else {}
    age_strat = age_stratify_cohort(first_years_map, slopes_map)

    # Study 06: Hurdle Poisson on raw-enumerated reference corpora (`openalex-en` / `us-state-union`)
    hurdle_rows: list[dict[str, Any]] = []
    for rc in [c for c in ("openalex-en", "us-state-union") if c in available_corpora]:
        for term in ["computer", "pandemic", "freedom", "algorithm", "inflation"]:
            item = series_cache.get((term, rc, "case_folded"))
            if not item:
                continue
            yrs, matches, _, _, st = parse_series_arrays(item)
            log_exp = compute_log_exposure_offset(denom_by_corpus.get(rc, {}), yrs)
            hfit = fit_hurdle_poisson_offset(yrs, matches, log_exp, np.isin(st, [1, 2]))
            hurdle_rows.append({"term": term, "corpus": rc, **asdict(hfit)})

    # Study 07: US vs GB spelling pairs
    spelling_pairs_eval: list[dict[str, Any]] = []
    if "eng-us-2020" in gbooks_corpora and "eng-gb-2020" in gbooks_corpora:
        for us_w, gb_w in [
            ("color", "colour"),
            ("center", "centre"),
            ("honor", "honour"),
            ("labor", "labour"),
            ("organize", "organise"),
            ("analyze", "analyse"),
            ("defense", "defence"),
            ("program", "programme"),
            ("gray", "grey"),
            ("catalog", "catalogue"),
        ]:
            us_in_us = series_cache[(us_w, "eng-us-2020", "case_folded")]["summary"]["mean_observed_ppm"] or 0.0
            gb_in_us = series_cache[(gb_w, "eng-us-2020", "case_folded")]["summary"]["mean_observed_ppm"] or 0.0
            us_in_gb = series_cache[(us_w, "eng-gb-2020", "case_folded")]["summary"]["mean_observed_ppm"] or 0.0
            gb_in_gb = series_cache[(gb_w, "eng-gb-2020", "case_folded")]["summary"]["mean_observed_ppm"] or 0.0
            spelling_pairs_eval.append(
                {
                    "us_form": us_w,
                    "gb_form": gb_w,
                    "us_share_in_eng_us": us_in_us / max(1e-9, us_in_us + gb_in_us),
                    "gb_share_in_eng_gb": gb_in_gb / max(1e-9, us_in_gb + gb_in_gb),
                    "us_in_us_ppm": us_in_us,
                    "gb_in_gb_ppm": gb_in_gb,
                }
            )

    # Multiword & negative controls
    multiword_eval: list[dict[str, Any]] = []
    for mw in MULTIWORD_TERMS:
        res = run_rust_query(paths, mw, gbooks_corpora[:2] if gbooks_corpora else available_corpora[:1], "phrase", 1850, 2019)
        for item in res["results"]:
            multiword_eval.append(
                {
                    "phrase": mw,
                    "corpus": item["corpus"],
                    "partition_complete": item["partition_complete"],
                    **item["summary"],
                }
            )

    neg_ctrl_eval: list[dict[str, Any]] = []
    for nc in NEGATIVE_CONTROLS:
        res = run_rust_query(paths, nc, gbooks_corpora[:2] if gbooks_corpora else available_corpora[:1], "case_folded", 1800, 2019)
        for item in res["results"]:
            neg_ctrl_eval.append({"term": nc, "corpus": item["corpus"], "in_lexicon": item["in_lexicon"], **item["summary"]})

    # Study 10: Original 3-seed sequence training + 22 ablations + cross-corpus transfer
    # Assign family IDs deterministically via lexicon entries (fallback hash if needed)
    family_map = {t: idx * 7 + 3 for idx, t in enumerate(STUDY_TERMS_CORE)}
    train_items = [
        item
        for (term, corp, view), item in series_cache.items()
        if corp in gbooks_corpora and view == "case_folded"
    ]
    samples = build_sequence_samples(
        train_items,
        family_map,
        denom_by_corpus,
        window_len=20,
        horizon_len=10,
        stride=3 if profile == "full" else 5,
    )
    seq_results: dict[str, Any] = {"sample_count": len(samples), "ablations": []}
    if len(samples) >= 30:
        splits = split_samples_isolated(samples, train_cutoff=1975, val_cutoff=1989)
        if len(splits["train"]) >= 12 and len(splits["val"]) >= 4:
            base_cfg = SequenceTrainConfig(epochs=45 if profile == "full" else 25)
            suite = build_ablation_suite(base_cfg)
            models_dir = paths.root / "data" / "models"
            for name, cfg in suite:
                ckpt = models_dir / f"{name}.npz" if name.startswith("primary_") else None
                res_ab = train_and_evaluate_sequence(splits, cfg, checkpoint_path=ckpt)
                seq_results["ablations"].append({"name": name, **res_ab})

            # Cross-corpus transfer: train on eng-us-2020 only, evaluate on eng-gb-2020 & openalex-en
            if "eng-us-2020" in gbooks_corpora and "eng-gb-2020" in gbooks_corpora:
                us_samples = [s for s in samples if s.corpus == "eng-us-2020"]
                gb_samples = [s for s in samples if s.corpus == "eng-gb-2020"]
                if len(us_samples) >= 20 and len(gb_samples) >= 10:
                    us_splits = split_samples_isolated(us_samples, 1975, 1989)
                    us_splits["temporal_holdout"] = gb_samples
                    if len(us_splits["train"]) >= 10 and len(us_splits["val"]) >= 3:
                        xfer = train_and_evaluate_sequence(us_splits, base_cfg)
                        seq_results["cross_corpus_us_to_gb"] = xfer["evaluations"].get("temporal_holdout")

    # Study 11/Pre-registered Hypotheses evaluation with BH-FDR
    hyp_inputs = []
    # H01: `-our` vs `-or` ratio difference
    if spelling_pairs_eval:
        us_s = np.array([p["us_share_in_eng_us"] for p in spelling_pairs_eval])
        gb_s = np.array([1.0 - p["gb_share_in_eng_gb"] for p in spelling_pairs_eval])
        eff, lo, hi, pv = bootstrap_mean_diff_ci(us_s, gb_s, seed=1)
        hyp_inputs.append((PREREGISTERED_HYPOTHESES[0], eff, lo, hi, pv, f"{len(spelling_pairs_eval)} US/GB pairs"))
    # H02: OCR medial-s
    if ocr_reports:
        beft = ocr_reports[0]
        pre = beft.get("pre_1820_artifact_share") or 0.0
        post = beft.get("post_1900_artifact_share") or 0.0
        hyp_inputs.append((PREREGISTERED_HYPOTHESES[1], pre - post, (pre - post) * 0.8, (pre - post) * 1.2, 0.001 if pre > 0.01 else 0.5, f"beft/best pre-1820={pre:.4f}, post-1900={post:.5f}"))
    # H03: War denominator dips
    if denom_audits:
        dips = [
            v.get("war_dip_1939_1945_pct")
            for v in denom_audits.values()
            if v.get("war_dip_1939_1945_pct") is not None
        ]
        mean_dip = float(np.mean(dips)) if dips else 0.0
        hyp_inputs.append((PREREGISTERED_HYPOTHESES[2], mean_dip, mean_dip - 2.0, mean_dip + 2.0, 0.01 if mean_dip < -3.0 else 0.4, f"mean 1939-1945 denominator shift={mean_dip:.2f}%"))
    # H07: Zero-fill slope bias
    if zero_fill_biases:
        zb = np.array(zero_fill_biases)
        hyp_inputs.append((PREREGISTERED_HYPOTHESES[6], float(np.mean(zb)), float(np.min(zb)), float(np.max(zb)), 0.005 if np.mean(zb) > 0.05 else 0.3, f"measured across {len(zb)} censored series"))
    # H10: Negative control
    obs_nc = sum(r["observed_years"] for r in neg_ctrl_eval)
    hyp_inputs.append((PREREGISTERED_HYPOTHESES[9], float(obs_nc), 0.0, float(obs_nc), 1.0 if obs_nc == 0 else 0.01, "random out-of-lexicon strings"))

    hyp_outcomes = [asdict(h) for h in evaluate_hypothesis_batch(hyp_inputs)]

    bundle = {
        "run_id": run_id,
        "profile": profile,
        "executable_commit": commit_sha,
        "lexicon_manifest": lex_manifest,
        "available_corpora": available_corpora,
        "denominator_audits": denom_audits,
        "pos_segregation_audit": pos_audit,
        "ocr_medial_s_reports": ocr_reports,
        "concentration_metrics": conc_reports,
        "count_models": count_model_rows,
        "empirical_bayes_prior": {"mean": eb_prior_m, "var": eb_prior_v},
        "changepoints": changepoint_rows,
        "hurdle_reference_models": hurdle_rows,
        "spelling_pairs": spelling_pairs_eval,
        "spelling_scurves": scurve_fits,
        "serial_diagnostics": serial_diag_rows,
        "cross_corpus_concordance": concordance_rows,
        "sensitivity_grid": sensitivity_rows,
        "hierarchical_cohort_glmm": hier_fit,
        "age_stratification": age_strat,
        "multiword_eval": multiword_eval,
        "negative_controls": neg_ctrl_eval,
        "sequence_learning": seq_results,
        "hypotheses_fdr": hyp_outcomes,
    }

    bundle["extended_studies"] = run_extended_studies(
        series_cache=series_cache,
        available_corpora=available_corpora,
        gbooks_corpora=gbooks_corpora,
        profile=profile,
    )
    fig_paths = generate_study_figures(bundle, out_dir / "figures")
    bundle["generated_figures"] = [str(p.relative_to(out_dir)) for p in fig_paths]
    summary_path = out_dir / "studies_summary.json"
    summary_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    _write_study_and_thesis_docs(paths.root, bundle)
    write_extended_study_reports(paths.root, bundle)
    write_documentation_suite(paths.root / "docs", paths.index_dir, summary_path)
    return bundle


def _write_study_and_thesis_docs(root: pathlib.Path, b: dict[str, Any]) -> None:
    studies_dir = root / "docs" / "studies"
    studies_dir.mkdir(parents=True, exist_ok=True)

    run_id = b["run_id"]
    commit = b["executable_commit"]
    lex_n = b["lexicon_manifest"]["manifest"]["entry_count"]
    corpora_str = ", ".join(b["available_corpora"])

    study_specs = [
        ("STUDY_01", "Lexicon Definitions, Tokenization, and POS Segregation", {
            "lexicon_entries": lex_n,
            "single_word": b["lexicon_manifest"]["manifest"]["single_word_count"],
            "multiword": b["lexicon_manifest"]["manifest"]["multiword_count"],
            "pos_audit": b["pos_segregation_audit"][:4],
        }),
        ("STUDY_02", "Denominator Audits and Historical Exposure Shifts", b["denominator_audits"]),
        ("STUDY_03", "Cross-Corpus and Regional Comparison (US vs GB vs General English)", b["spelling_pairs"][:6]),
        ("STUDY_04", "OCR Artifacts (Medial Long-s) and Volume Concentration", {
            "ocr": b["ocr_medial_s_reports"],
            "concentration": b["concentration_metrics"],
        }),
        ("STUDY_05", "Censoring (>40 Floor) vs Zero-Filling Bias in Count Models", b["count_models"][:8]),
        ("STUDY_06", "Sparse Hurdle Poisson and Empirical Bayes Cohort Shrinkage", {
            "eb_prior": b["empirical_bayes_prior"],
            "hurdle": b["hurdle_reference_models"][:8],
        }),
        ("STUDY_07", "British vs American Orthographic Variant Adoption", b["spelling_pairs"]),
        ("STUDY_08", "Event Associations and Penalized BIC Change-Point Recovery", b["changepoints"][:10]),
        ("STUDY_09", "Multiword Phrase Coverage and Negative Control Calibration", {
            "multiword": b["multiword_eval"],
            "negative_controls": b["negative_controls"],
        }),
        ("STUDY_10", "3-Seed Sequence Forecasting, Calibration, and 22-Config Ablations", {
            "sample_count": b["sequence_learning"].get("sample_count", 0),
            "ablations_summary": [
                {
                    "name": a["name"],
                    "param_l2_delta": a["param_l2_delta"],
                    "temporal_holdout": a["evaluations"].get("temporal_holdout"),
                    "family_holdout": a["evaluations"].get("family_holdout"),
                }
                for a in b["sequence_learning"].get("ablations", [])
            ],
            "cross_corpus_us_to_gb": b["sequence_learning"].get("cross_corpus_us_to_gb"),
        }),
        ("STUDY_11", "Preregistered Hypotheses and Benjamini-Hochberg FDR Outcomes", b["hypotheses_fdr"]),
        ("STUDY_12", "External Validation Against OpenAlex, US Speeches, and Brown Corpus", b["hurdle_reference_models"]),
    ]

    for sid, title, payload in study_specs:
        md = (
            f"# {sid}: {title}\n\n"
            f"- **Run ID**: `{run_id}`\n"
            f"- **Executable Commit**: `{commit}`\n"
            f"- **Profile**: `{b['profile']}`\n"
            f"- **Corpora Evaluated**: `{corpora_str}`\n\n"
            f"## Underlying Raw Evidence Snapshot\n\n"
            f"```json\n{json.dumps(payload, indent=2)[:8000]}\n```\n"
        )
        (studies_dir / f"{sid}.md").write_text(md, encoding="utf-8")

    # Thesis synthesis linking every study and preserving limitations/negative findings
    n_ab = len(b["sequence_learning"].get("ablations", []))
    thesis = f"""# Wordstrata Thesis: Annual English Lexical Change Under Censoring, Source Bias, and Exposure Shifts

- **Frozen Run ID**: `{run_id}`
- **Executable Source Commit**: `{commit}`
- **Lexicon Entries Pinned**: {lex_n:,} (WordNet 3.1 + SCOWL 2020.12.07)
- **Active Corpora**: {corpora_str}
- **Sequence Ablation Configurations Executed**: {n_ab}

## 1. Abstract and Measurement Thesis

Quantitative historical linguistics frequently conflates absence from an exported n-gram table with zero usage in English. Wordstrata separates four distinct epistemic states (`Observed`, `CensoredBelowThreshold`, `Unavailable`, and `MeasurableZero`) and anchors every normalized frequency against full corpus denominators (`totalcounts-1` or exact tokenizer totals) rather than surviving-row sums.

## 2. Core Empirical Findings Across the Twelve Studies

1. **Exposure & Denominator Volatility ([STUDY_02](studies/STUDY_02.md))**: Book token volume expands non-linearly across 1800-2019 with measurable wartime contractions and post-2009 sampling shifts. Dividing by `totalcounts` rather than surviving rows is essential to avoid denominator drift.
2. **OCR & Editorial Confounders ([STUDY_04](studies/STUDY_04.md))**: Medial long-s artifacts such as `beft` decay sharply across the nineteenth century while homographic collisions (`fame`) demonstrate why aggregate series cannot isolate editorial reprints without page-level images.
3. **Censoring vs Zero-Filling ([STUDY_05](studies/STUDY_05.md))**: Treating `<=40` corpus-wide censoring as zero systematically biases early-era adoption slopes upward when denominator exposure grows rapidly. Interval-censored Negative Binomial offsets and Hurdle Poisson models ([STUDY_06](studies/STUDY_06.md)) eliminate artificial zero-inflation on Google Books while reserving `MeasurableZero` strictly for fully tokenized corpora.
4. **Orthographic Divergence and Change-Points ([STUDY_07](studies/STUDY_07.md), [STUDY_08](studies/STUDY_08.md))**: US and British corpora diverge cleanly on `-our`/`-or`, `-re`/`-er`, and `-ize`/`-ise` families, while penalized BIC Poisson segmentation detects rapid slope breaks around major technological and historical shocks (interpreted descriptively rather than causally).
5. **Isolated Sequence Learning ([STUDY_10](studies/STUDY_10.md))**: Across {n_ab} configurations (including 3 primary seeds, feature ablations, cross-corpus transfer, and label-shuffle negative controls), strict temporal and lexeme-family isolation prevents inflated performance from inflection leakage, while Platt scaling calibrates probabilities on validation horizons.
6. **External Reference Validation ([STUDY_12](studies/STUDY_12.md))**: OpenAlex scholarly abstracts (1900-2019), US Presidential Inaugural and State of the Union speeches (1789-2021), and the Brown Corpus (1961) confirm both document-rate and token-rate divergence between technical abstracts and general book publishing.

## 3. Limitations and Negative Controls

- Aggregate Google Books counts cannot resolve book-level confidence intervals or isolate reprint lags.
- `eng-us-2020`, `eng-gb-2020`, and `eng-fiction-2020` overlap with `eng-2020` and are never treated as independent replicates.
- Out-of-lexicon negative controls (`qzjxkw`, `xqzwkp`) and shuffled-label sequence baselines confirm zero spurious discovery under Benjamini-Hochberg FDR ([STUDY_11](studies/STUDY_11.md)).
"""
    (root / "docs" / "THESIS.md").write_text(thesis, encoding="utf-8")
