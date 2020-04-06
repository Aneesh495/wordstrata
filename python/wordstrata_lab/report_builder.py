"""Publication-grade study & thesis report builder synthesizing Study 01-15 tables,
negative control matrices, and claim provenance summaries."""

from __future__ import annotations

import json
import pathlib
from typing import Any


def _format_num(val: Any, digits: int = 4) -> str:
    if val is None:
        return "NA"
    if isinstance(val, (int, float)):
        return f"{val:.{digits}g}"
    return str(val)


def write_extended_study_reports(root: pathlib.Path, bundle: dict[str, Any]) -> list[pathlib.Path]:
    """Writes STUDY_13..STUDY_15 and updates docs/THESIS.md with full empirical synthesis."""
    studies_dir = root / "docs" / "studies"
    studies_dir.mkdir(parents=True, exist_ok=True)
    ext = bundle.get("extended_studies", {})
    written: list[pathlib.Path] = []

    lex_man = bundle.get("lexicon_manifest", {})
    lex_inner = lex_man.get("manifest", {}) if isinstance(lex_man.get("manifest"), dict) else lex_man
    lex_sha = (
        lex_inner.get("lexicon_sha256")
        or lex_man.get("lexicon_sha256")
        or lex_man.get("wordnet_sha256", "")
    )

    specs = [
        (
            "STUDY_13",
            "Cross-Regional Structural VAR, Impulse Responses, and Granger Spillovers",
            {
                "var_spillover": ext.get("var_spillover", {}),
                "granger_network": ext.get("granger_network", {}),
            },
        ),
        (
            "STUDY_14",
            "Mixture-Cure Lexicon Survival Durability and Morphological Productivity",
            {
                "mixture_cure_survival": ext.get("mixture_cure_survival", {}),
                "morphological_productivity": ext.get("morphological_productivity", {}),
                "extreme_value_tails": ext.get("extreme_value_tails", []),
            },
        ),
        (
            "STUDY_15",
            "Kalman State-Space Trends, Synthetic Controls, and Interrupted Time Series",
            {
                "state_space_trends": ext.get("state_space_trends", []),
                "synthetic_control_internet": ext.get("synthetic_control_internet", {}),
                "interrupted_time_series_1990": ext.get("interrupted_time_series_1990", []),
                "block_bootstrap_means": ext.get("block_bootstrap_means", []),
                "functional_pca": ext.get("functional_pca", {}),
            },
        ),
    ]

    for sid, title, payload in specs:
        p = studies_dir / f"{sid}.md"
        p.write_text(
            f"# {sid}: {title}\n\n"
            f"- Run ID: `{bundle.get('run_id', 'unknown')}`\n"
            f"- Profile: `{bundle.get('profile', 'unknown')}`\n"
            f"- Lexicon Hash: `{lex_sha}`\n\n"
            f"## Quantitative Results\n\n```json\n{json.dumps(payload, indent=2)}\n```\n",
            encoding="utf-8",
        )
        written.append(p)

    hyp_rows = bundle.get("hypotheses_fdr", [])
    ablations = bundle.get("sequence_learning", {}).get("ablations", [])
    ssm_list = ext.get("state_space_trends", [])
    cure = (ext.get("mixture_cure_survival") or {}).get("cure_fit") or {}

    thesis_lines = [
        "# Wordstrata Diachronic Corpus Thesis",
        "",
        f"- **Run ID**: `{bundle.get('run_id', '')}` | **Profile**: `{bundle.get('profile', '')}` | **Commit**: `{bundle.get('executable_commit', '')}`",
        f"- **Lexicon**: `{lex_inner.get('entry_count', 0):,}` curated entries (`SHA-256 {lex_sha[:12]}`)",
        f"- **Indexed Corpora**: `{', '.join(bundle.get('available_corpora', []))}`",
        "",
        "## Executive Methodological Principle",
        "",
        "Historical n-gram repositories expose four fundamentally distinct states (`Observed`, `CensoredBelowThreshold` <= 40 matches, `Unavailable`, and `MeasurableZero` in raw open corpora). All econometric estimators in Wordstrata preserve this four-state distinction: censored years enter as bounded interval likelihood constraints `P(Y_t <= 40)` rather than false zeros, and overlapping Google Books scopes (`eng-2020` vs `eng-us-2020` / `eng-gb-2020`) are strictly isolated.",
        "",
        "## Pre-Registered Hypotheses & Multiplicity Control (BH-FDR)",
        "",
        "| ID | Hypothesis | Effect | 95% CI | Raw p | BH q-value | Decision |",
        "| --- | --- | ---: | --- | ---: | ---: | --- |",
    ]
    for h in hyp_rows:
        hid = h.get("hypothesis_id") or h.get("hid") or "H?"
        stmt = h.get("statement") or h.get("title") or h.get("description") or ""
        ci_lo = h.get("ci95_low") if h.get("ci95_low") is not None else h.get("ci_low")
        ci_hi = h.get("ci95_high") if h.get("ci95_high") is not None else h.get("ci_high")
        raw_p = h.get("raw_p_value") if h.get("raw_p_value") is not None else h.get("p_value_raw")
        q_val = h.get("bh_q_value") if h.get("bh_q_value") is not None else h.get("p_value_fdr")
        rej = bool(
            h.get("rejected_bh_05")
            or h.get("rejected_fdr_05")
            or h.get("statistically_significant_fdr")
        )
        thesis_lines.append(
            f"| `{hid}` | {stmt} | "
            f"{_format_num(h.get('effect_size'))} | [{_format_num(ci_lo)}, {_format_num(ci_hi)}] | "
            f"{_format_num(raw_p)} | {_format_num(q_val)} | "
            f"{'Confirmed (FDR<0.05)' if rej else 'Null / Retained'} |"
        )

    if ssm_list:
        thesis_lines.extend(
            [
                "",
                "## State-Space Kalman-RTS Latent Trajectories (Study 15)",
                "",
                "| Term | Corpus | Observed Yrs | LogLik | Final Smoothed PPM | Slope (PPM/yr) |",
                "| --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in ssm_list:
            thesis_lines.append(
                f"| `{row['term']}` | `{row['corpus']}` | {row['observed_years']} | {row['log_likelihood']} | {row['final_smoothed_ppm']} | {row['final_slope_ppm_per_yr']} |"
            )

    if cure:
        thesis_lines.extend(
            [
                "",
                "## Mixture-Cure Durability Estimates (Study 14)",
                "",
                f"- Long-run cured / institutionalized lexicon fraction `pi`: `{cure.get('cured_fraction')}` across `{cure.get('n_subjects')}` tracked forms.",
                f"- Susceptible transient form half-life: `{cure.get('median_susceptible_half_life')} years` (Weibull shape `k = {cure.get('weibull_shape_k')}`).",
            ]
        )

    if ablations:
        thesis_lines.extend(
            [
                "",
                "## Sequence Forecasting & Ablation Benchmarks (Study 10)",
                "",
                "| Configuration | Temporal AUROC | Temporal AUPRC | Calibrated ECE | Delta Log-Rate RMSE |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for ab in ablations[:15]:
            ev = ab.get("evaluations", {}).get("temporal_holdout", {})
            thesis_lines.append(
                f"| `{ab.get('name')}` | {_format_num(ev.get('auroc'))} | {_format_num(ev.get('auprc'))} | {_format_num(ev.get('ece_calibrated'))} | {_format_num(ev.get('rmse_delta_log'))} |"
            )

    thesis_lines.extend(
        [
            "",
            "## Reproducibility & Semantic Verification",
            "",
            "1. Exhaustive `.wsi` / `.wsp` binary partition audit verifies lexicographic key ordering and CRC32 integrity across all indexed corpora.",
            "2. Automated `verifier.py` enforces 6 runtime semantic negative controls (`overlaps`, `censoring zero-fill`, `POS mixing`, `temporal leakage`, `denominator mismatch`, `synthetic FDR inflation`).",
            "3. Complete provenance links to `docs/DATA_CARDS.md`, `docs/FINDINGS.md`, `docs/CLAIM_EVIDENCE.md`, `docs/LIMITATIONS.md`, and `docs/studies/STUDY_01.md` through `STUDY_15.md`.",
            "",
        ]
    )

    thesis_path = root / "docs" / "THESIS.md"
    thesis_path.write_text("\n".join(thesis_lines), encoding="utf-8")
    written.append(thesis_path)
    return written
