"""Automated SVG figure generator rendering publication-grade figures directly
from frozen `studies_summary.json` evidence and raw Rust exports."""

from __future__ import annotations

import html
import json
import pathlib
from typing import Any


def generate_study_figures(bundle: dict[str, Any], out_dir: pathlib.Path) -> list[pathlib.Path]:
    """Generates data-bound SVG figures inside `out_dir` from frozen study JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[pathlib.Path] = []

    # Figure 1: Spelling divergence bar comparison (`us_share_in_eng_us` vs `gb_share_in_eng_gb`)
    pairs = bundle.get("spelling_pairs", [])
    if pairs:
        p1 = out_dir / "fig_01_spelling_divergence.svg"
        p1.write_text(_render_spelling_svg(pairs[:10], bundle["run_id"]), encoding="utf-8")
        generated.append(p1)

    # Figure 2: OCR medial-s confusion decay (`beft`/`best`, etc.)
    ocr = bundle.get("ocr_medial_s_reports", [])
    if ocr:
        p2 = out_dir / "fig_02_ocr_medial_s.svg"
        p2.write_text(_render_ocr_svg(ocr, bundle["run_id"]), encoding="utf-8")
        generated.append(p2)

    # Figure 3: Censored NB2 vs Zero-filled slope comparison
    cmodels = bundle.get("count_models", [])
    if cmodels:
        p3 = out_dir / "fig_03_censored_vs_zerofill.svg"
        p3.write_text(_render_censoring_bias_svg(cmodels[:10], bundle["run_id"]), encoding="utf-8")
        generated.append(p3)

    # Figure 4: Sequence model ablation leaderboard (3-seed + ablations + null shuffle)
    ablations = bundle.get("sequence_learning", {}).get("ablations", [])
    if ablations:
        p4 = out_dir / "fig_04_sequence_ablations.svg"
        p4.write_text(_render_ablation_svg(ablations, bundle["run_id"]), encoding="utf-8")
        generated.append(p4)

    return generated


def _render_spelling_svg(pairs: list[dict[str, Any]], run_id: str) -> str:
    w, h = 760, 40 + len(pairs) * 34 + 50
    rows = []
    for i, p in enumerate(pairs):
        y = 48 + i * 34
        us_pct = float(p.get("us_share_in_eng_us", 0.0)) * 100.0
        gb_pct = float(p.get("gb_share_in_eng_gb", 0.0)) * 100.0
        label = html.escape(f"{p['us_form']} / {p['gb_form']}")
        rows.append(
            f'<text x="16" y="{y + 14}" font-size="12" fill="#0f172a">{label}</text>'
            f'<rect x="190" y="{y}" width="{us_pct * 2.3:.1f}" height="11" fill="#1b4d7e" rx="2"/>'
            f'<text x="{196 + us_pct * 2.3:.1f}" y="{y + 10}" font-size="10" fill="#1b4d7e">US {us_pct:.1f}%</text>'
            f'<rect x="190" y="{y + 13}" width="{gb_pct * 2.3:.1f}" height="11" fill="#c2410c" rx="2"/>'
            f'<text x="{196 + gb_pct * 2.3:.1f}" y="{y + 23}" font-size="10" fill="#c2410c">GB {gb_pct:.1f}%</text>'
        )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
        f'<rect width="100%" height="100%" fill="#ffffff"/>'
        f'<text x="16" y="24" font-size="14" font-weight="bold" fill="#0f172a">US vs GB Variant Share by Corpus (run={html.escape(run_id)})</text>'
        + "".join(rows)
        + "</svg>"
    )


def _render_ocr_svg(ocr: list[dict[str, Any]], run_id: str) -> str:
    w, h = 700, 70 + len(ocr) * 44
    rows = []
    for i, o in enumerate(ocr):
        y = 50 + i * 44
        pre = (o.get("pre_1820_artifact_share") or 0.0) * 100.0
        mid = (o.get("mid_1850_artifact_share") or 0.0) * 100.0
        post = (o.get("post_1900_artifact_share") or 0.0) * 100.0
        lbl = html.escape(f"{o['artifact_term']} / {o['clean_term']}")
        rows.append(
            f'<text x="16" y="{y + 16}" font-size="12" fill="#0f172a">{lbl}</text>'
            f'<rect x="160" y="{y}" width="{min(460.0, pre * 6.0):.1f}" height="14" fill="#b91c1c" rx="2"/>'
            f'<text x="166" y="{y + 30}" font-size="10" fill="#475569">pre-1820: {pre:.2f}% | 1840-70: {mid:.3f}% | post-1900: {post:.4f}%</text>'
        )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
        f'<rect width="100%" height="100%" fill="#ffffff"/>'
        f'<text x="16" y="24" font-size="14" font-weight="bold" fill="#0f172a">Medial Long-s OCR Share Decay (run={html.escape(run_id)})</text>'
        + "".join(rows)
        + "</svg>"
    )


def _render_censoring_bias_svg(cmodels: list[dict[str, Any]], run_id: str) -> str:
    w, h = 760, 60 + len(cmodels) * 32
    rows = []
    max_abs = max([abs(float(r["slope_per_decade"])) for r in cmodels] + [abs(float(r["naive_zerofill_slope"])) for r in cmodels] + [0.5])
    cx = 420.0
    scale = 200.0 / max_abs
    for i, r in enumerate(cmodels):
        y = 44 + i * 32
        s_nb = float(r["slope_per_decade"])
        s_zv = float(r["naive_zerofill_slope"])
        lbl = html.escape(f"{r['term']} ({r['corpus']})")
        x_nb = cx + min(0.0, s_nb) * scale
        w_nb = abs(s_nb) * scale
        x_zv = cx + min(0.0, s_zv) * scale
        w_zv = abs(s_zv) * scale
        rows.append(
            f'<text x="12" y="{y + 14}" font-size="11" fill="#0f172a">{lbl}</text>'
            f'<rect x="{x_nb:.1f}" y="{y}" width="{max(1.5, w_nb):.1f}" height="10" fill="#15803d"/>'
            f'<rect x="{x_zv:.1f}" y="{y + 12}" width="{max(1.5, w_zv):.1f}" height="10" fill="#d97706"/>'
        )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
        f'<rect width="100%" height="100%" fill="#ffffff"/>'
        f'<text x="12" y="24" font-size="14" font-weight="bold" fill="#0f172a">NB2 Censored Slope (green) vs Zero-Filled (amber) (run={html.escape(run_id)})</text>'
        f'<line x1="{cx}" y1="36" x2="{cx}" y2="{h - 10}" stroke="#94a3b8"/>'
        + "".join(rows)
        + "</svg>"
    )


def _render_ablation_svg(ablations: list[dict[str, Any]], run_id: str) -> str:
    shown = ablations[:16]
    w, h = 760, 60 + len(shown) * 26
    rows = []
    for i, ab in enumerate(shown):
        y = 44 + i * 26
        th = ab.get("evaluations", {}).get("temporal_holdout", {})
        auroc = float(th.get("auroc", 0.5))
        fill = "#b91c1c" if ab["name"].startswith("null_") else "#1b4d7e"
        rows.append(
            f'<text x="12" y="{y + 13}" font-size="11" fill="#0f172a">{html.escape(ab["name"])}</text>'
            f'<rect x="240" y="{y + 2}" width="{auroc * 420.0:.1f}" height="14" fill="{fill}" rx="2"/>'
            f'<text x="{246 + auroc * 420.0:.1f}" y="{y + 13}" font-size="10" fill="#0f172a">{auroc:.3f}</text>'
        )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
        f'<rect width="100%" height="100%" fill="#ffffff"/>'
        f'<text x="12" y="24" font-size="14" font-weight="bold" fill="#0f172a">Sequence Temporal Holdout AUROC by Ablation (run={html.escape(run_id)})</text>'
        f'<line x1="450" y1="36" x2="450" y2="{h - 10}" stroke="#94a3b8" stroke-dasharray="3 3"/>'
        + "".join(rows)
        + "</svg>"
    )
