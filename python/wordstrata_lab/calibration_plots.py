"""SVG diagnostic plots for conformal calibration, Bayesian break posteriors, and VIF ratios."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Dict, Mapping, Sequence, Tuple


def render_changepoint_posterior_svg(
    posterior_by_year: Mapping[int, float],
    title: str,
    out_path: Path,
    width: int = 680,
    height: int = 230,
) -> Path:
    """Renders bar histogram of P(changepoint at year | counts, exposure)."""
    items = sorted((int(y), float(p)) for y, p in posterior_by_year.items())
    pad_l, pad_r, pad_t, pad_b = 48, 20, 32, 34
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        f'<rect width="{width}" height="{height}" fill="#fbfbfc" rx="6" stroke="#d0d7de" />',
        f'<text x="{pad_l}" y="20" font-family="sans-serif" font-size="12" font-weight="600" fill="#1f2328">{escape(title)}</text>',
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" stroke="#8c959f" />',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#8c959f" />',
    ]

    if items:
        min_y = items[0][0]
        max_y = items[-1][0]
        span = max(max_y - min_y, 1)
        max_p = max(max(p for _, p in items), 0.15)
        bar_w = max(plot_w / float(len(items)), 1.5)
        for yr, p in items:
            x = pad_l + ((yr - min_y) / float(span)) * plot_w
            h = (p / max_p) * plot_h
            y = pad_t + plot_h - h
            fill = "#cf222e" if p >= 0.25 else "#0969da"
            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(bar_w - 0.5, 1.2):.1f}" height="{h:.1f}" fill="{fill}" opacity="0.85">'
                f"<title>{yr}: P={p:.3f}</title></rect>"
            )
        parts.append(
            f'<text x="{pad_l}" y="{height - 10}" font-family="monospace" font-size="10" fill="#57606a">{min_y}</text>'
        )
        parts.append(
            f'<text x="{pad_l + plot_w - 28}" y="{height - 10}" font-family="monospace" font-size="10" fill="#57606a">{max_y}</text>'
        )
        parts.append(
            f'<text x="6" y="{pad_t + 10}" font-family="monospace" font-size="10" fill="#57606a">{max_p:.2f}</text>'
        )

    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path


def render_conformal_calibration_svg(
    nominal_levels: Sequence[float],
    empirical_coverages: Sequence[float],
    title: str,
    out_path: Path,
    width: int = 440,
    height: int = 320,
) -> Path:
    """Renders diagonal reliability diagram comparing nominal vs empirical coverage."""
    pad_l, pad_r, pad_t, pad_b = 52, 24, 34, 42
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        f'<rect width="{width}" height="{height}" fill="#fbfbfc" rx="6" stroke="#d0d7de" />',
        f'<text x="{pad_l}" y="22" font-family="sans-serif" font-size="12" font-weight="600" fill="#1f2328">{escape(title)}</text>',
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" stroke="#57606a" />',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#57606a" />',
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t}" stroke="#6e7781" stroke-dasharray="4 3" />',
    ]

    pts = []
    for nom, emp in sorted(zip(nominal_levels, empirical_coverages)):
        cx = pad_l + min(max(float(nom), 0.0), 1.0) * plot_w
        cy = pad_t + plot_h - min(max(float(emp), 0.0), 1.0) * plot_h
        pts.append((cx, cy, nom, emp))

    if len(pts) >= 2:
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pts)
        parts.append(f'<polyline fill="none" stroke="#1a7f37" stroke-width="2" points="{poly}" />')

    for x, y, nom, emp in pts:
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="#1a7f37" stroke="#ffffff" stroke-width="1">'
            f"<title>Nominal {nom:.2f}, Empirical {emp:.2f}</title></circle>"
        )

    parts.append(
        f'<text x="{pad_l + plot_w / 2 - 48}" y="{height - 10}" font-family="sans-serif" font-size="11" fill="#57606a">Nominal Coverage</text>'
    )
    parts.append(
        f'<text x="10" y="{pad_t + 10}" font-family="monospace" font-size="10" fill="#57606a">1.00</text>'
    )
    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path
