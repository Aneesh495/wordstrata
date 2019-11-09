"""Automated artifact-backed generator for DATA_CARDS, FINDINGS, LIMITATIONS, and claim provenance."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def generate_data_cards_md(corpora_metadata: List[Dict[str, Any]], lexicon_manifest: Dict[str, Any]) -> str:
    """Formats corpus manifests and lexicon integrity metadata into `docs/DATA_CARDS.md`."""
    lines: List[str] = [
        "# Wordstrata Data Cards",
        "",
        "## Lexicon Artifact",
        f"- Binary artifact: `data/index/lexicon.wslx`",
        f"- Entries indexed: `{int(lexicon_manifest['entry_count']):,}`" if isinstance(lexicon_manifest.get("entry_count"), int) else f"- Entries indexed: `{lexicon_manifest.get('entry_count', 'unknown')}`",
        f"- Lexeme families: `{int(lexicon_manifest['family_count']):,}`" if isinstance(lexicon_manifest.get("family_count"), int) else f"- Lexeme families: `{lexicon_manifest.get('family_count', 'unknown')}`",
        f"- US/GB spelling pairs: `{lexicon_manifest.get('variant_pair_count', 'unknown')}`",
        f"- SHA-256: `{lexicon_manifest.get('lexicon_sha256', 'unknown')}`",
        "",
        "## Partitioned Historical and Reference Corpora",
        "| Corpus ID | Version | License | Years | Distinct Series | Observations | Partitions Complete |",
        "| --- | --- | --- | --- | ---: | ---: | --- |",
    ]
    for meta in sorted(corpora_metadata, key=lambda r: str(r.get("corpus_id", ""))):
        cid = meta.get("corpus_id", "")
        ver = meta.get("persistent_version", "")
        lic = meta.get("license", "")
        yr = f"{meta.get('min_year', '')}-{meta.get('max_year', '')}"
        ds = int(meta.get("total_distinct_series", 0))
        obs = int(meta.get("total_observations", 0))
        p_comp = meta.get("order_partition_complete", {})
        p_str = ", ".join(f"{k}-gram:{'full' if v else 'partial'}" for k, v in sorted(p_comp.items()))
        lines.append(f"| `{cid}` | `{ver}` | `{lic}` | {yr} | {ds:,} | {obs:,} | {p_str} |")
    lines.append("")
    return "\n".join(lines)


def generate_findings_and_claims(bundle: Dict[str, Any]) -> tuple[str, str]:
    """Formats verified study bundle metrics into `docs/FINDINGS.md` and `docs/CLAIM_EVIDENCE.md`."""
    studies = bundle.get("studies", [])
    hypotheses = bundle.get("preregistered_hypotheses", [])
    f_lines = [
        "# Verified Empirical Findings Summary",
        "",
        f"- Build profile: `{bundle.get('profile', 'unknown')}`",
        f"- Target lexicon hash: `{bundle.get('lexicon_sha256', '')}`",
        "",
        "## Study Outcomes",
        "| Study ID | Title | Primary Outcome Metric | Value |",
        "| --- | --- | --- | ---: |",
    ]
    c_lines = [
        "# Claim-to-Evidence Provenance Registry",
        "",
        "| Claim ID | Hypothesis / Statement | Statistical Test | q-value / Metric | Decision | Artifact Backing |",
        "| --- | --- | --- | ---: | --- | --- |",
    ]

    for s in studies:
        sid = str(s.get("study_id", ""))
        title = str(s.get("title", ""))
        metric_name = str(s.get("primary_metric_name", "effect_size"))
        metric_val = s.get("primary_metric_value", 0.0)
        f_lines.append(f"| `{sid}` | {title} | `{metric_name}` | `{metric_val}` |")

    for idx, h in enumerate(hypotheses, start=1):
        hid = str(h.get("hypothesis_id", f"H{idx:02d}"))
        desc = str(h.get("description", ""))
        test = str(h.get("test_name", "NB2-offset"))
        q_val = h.get("fdr_q_value", h.get("p_value", 1.0))
        dec = "Confirmed (FDR<0.05)" if h.get("rejected_fdr_05") else "Null / Retained"
        c_lines.append(
            f"| `CLM-{idx:02d}` | {desc} | `{test}` | `{float(q_val):.4g}` | {dec} | `studies_bundle.json#{hid}` |"
        )

    f_lines.append("")
    c_lines.append("")
    return "\n".join(f_lines), "\n".join(c_lines)


def generate_limitations_md() -> str:
    """Writes explicit epistemic boundaries, selection biases, and non-claims."""
    return "\n".join(
        [
            "# Epistemic Limitations and Non-Claims",
            "",
            "1. **Printed-Book Selection Bias**: Google Books v3 reflects digitized library collections, "
            "not uniform spoken English or social-media usage. Academic monographs, technical manuals, and "
            "reprinted classics shift denominator composition across eras.",
            "2. **Volume-Deduplication Opacity**: Multi-edition reprints propagate word forms forward in time "
            "independently of newly authored prose, motivating explicit volume-count and Kitagawa audits.",
            "3. **Hard 40-Match Censoring Floor**: Ngram v3 truncates series years whose corpus-wide match "
            "count is at or below 40. Every censored year is typed `CensoredBelowThreshold` and modeled "
            "via bounded interval likelihood `P(Y_t <= 40)`, never zero-filled.",
            "4. **Non-Independence Across Subcorpora**: `eng-2020` overlaps heavily with `eng-us-2020`, "
            "`eng-gb-2020`, and `eng-fiction-2020`; queries combining overlapping scopes emit mandatory warnings.",
            "5. **No Spoken-Frequency Extrapolation**: All findings pertain strictly to observed scanned "
            "book editions, official political speeches, Brown corpus prose, and OpenAlex scholarly abstracts.",
            "",
        ]
    )


def write_documentation_suite(
    docs_dir: Path,
    index_dir: Path,
    bundle_path: Path,
) -> Dict[str, str]:
    """Generates `DATA_CARDS.md`, `FINDINGS.md`, `CLAIM_EVIDENCE.md`, and `LIMITATIONS.md`."""
    docs_dir.mkdir(parents=True, exist_ok=True)
    lex_path = index_dir / "lexicon_manifest.json"
    lex_manifest = json.loads(lex_path.read_text(encoding="utf-8")) if lex_path.exists() else {}

    corpora_meta: List[Dict[str, Any]] = []
    if index_dir.exists():
        for child in sorted(index_dir.iterdir()):
            meta_file = child / "metadata.json"
            if meta_file.exists():
                corpora_meta.append(json.loads(meta_file.read_text(encoding="utf-8")))

    bundle = json.loads(bundle_path.read_text(encoding="utf-8")) if bundle_path.exists() else {}
    dc_md = generate_data_cards_md(corpora_meta, lex_manifest)
    findings_md, claims_md = generate_findings_and_claims(bundle)
    lim_md = generate_limitations_md()

    outputs = {
        "DATA_CARDS.md": dc_md,
        "FINDINGS.md": findings_md,
        "CLAIM_EVIDENCE.md": claims_md,
        "LIMITATIONS.md": lim_md,
    }
    for name, body in outputs.items():
        (docs_dir / name).write_text(body, encoding="utf-8")
    return {k: str(docs_dir / k) for k in outputs}
