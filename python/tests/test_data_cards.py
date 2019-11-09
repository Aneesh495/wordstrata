"""Tests for automated data card and claim-evidence documentation generator."""

from __future__ import annotations

import json
from pathlib import Path

from wordstrata_lab.data_cards import write_documentation_suite


def test_write_documentation_suite_generates_all_four_docs(tmp_path: Path) -> None:
    idx_dir = tmp_path / "index"
    cdir = idx_dir / "eng-gb-2020"
    cdir.mkdir(parents=True)
    (idx_dir / "lexicon_manifest.json").write_text(
        json.dumps({"entry_count": 260030, "family_count": 211723, "lexicon_sha256": "abc123"}),
        encoding="utf-8",
    )
    (cdir / "metadata.json").write_text(
        json.dumps(
            {
                "corpus_id": "eng-gb-2020",
                "persistent_version": "20200217",
                "license": "CC-BY-3.0",
                "min_year": 1800,
                "max_year": 2019,
                "total_distinct_series": 1200,
                "total_observations": 95000,
                "order_partition_complete": {"1": True, "2": False},
            }
        ),
        encoding="utf-8",
    )
    bundle_path = tmp_path / "studies_bundle.json"
    bundle_path.write_text(
        json.dumps(
            {
                "profile": "demo",
                "lexicon_sha256": "abc123",
                "studies": [{"study_id": "S01", "title": "US/GB Divergence", "primary_metric_name": "delta_log_odds", "primary_metric_value": 0.42}],
                "preregistered_hypotheses": [{"hypothesis_id": "H01", "description": "GB favours -our", "test_name": "NB2", "fdr_q_value": 0.001, "rejected_fdr_05": True}],
            }
        ),
        encoding="utf-8",
    )
    docs_out = tmp_path / "docs"
    paths = write_documentation_suite(docs_out, idx_dir, bundle_path)
    assert len(paths) == 4
    assert "260,030" in (docs_out / "DATA_CARDS.md").read_text(encoding="utf-8")
    assert "CLM-01" in (docs_out / "CLAIM_EVIDENCE.md").read_text(encoding="utf-8")
    assert "40-Match Censoring" in (docs_out / "LIMITATIONS.md").read_text(encoding="utf-8")
