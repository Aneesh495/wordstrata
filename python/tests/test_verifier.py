"""Unit and semantic negative-control tests for the independent verifier."""

from __future__ import annotations

import json
import pathlib
import tempfile

import pytest

from wordstrata_lab.verifier import (
    VerificationError,
    run_semantic_negative_controls,
    sha256_file,
    verify_evidence_bundle,
)


def _create_valid_bundle(base: pathlib.Path) -> pathlib.Path:
    ev = base / "ev"
    ev.mkdir(parents=True, exist_ok=True)
    (ev / "SOURCE_INPUTS.json").write_text(json.dumps({"executable_commit": "abc123"}), encoding="utf-8")
    (ev / "DATASETS.json").write_text(json.dumps({"available_corpora": ["eng-gb-2020"]}), encoding="utf-8")
    (ev / "ENVIRONMENT.json").write_text(json.dumps({"platform": "test"}), encoding="utf-8")
    (ev / "COMMANDS.jsonl").write_text('{"cmd":["echo"]}\n', encoding="utf-8")
    (ev / "ACCEPTANCE.json").write_text(
        json.dumps({"executable_commit": "abc123", "gates": {"G01": {"status": "passed"}}}),
        encoding="utf-8",
    )
    (ev / "studies_summary.json").write_text(
        json.dumps(
            {
                "pos_segregation_audit": [{"term": "tackle", "untagged_total_matches": 100, "noun_total_matches": 60, "verb_total_matches": 30}],
                "count_models": [{"slope_per_decade": 0.1, "deviance": 10.0, "aic": 14.0, "bic": 18.0}],
                "sequence_learning": {"ablations": [{"name": "primary_seed101", "param_l2_delta": 1.2, "config": {"train_cutoff_year": 1975, "val_cutoff_year": 1989}, "evaluations": {"temporal_holdout": {"auroc": 0.8}}}]},
                "figure_verification_probes": [{"term": "colour", "corpus": "eng-gb-2020", "year": 1950, "claimed_ppm": 5.0}],
            }
        ),
        encoding="utf-8",
    )
    # exact match_count / denom = 50 / 10_000_000 * 1e6 = 5.0 ppm
    (ev / "probe_export.csv").write_text(
        "term,canonical,corpus,corpus_version,view,year,status,match_count,volume_count,ppm,doc_rate_ppm,upper_bound_corpus_total,unavailability_reason,denom_match_count,denom_volume_count\n"
        "colour,colour,eng-gb-2020,v3,case_folded,1950,observed,50,10,5.00000000,100.0,,,10000000,100000\n"
        "colour,colour,eng-gb-2020,v3,case_folded,1805,censored_below_threshold,,,,,40,,1000000,1000\n",
        encoding="utf-8",
    )
    files = [
        "SOURCE_INPUTS.json",
        "DATASETS.json",
        "ENVIRONMENT.json",
        "COMMANDS.jsonl",
        "ACCEPTANCE.json",
        "studies_summary.json",
        "probe_export.csv",
    ]
    (ev / "MANIFEST.json").write_text(
        json.dumps({"file_sha256": {fn: sha256_file(ev / fn) for fn in files}, "replay_probes": []}),
        encoding="utf-8",
    )
    return ev


def test_verifier_passes_clean_bundle_and_rejects_all_negative_controls() -> None:
    with tempfile.TemporaryDirectory() as td:
        ev = _create_valid_bundle(pathlib.Path(td))
        res = verify_evidence_bundle(ev, expected_commit="abc123")
        assert res["verified"] is True
        assert res["recomputed_csv_rows"] == 2

        neg = run_semantic_negative_controls(ev)
        assert len(neg) == 6
        assert all(c["rejected_as_expected"] for c in neg), f"Unrejected negative control: {neg}"


def test_verifier_rejects_wrong_commit() -> None:
    with tempfile.TemporaryDirectory() as td:
        ev = _create_valid_bundle(pathlib.Path(td))
        with pytest.raises(VerificationError):
            verify_evidence_bundle(ev, expected_commit="wrong_commit")
