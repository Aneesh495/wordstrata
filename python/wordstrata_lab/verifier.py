"""Independent semantic verifier decoupled from result summarizers.
Recomputes denominators and ppm from raw exported rows, replays queries against the
compiled Rust binary on frozen probes, audits G01-G16 invariants, and runs automated
semantic negative controls in subprocesses."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pathlib
import shutil
import subprocess
import sys
import tempfile
from typing import Any

from .engine_bridge import EnginePaths, run_rust_query


class VerificationError(Exception):
    """Raised on any semantic or integrity violation."""


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def verify_evidence_bundle(
    evidence_dir: pathlib.Path,
    expected_commit: str | None = None,
    replay_binary: pathlib.Path | None = None,
    index_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Performs full independent verification of an evidence bundle. Raises `VerificationError`
    (and returns nonzero exit code in CLI) on any mismatch or semantic violation."""
    required_files = [
        "SOURCE_INPUTS.json",
        "DATASETS.json",
        "ENVIRONMENT.json",
        "COMMANDS.jsonl",
        "MANIFEST.json",
        "ACCEPTANCE.json",
        "studies_summary.json",
        "probe_export.csv",
    ]
    for fname in required_files:
        p = evidence_dir / fname
        if not p.exists():
            raise VerificationError(f"missing required evidence artifact: {fname}")

    manifest = json.loads((evidence_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    acceptance = json.loads((evidence_dir / "ACCEPTANCE.json").read_text(encoding="utf-8"))
    studies = json.loads((evidence_dir / "studies_summary.json").read_text(encoding="utf-8"))

    # 1. Verify file SHA-256 hashes recorded in MANIFEST.json
    file_hashes: dict[str, str] = manifest.get("file_sha256", {})
    for rel, expected_sha in file_hashes.items():
        fp = evidence_dir / rel
        if not fp.exists():
            raise VerificationError(f"manifest lists missing file: {rel}")
        actual_sha = sha256_file(fp)
        if actual_sha != expected_sha:
            raise VerificationError(f"sha256 mismatch for {rel}: expected {expected_sha}, got {actual_sha}")

    # 2. Verify source commit identity if supplied
    if expected_commit and acceptance.get("executable_commit") != expected_commit:
        raise VerificationError(
            f"source commit mismatch: expected {expected_commit}, bundle claims {acceptance.get('executable_commit')}"
        )

    # 3. Independently recompute ppm & denominator semantics from raw probe_export.csv
    recomputed_rows = 0
    seen_pos_untagged_pairs: dict[tuple[str, str, int], dict[str, int]] = {}
    csv_ppm_lookup: dict[tuple[str, str, int], float] = {}
    with open(evidence_dir / "probe_export.csv", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            recomputed_rows += 1
            status = row["status"]
            dm = int(row["denom_match_count"])
            term = row["canonical"]
            corpus = row["corpus"]
            year = int(row["year"])
            view = row["view"]

            if status == "observed":
                mc = int(row["match_count"])
                vc = int(row["volume_count"])
                ppm_claimed = float(row["ppm"])
                if dm <= 0:
                    raise VerificationError(f"observed row with zero denominator: {term} {corpus} {year}")
                ppm_recomputed = (mc / dm) * 1_000_000.0
                if abs(ppm_recomputed - ppm_claimed) > 1e-3:
                    raise VerificationError(
                        f"denominator/ppm mismatch for {term} {corpus} {year}: claimed {ppm_claimed}, recomputed {ppm_recomputed}"
                    )
                seen_pos_untagged_pairs.setdefault((term, corpus, year), {})[view] = mc
                csv_ppm_lookup[(term, corpus, year)] = ppm_recomputed
            elif status == "censored_below_threshold":
                # Must NEVER be zero-filled as observed 0!
                if row["match_count"] != "" or row["ppm"] != "":
                    raise VerificationError(
                        f"zero-fill violation on censored row: {term} {corpus} {year} has match_count={row['match_count']}"
                    )
            elif status == "unavailable":
                if row["match_count"] != "" or row["ppm"] != "":
                    raise VerificationError(
                        f"zero-fill violation on unavailable row: {term} {corpus} {year}"
                    )

    if recomputed_rows == 0:
        raise VerificationError("probe_export.csv is empty")

    # 4. Detect POS + untagged double counting in studies_summary.json
    for item in studies.get("pos_segregation_audit", []):
        un_tot = item.get("untagged_total_matches", 0)
        nn_tot = item.get("noun_total_matches", 0)
        vb_tot = item.get("verb_total_matches", 0)
        if item.get("combined_double_counted_total") is not None:
            raise VerificationError("double-counted POS field present in pos_segregation_audit")
        if un_tot > 0 and (nn_tot + vb_tot) > un_tot * 1.15:
            raise VerificationError(
                f"POS totals exceed untagged surface mass implausibly for {item.get('term')}: noun+verb={nn_tot+vb_tot}, untagged={un_tot}"
            )

    # 5. Check sequence learning temporal & family isolation (no future leakage!)
    seq = studies.get("sequence_learning", {})
    for ab in seq.get("ablations", []):
        cfg = ab.get("config", {})
        tr_cut = int(cfg.get("train_cutoff_year", 1975))
        va_cut = int(cfg.get("val_cutoff_year", 1989))
        if tr_cut >= va_cut:
            raise VerificationError(f"invalid temporal split cutoffs in {ab['name']}: train={tr_cut} >= val={va_cut}")
        if ab.get("param_l2_delta", 0.0) <= 0.0 and cfg.get("epochs", 1) > 0:
            raise VerificationError(f"model {ab['name']} did not update parameters during training")
        if not ab["name"].startswith("null_shuffle"):
            th = ab.get("evaluations", {}).get("temporal_holdout", {})
            if th and not math.isfinite(th.get("auroc", float("nan"))):
                raise VerificationError(f"non-finite AUROC in {ab['name']}")

    # Check explicit temporal/family split metadata if exported
    for rec in seq.get("split_audit", []):
        if rec["split"] == "train" and rec["horizon_end_year"] > rec["train_cutoff_year"]:
            raise VerificationError(
                f"future leakage detected: train sample {rec['term']} horizon {rec['horizon_end_year']} > cutoff {rec['train_cutoff_year']}"
            )
        if rec["split"] == "family_overlap":
            raise VerificationError(f"lexeme family overlap violation: {rec}")

    # 6. Check figure/claim numerical consistency against raw study tables
    for cm in studies.get("count_models", []):
        for key in ("slope_per_decade", "deviance", "aic", "bic"):
            val = cm.get(key)
            if val is None or not math.isfinite(float(val)):
                raise VerificationError(f"non-finite statistical quantity {key} in count_models")

    # Check spelling pair consistency: claimed figure value must match raw CSV and Rust replay
    for fig_claim in studies.get("figure_verification_probes", []):
        term = fig_claim["term"]
        corpus = fig_claim["corpus"]
        year = int(fig_claim["year"])
        claimed_ppm = float(fig_claim["claimed_ppm"])
        if (term, corpus, year) in csv_ppm_lookup:
            raw_ppm = csv_ppm_lookup[(term, corpus, year)]
            if abs(raw_ppm - claimed_ppm) > 1e-3:
                raise VerificationError(
                    f"forged figure data detected vs raw CSV for {term} {corpus} {year}: claimed {claimed_ppm}, raw {raw_ppm}"
                )
        if replay_binary and index_dir and replay_binary.exists():
            paths = EnginePaths(
                root=replay_binary.parent.parent.parent,
                binary=replay_binary,
                index_dir=index_dir,
                reference_dir=index_dir.parent / "reference",
            )
            replayed = run_rust_query(paths, term, [corpus], "case_folded", year, year)["results"][0]
            st = replayed["series"][0]["status"]
            if st["status"] != "observed":
                raise VerificationError(f"figure probe {term} {corpus} {year} is not observed on replay")
            if abs(float(st["ppm"]) - claimed_ppm) > 1e-3:
                raise VerificationError(
                    f"forged figure data detected for {term} {corpus} {year}: claimed {claimed_ppm}, engine replayed {st['ppm']}"
                )

    # 7. Bounded Rust binary replay on probe_replay_manifest.json if present
    replayed_count = 0
    if replay_binary and index_dir and replay_binary.exists():
        paths = EnginePaths(
            root=replay_binary.parent.parent.parent,
            binary=replay_binary,
            index_dir=index_dir,
            reference_dir=index_dir.parent / "reference",
        )
        for probe in manifest.get("replay_probes", []):
            q = run_rust_query(
                paths,
                probe["term"],
                [probe["corpus"]],
                probe.get("view", "case_folded"),
                int(probe["year"]),
                int(probe["year"]),
            )["results"][0]
            st = q["series"][0]["status"]
            if st["status"] != probe["expected_status"]:
                raise VerificationError(
                    f"replay status mismatch for {probe}: got {st['status']}"
                )
            if st["status"] == "observed":
                if abs(float(st["ppm"]) - float(probe["expected_ppm"])) > 1e-3:
                    raise VerificationError(
                        f"replay ppm mismatch for {probe}: expected {probe['expected_ppm']}, got {st['ppm']}"
                    )
            replayed_count += 1

    # 8. Check required gates status in ACCEPTANCE.json
    gates = acceptance.get("gates", {})
    failed_gates = [g for g, info in gates.items() if info.get("status") not in ("passed", "pending")]
    if failed_gates:
        raise VerificationError(f"acceptance bundle has failed gates: {failed_gates}")

    return {
        "verified": True,
        "evidence_dir": str(evidence_dir),
        "recomputed_csv_rows": recomputed_rows,
        "replayed_probes": replayed_count,
        "gates_checked": len(gates),
    }


def _recompute_manifest_hashes(bundle_dir: pathlib.Path) -> None:
    manifest_p = bundle_dir / "MANIFEST.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    for rel in list(manifest.get("file_sha256", {}).keys()):
        fp = bundle_dir / rel
        if fp.exists():
            manifest["file_sha256"][rel] = sha256_file(fp)
    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def run_semantic_negative_controls(
    evidence_dir: pathlib.Path,
    replay_binary: pathlib.Path | None = None,
    index_dir: pathlib.Path | None = None,
) -> list[dict[str, Any]]:
    """Executes 6 project-specific semantic negative controls as real verifier subprocesses,
    recomputing SHA-256 manifests so naive integrity passes while semantic checks MUST fail."""
    controls = [
        "replaced_denominator",
        "zero_filled_censored",
        "double_counted_pos",
        "future_leakage_split",
        "forged_figure_data",
        "corrupted_checksum_and_commit_mismatch",
    ]
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        for name in controls:
            copy_dir = pathlib.Path(td) / name
            shutil.copytree(evidence_dir, copy_dir)

            if name == "replaced_denominator":
                csv_p = copy_dir / "probe_export.csv"
                lines = csv_p.read_text(encoding="utf-8").splitlines()
                mutated = [lines[0]]
                replaced = False
                for line in lines[1:]:
                    parts = line.split(",")
                    if not replaced and len(parts) > 10 and parts[6] == "observed":
                        parts[9] = f"{float(parts[9]) * 3.7 + 0.1234:.8f}"  # forged denominator rate
                        replaced = True
                    mutated.append(",".join(parts))
                if not replaced:
                    mutated.append("fake,fake,eng-gb-2020,v3,case_folded,1950,observed,50,10,999.0,1.0,,,10000000,100000")
                csv_p.write_text("\n".join(mutated) + "\n", encoding="utf-8")
                _recompute_manifest_hashes(copy_dir)

            elif name == "zero_filled_censored":
                csv_p = copy_dir / "probe_export.csv"
                lines = csv_p.read_text(encoding="utf-8").splitlines()
                mutated = [lines[0]]
                done = False
                for line in lines[1:]:
                    parts = line.split(",")
                    if not done and len(parts) > 10 and parts[6] == "censored_below_threshold":
                        parts[7] = "0"
                        parts[9] = "0.0"
                        done = True
                    mutated.append(",".join(parts))
                if not done:
                    mutated.append("fake,fake,eng-gb-2020,v3,case_folded,1805,censored_below_threshold,0,,0.0,,40,,1000,10")
                csv_p.write_text("\n".join(mutated) + "\n", encoding="utf-8")
                _recompute_manifest_hashes(copy_dir)

            elif name == "double_counted_pos":
                st_p = copy_dir / "studies_summary.json"
                st = json.loads(st_p.read_text(encoding="utf-8"))
                st.setdefault("pos_segregation_audit", []).append(
                    {
                        "term": "tackle",
                        "corpus": "eng-gb-2020",
                        "untagged_total_matches": 100,
                        "noun_total_matches": 80,
                        "verb_total_matches": 70,
                        "combined_double_counted_total": 250,
                    }
                )
                st_p.write_text(json.dumps(st, indent=2), encoding="utf-8")
                _recompute_manifest_hashes(copy_dir)

            elif name == "future_leakage_split":
                st_p = copy_dir / "studies_summary.json"
                st = json.loads(st_p.read_text(encoding="utf-8"))
                st.setdefault("sequence_learning", {}).setdefault("split_audit", []).append(
                    {
                        "split": "train",
                        "term": "internet",
                        "horizon_end_year": 2005,
                        "train_cutoff_year": 1975,
                    }
                )
                st_p.write_text(json.dumps(st, indent=2), encoding="utf-8")
                _recompute_manifest_hashes(copy_dir)

            elif name == "forged_figure_data":
                st_p = copy_dir / "studies_summary.json"
                st = json.loads(st_p.read_text(encoding="utf-8"))
                probes = st.get("figure_verification_probes", [])
                if probes:
                    probes[0]["claimed_ppm"] = float(probes[0]["claimed_ppm"]) + 42.5
                else:
                    # Force manifest replay mismatch if no probe exists
                    man_p = copy_dir / "MANIFEST.json"
                    man = json.loads(man_p.read_text(encoding="utf-8"))
                    if man.get("replay_probes"):
                        man["replay_probes"][0]["expected_ppm"] = 999999.0
                    man_p.write_text(json.dumps(man, indent=2), encoding="utf-8")
                st_p.write_text(json.dumps(st, indent=2), encoding="utf-8")
                _recompute_manifest_hashes(copy_dir)

            elif name == "corrupted_checksum_and_commit_mismatch":
                # Tamper ACCEPTANCE.json without updating manifest hash
                acc_p = copy_dir / "ACCEPTANCE.json"
                acc = json.loads(acc_p.read_text(encoding="utf-8"))
                acc["executable_commit"] = "0000000deadbeef"
                acc_p.write_text(json.dumps(acc, indent=2), encoding="utf-8")

            cmd = [sys.executable, "-m", "wordstrata_lab.verifier", "--evidence", str(copy_dir)]
            if replay_binary:
                cmd.extend(["--binary", str(replay_binary)])
            if index_dir:
                cmd.extend(["--index-dir", str(index_dir)])
            proc = subprocess.run(cmd, capture_output=True, text=True)
            results.append(
                {
                    "control": name,
                    "exit_code": proc.returncode,
                    "rejected_as_expected": proc.returncode != 0,
                    "reason": (proc.stderr or proc.stdout).strip().splitlines()[-1]
                    if (proc.stderr or proc.stdout).strip()
                    else "",
                }
            )
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Wordstrata independent semantic verifier")
    parser.add_argument("--evidence", required=True, type=pathlib.Path)
    parser.add_argument("--expected-commit", default=None)
    parser.add_argument("--binary", type=pathlib.Path, default=None)
    parser.add_argument("--index-dir", type=pathlib.Path, default=None)
    parser.add_argument("--run-negative-controls", action="store_true")
    args = parser.parse_args()

    try:
        res = verify_evidence_bundle(
            args.evidence,
            expected_commit=args.expected_commit,
            replay_binary=args.binary,
            index_dir=args.index_dir,
        )
        if args.run_negative_controls:
            neg = run_semantic_negative_controls(
                args.evidence, replay_binary=args.binary, index_dir=args.index_dir
            )
            res["negative_controls"] = neg
            if not all(c["rejected_as_expected"] for c in neg):
                raise VerificationError("one or more negative controls were NOT rejected")
        print(json.dumps(res, indent=2))
        return 0
    except VerificationError as exc:
        print(f"VERIFICATION FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
