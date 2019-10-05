"""Subprocess and artifact bridge querying the compiled Rust `wordstrata` binary."""

from __future__ import annotations

import json
import pathlib
import subprocess
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EnginePaths:
    root: pathlib.Path
    binary: pathlib.Path
    index_dir: pathlib.Path
    reference_dir: pathlib.Path

    @classmethod
    def from_root(cls, root: pathlib.Path) -> "EnginePaths":
        return cls(
            root=root,
            binary=root / "target" / "release" / "wordstrata",
            index_dir=root / "data" / "index",
            reference_dir=root / "data" / "reference",
        )


def run_rust_query(
    paths: EnginePaths,
    term: str,
    corpora: list[str],
    view: str = "case_folded",
    start_year: int = 1800,
    end_year: int = 2019,
) -> dict[str, Any]:
    """Executes the native Rust `wordstrata query` CLI and returns parsed JSON."""
    cmd = [
        str(paths.binary),
        "query",
        "--index-dir",
        str(paths.index_dir),
        "--term",
        term,
        "--corpora",
        ",".join(corpora),
        "--view",
        view,
        "--start-year",
        str(start_year),
        "--end-year",
        str(end_year),
    ]
    out = subprocess.check_output(cmd, cwd=paths.root, text=True)
    return json.loads(out)


def export_rust_series(
    paths: EnginePaths,
    term: str,
    corpora: list[str],
    out_path: pathlib.Path,
    view: str = "case_folded",
    start_year: int = 1800,
    end_year: int = 2019,
    fmt: str = "csv",
) -> dict[str, Any]:
    cmd = [
        str(paths.binary),
        "export",
        "--index-dir",
        str(paths.index_dir),
        "--term",
        term,
        "--corpora",
        ",".join(corpora),
        "--view",
        view,
        "--start-year",
        str(start_year),
        "--end-year",
        str(end_year),
        "--format",
        fmt,
        "--out",
        str(out_path),
    ]
    out = subprocess.check_output(cmd, cwd=paths.root, text=True)
    return json.loads(out)


def load_lexicon_manifest(paths: EnginePaths) -> dict[str, Any]:
    p = paths.index_dir / "lexicon_manifest.json"
    return json.loads(p.read_text(encoding="utf-8"))
