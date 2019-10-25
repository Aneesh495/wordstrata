#!/usr/bin/env python3
"""Run an end-to-end bounded Wordstrata demonstration without requiring the master brief."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN = ROOT / "target" / "release" / "wordstrata"


def run(cmd: list[str]) -> str:
    print(f"+ {' '.join(cmd)}")
    out = subprocess.check_output(cmd, cwd=ROOT, text=True)
    return out


def main() -> int:
    if not BIN.exists():
        print("Release binary missing; run `make build` first.", file=sys.stderr)
        return 1

    lex_path = ROOT / "data" / "index" / "lexicon.wslx"
    if not lex_path.exists():
        run([str(BIN), "ingest-lexicon"])
    if not (ROOT / "data" / "index" / "us-inaugural" / "corpus.wsi").exists():
        run([str(BIN), "ingest-reference", "--profile", "demo"])
    if not (ROOT / "data" / "index" / "eng-gb-2020" / "corpus.wsi").exists():
        run([str(BIN), "stream-corpus", "--profile", "demo", "--corpora", "eng-gb-2020,eng-us-2020"])

    demo_out = ROOT / "evidence" / "demo_walkthrough_colour.csv"
    run(
        [
            str(BIN),
            "export",
            "--index-dir",
            "data/index",
            "--term",
            "colour",
            "--corpora",
            "eng-gb-2020,eng-us-2020",
            "--view",
            "case_folded",
            "--start-year",
            "1800",
            "--end-year",
            "2021",
            "--format",
            "csv",
            "--out",
            str(demo_out),
        ]
    )
    dsl_out = run(
        [
            str(BIN),
            "eval-dsl",
            "--index-dir",
            "data/index",
            "--expr",
            "(color + colour)",
            "--corpus",
            "eng-gb-2020",
            "--start-year",
            "1900",
            "--end-year",
            "1920",
        ]
    )
    parsed = json.loads(dsl_out)
    print(f"Demo complete: exported {demo_out}, DSL observed_years={parsed['observed_years']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
