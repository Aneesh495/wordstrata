#!/usr/bin/env python3
"""Render all Graphviz .dot specifications in diagrams/ to checked .svg files."""

from __future__ import annotations

import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DIAG_DIR = ROOT / "diagrams"


def main() -> int:
    dots = sorted(DIAG_DIR.glob("*.dot"))
    if not dots:
        print("No .dot files found in diagrams/", file=sys.stderr)
        return 1
    for dot_path in dots:
        svg_path = dot_path.with_suffix(".svg")
        subprocess.check_call(["dot", "-Tsvg", str(dot_path), "-o", str(svg_path)])
        text = svg_path.read_text(encoding="utf-8")
        if "<svg" not in text:
            print(f"Invalid SVG produced for {dot_path}", file=sys.stderr)
            return 1
    print(f"Rendered {len(dots)} Graphviz diagrams to SVG.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
