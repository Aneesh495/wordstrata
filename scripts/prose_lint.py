#!/usr/bin/env python3
"""Lint public documentation and authored source comments for style rules."""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
EM_DASH = "\u2014"
CHECK_DIRS = ["docs", "crates", "python", "web/src", "scripts", "diagrams"]
TEXT_EXTS = {".md", ".rs", ".py", ".ts", ".tsx", ".dot", ".toml", ".yml", ".yaml"}


def main() -> int:
    violations: list[str] = []
    files = [ROOT / "README.md"]
    for d in CHECK_DIRS:
        p = ROOT / d
        if p.exists():
            files.extend(x for x in p.rglob("*") if x.is_file() and x.suffix in TEXT_EXTS)

    for path in sorted(set(files)):
        rel = path.relative_to(ROOT)
        if any(part in {"node_modules", "target", ".venv", ".agent-local", "dist"} for part in rel.parts):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if EM_DASH in line:
                violations.append(f"{rel}:{lineno}: contains forbidden em dash")
    if violations:
        print("Prose lint failed:", file=sys.stderr)
        for v in violations[:50]:
            print(f"  {v}", file=sys.stderr)
        return 1
    print(f"Prose lint passed ({len(files)} files checked).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
