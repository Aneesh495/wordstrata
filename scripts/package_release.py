#!/usr/bin/env python3
"""Create a clean checksummed release tarball excluding raw datasets, caches, and private state."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import subprocess
import tarfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
INCLUDE_DIRS = ["crates", "python", "web/src", "docs", "diagrams", "scripts", ".github"]
INCLUDE_FILES = ["Cargo.toml", "Cargo.lock", "LICENSE", "Makefile", "README.md", "pyproject.toml", "CONTRIBUTING.md", "web/package.json", "web/package-lock.json", "web/tsconfig.json", "web/vite.config.ts", "web/index.html"]


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Package Wordstrata source and docs release")
    parser.add_argument("--out-dir", type=pathlib.Path, default=ROOT / "release")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    tar_path = args.out_dir / f"wordstrata-{commit}.tar.gz"

    added = []
    with tarfile.open(tar_path, "w:gz") as tf:
        for rel in INCLUDE_FILES:
            p = ROOT / rel
            if p.exists():
                tf.add(p, arcname=f"wordstrata/{rel}")
                added.append(rel)
        for d in INCLUDE_DIRS:
            dp = ROOT / d
            if not dp.exists():
                continue
            for p in sorted(dp.rglob("*")):
                if not p.is_file():
                    continue
                rel = p.relative_to(ROOT)
                if any(part in {"target", "node_modules", ".venv", "__pycache__", ".pytest_cache", ".agent-local"} for part in rel.parts):
                    continue
                tf.add(p, arcname=f"wordstrata/{rel}")
                added.append(str(rel))

    manifest = {
        "commit": commit,
        "archive": tar_path.name,
        "archive_bytes": tar_path.stat().st_size,
        "archive_sha256": sha256_file(tar_path),
        "file_count": len(added),
    }
    (args.out_dir / "RELEASE_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
