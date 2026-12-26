#!/usr/bin/env python3
"""Create a clean checksummed release tarball excluding raw datasets, caches, and private state."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
INCLUDE_DIRS = ["crates", "studies/ordinal", "python", "web/src", "web/browser", "docs", "diagrams", "scripts", ".github"]
INCLUDE_FILES = ["Cargo.toml", "Cargo.lock", "LICENSE", "Makefile", "README.md", "pyproject.toml", "CONTRIBUTING.md", "web/package.json", "web/package-lock.json", "web/tsconfig.json", "web/vite.config.ts", "web/index.html"]
# Keep the small, already public receipts linked from BUILD_STATUS. Do not
# archive the evidence directory wholesale: it can contain generated runs.
PUBLIC_RECEIPTS = (
    "evidence/bench_rust.json",
    "evidence/stress.json",
    "evidence/studies/studies_summary.json",
)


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
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    tar_path = args.out_dir / f"wordstrata-{commit[:12]}.tar.gz"
    excluded = {"target", "node_modules", ".venv", "__pycache__", ".pytest_cache", ".agent-local"}
    raw = subprocess.check_output([
        "git", "-C", str(ROOT), "ls-tree", "-r", "--name-only", "-z", commit,
        "--", *INCLUDE_DIRS, *INCLUDE_FILES, *PUBLIC_RECEIPTS,
    ])
    added = [
        name.decode("utf-8") for name in raw.split(b"\0")
        if name and not excluded.intersection(pathlib.PurePosixPath(name.decode("utf-8")).parts)
    ]
    missing = sorted(set(PUBLIC_RECEIPTS) - set(added))
    if missing:
        parser.error("source commit is missing documented release receipts: " + ", ".join(missing))
    subprocess.run([
        "git", "-C", str(ROOT), "archive", "--format=tar.gz", "--prefix=wordstrata/",
        f"--output={tar_path.resolve()}", commit, "--", *added,
    ], check=True)

    manifest = {
        "commit": commit,
        "archive": tar_path.name,
        "archive_bytes": tar_path.stat().st_size,
        "archive_sha256": sha256_file(tar_path),
        "file_count": len(added),
    }
    (args.out_dir / "RELEASE_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (args.out_dir / "SHA256SUMS.txt").write_text(
        f"{manifest['archive_sha256']}  {tar_path.name}\n", encoding="ascii"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
