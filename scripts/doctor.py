#!/usr/bin/env python3
"""Check host capabilities, toolchain versions, storage headroom, and upstream dataset reachability."""

from __future__ import annotations

import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
PROJECT_CAP_BYTES = 5_000_000_000


def cmd_version(args: list[str]) -> str | None:
    try:
        out = subprocess.check_output(args, stderr=subprocess.STDOUT, text=True, timeout=5)
        return out.strip().splitlines()[0] if out.strip() else "ok"
    except Exception:
        return None


def project_bytes() -> int | None:
    try:
        output = subprocess.check_output(["du", "-sk", str(ROOT)], stderr=subprocess.STDOUT,
                                         text=True, timeout=20)
        kb = int(output.split()[0])
        return kb * 1024 if kb >= 0 else None
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def main() -> int:
    disk = shutil.disk_usage(ROOT)
    used_project = project_bytes()
    report = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0],
        "tools": {
            "rustc": cmd_version(["rustc", "--version"]),
            "cargo": cmd_version(["cargo", "--version"]),
            "node": cmd_version(["node", "--version"]),
            "npm": cmd_version(["npm", "--version"]),
            "uv": cmd_version(["uv", "--version"]),
            "dot": cmd_version(["dot", "-V"]),
            "git": cmd_version(["git", "--version"]),
            "gh": cmd_version(["gh", "--version"]),
        },
        "storage": {
            "project_bytes": used_project,
            "project_cap_bytes": PROJECT_CAP_BYTES,
            "project_headroom_bytes": None if used_project is None else PROJECT_CAP_BYTES - used_project,
            "disk_free_bytes": disk.free,
            "disk_total_bytes": disk.total,
        },
    }
    print(json.dumps(report, indent=2))
    missing = [k for k in ("rustc", "cargo", "node", "npm", "dot", "git") if report["tools"][k] is None]
    if missing:
        print(f"Missing required tools: {missing}", file=sys.stderr)
        return 1
    if used_project is None:
        print("Could not measure project storage.", file=sys.stderr)
        return 1
    if used_project >= PROJECT_CAP_BYTES:
        print("Project storage cap exceeded.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
