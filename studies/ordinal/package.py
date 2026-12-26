#!/usr/bin/env python3
"""Build the small, reproducible synthetic ordinal-study source archive."""
from pathlib import Path
import io
import sys
import tarfile
import hashlib

ROOT = Path(__file__).resolve().parents[2]
FILES = (
    "LICENSE",
    "crates/ws-core/src/ordinal_study.rs",
    "studies/ordinal/README.md",
    "studies/ordinal/main.rs",
    "studies/ordinal/package.py",
)


def package(output: Path) -> str:
    with tarfile.open(output, "w", format=tarfile.USTAR_FORMAT) as archive:
        for relative in FILES:
            data = (ROOT / relative).read_bytes()
            member = tarfile.TarInfo(relative)
            member.size = len(data)
            member.mode = 0o644
            member.mtime = 0
            member.uid = member.gid = 0
            archive.addfile(member, io.BytesIO(data))
    return hashlib.sha256(output.read_bytes()).hexdigest()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 studies/ordinal/package.py OUTPUT.tar")
    output = Path(sys.argv[1])
    print(package(output))
