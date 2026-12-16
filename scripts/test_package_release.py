"""Check the evidence links in the documented source archive."""

import json
import pathlib
import subprocess
import sys
import tarfile
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
EVIDENCE = (
    "evidence/bench_rust.json",
    "evidence/stress.json",
    "evidence/studies/studies_summary.json",
)


class SourceReleaseTest(unittest.TestCase):
    def test_build_status_evidence_is_in_source_archive(self):
        with tempfile.TemporaryDirectory() as folder:
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/package_release.py"), "--out-dir", folder],
                check=True, capture_output=True,
            )
            directory = pathlib.Path(folder)
            manifest = json.loads((directory / "RELEASE_MANIFEST.json").read_text())
            with tarfile.open(directory / manifest["archive"], "r:gz") as archive:
                status = archive.extractfile("wordstrata/docs/BUILD_STATUS.md").read().decode()
                inventory = set(archive.getnames())
                for path in EVIDENCE:
                    self.assertIn(f"`{path}`", status)
                    self.assertIn("wordstrata/" + path, inventory)
                    expected = subprocess.check_output(
                        ["git", "-C", str(ROOT), "show", f"{manifest['commit']}:{path}"],
                    )
                    self.assertEqual(archive.extractfile("wordstrata/" + path).read(), expected)
                self.assertFalse(any(name.startswith(("wordstrata/evidence/runs/",
                                                      "wordstrata/data/")) for name in inventory))


if __name__ == "__main__":
    unittest.main()
