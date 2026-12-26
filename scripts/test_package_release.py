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
    def test_missing_tracked_receipt_does_not_emit_a_release(self):
        with tempfile.TemporaryDirectory() as folder:
            checkout = pathlib.Path(folder)
            script = checkout / "scripts/package_release.py"
            script.parent.mkdir()
            script.write_bytes((ROOT / "scripts/package_release.py").read_bytes())
            for path in EVIDENCE[:-1]:
                target = checkout / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("{}\n")
            git = ["git", "-C", str(checkout)]
            subprocess.run([*git, "init", "-q"], check=True)
            subprocess.run([*git, "add", "."], check=True)
            subprocess.run([*git, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
                            "commit", "-qm", "Test source snapshot"], check=True)
            output = checkout / "out"
            result = subprocess.run([sys.executable, str(script), "--out-dir", str(output)],
                                    capture_output=True, text=True, timeout=15)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(EVIDENCE[-1], result.stderr)
            self.assertFalse(list(output.glob("*.tar.gz")))
            self.assertFalse((output / "RELEASE_MANIFEST.json").exists())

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
                for path in ("studies/ordinal/main.rs", "studies/ordinal/README.md", "studies/ordinal/package.py",
                             "crates/ws-core/src/ordinal_study.rs"):
                    expected = subprocess.check_output(
                        ["git", "-C", str(ROOT), "show", f"{manifest['commit']}:{path}"],
                    )
                    self.assertEqual(archive.extractfile("wordstrata/" + path).read(), expected)
                self.assertFalse(any(name.startswith(("wordstrata/evidence/runs/",
                                                      "wordstrata/data/")) for name in inventory))

    def test_ordinal_isolated_source_archive_runs_actual_native_entrypoint(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = pathlib.Path(folder)
            first, second = dest / "a.tar", dest / "b.tar"
            script = ROOT / "studies/ordinal/package.py"
            for file in (first, second):
                subprocess.run([sys.executable, str(script), str(file)], check=True, capture_output=True)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            expected = {"LICENSE", "crates/ws-core/src/ordinal_study.rs",
                        "studies/ordinal/README.md", "studies/ordinal/main.rs",
                        "studies/ordinal/package.py"}
            unpacked = dest / "source"
            with tarfile.open(first, "r:") as archive:
                self.assertEqual(set(archive.getnames()), expected)
                for relative in expected:
                    content = archive.extractfile(relative).read()
                    self.assertEqual(content, (ROOT / relative).read_bytes())
                    target = unpacked / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(content)
            relocated = dest / "relocated.tar"
            subprocess.run([sys.executable, str(unpacked / "studies/ordinal/package.py"), str(relocated)],
                           check=True, capture_output=True)
            self.assertEqual(first.read_bytes(), relocated.read_bytes())
            binary, tests = dest / "ordinal-study", dest / "ordinal-tests"
            subprocess.run(["rustc", "--edition=2021", "-O", "studies/ordinal/main.rs", "-o", str(binary)],
                           cwd=unpacked, check=True, capture_output=True)
            subprocess.run(["rustc", "--edition=2021", "--test", "-O", "crates/ws-core/src/ordinal_study.rs",
                            "-o", str(tests)], cwd=unpacked, check=True, capture_output=True)
            native = subprocess.run([str(tests)], cwd=dest, check=True, capture_output=True, text=True)
            self.assertIn("ordinal_certificate_nine_rows_explicit_labelled_barrier", native.stdout)
            rows = "0 0\\n0 1\\n1 1\\n2 2\\n"
            certificate = subprocess.run([str(binary), "make", "12"], cwd=dest, input=rows,
                                         check=True, capture_output=True, text=True).stdout
            proof = dest / "proof.txt"
            proof.write_text(certificate)
            verified = subprocess.run([str(binary), "verify", str(proof), "24"], cwd=dest,
                                      input=rows, check=True, capture_output=True, text=True)
            self.assertEqual(verified.stdout, "VERIFIED\\n")
            self.assertIn("WORDSTRATA-ORDINAL 1", certificate)
            print("ORDINAL ISOLATED SOURCE: identical archive, relocated native suite and CLI passed")


if __name__ == "__main__":
    unittest.main()
