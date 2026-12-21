"""A missing storage measurement must not be reported as an empty checkout."""
import importlib.util
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

path = Path(__file__).resolve().parents[2] / "scripts" / "doctor.py"
spec = importlib.util.spec_from_file_location("wordstrata_doctor", path)
doctor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(doctor)


class DoctorStorage(unittest.TestCase):
    def test_failed_disk_usage_probe_cannot_report_headroom(self):
        with patch.object(doctor, "cmd_version", return_value="available"), patch.object(
            doctor.subprocess, "check_output", side_effect=subprocess.CalledProcessError(1, ["du"])
        ), redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()) as stderr:
            self.assertEqual(doctor.main(), 1)
        storage = json.loads(stdout.getvalue())["storage"]
        self.assertIsNone(storage["project_bytes"])
        self.assertIsNone(storage["project_headroom_bytes"])
        self.assertIn("Could not measure project storage", stderr.getvalue())

    def test_measured_checkout_reports_real_headroom(self):
        with patch.object(doctor, "cmd_version", return_value="available"), patch.object(
            doctor.subprocess, "check_output", return_value="20 checkout\n"
        ), redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(doctor.main(), 0)
        storage = json.loads(stdout.getvalue())["storage"]
        self.assertEqual(storage["project_bytes"], 20 * 1024)
        self.assertEqual(storage["project_headroom_bytes"], doctor.PROJECT_CAP_BYTES - 20 * 1024)
