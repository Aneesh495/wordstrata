"""Check the browser verifier's exit status with a controlled viewport result."""

import importlib.util
import io
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import sys
from types import ModuleType
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, PropertyMock, patch


class VerifyUiExitStatusTest(unittest.TestCase):
    def run_with_overflow(self, overflow):
        # The normal test environment does not install Python Playwright.
        # Stub the launch boundary; the existing Node browser test uses Chromium.
        playwright = ModuleType("playwright")
        sync_api = ModuleType("playwright.sync_api")
        sync_api.sync_playwright = MagicMock()
        path = Path(__file__).resolve().parents[2] / "scripts" / "verify_ui.py"
        spec = importlib.util.spec_from_file_location("verify_ui_fixture", path)
        verifier = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"playwright": playwright, "playwright.sync_api": sync_api}):
            spec.loader.exec_module(verifier)

        browser_api = sync_api.sync_playwright.return_value.__enter__.return_value
        page = browser_api.chromium.launch.return_value.new_page.return_value
        page.evaluate.side_effect = [3, overflow]
        type(page).url = PropertyMock(
            side_effect=["http://localhost/?beft", "http://localhost/?freedom"]
        )
        stdout, stderr = io.StringIO(), io.StringIO()
        process = MagicMock()
        with TemporaryDirectory() as folder, patch.object(verifier, "ASSETS_DIR", Path(folder)), \
                patch.object(verifier, "wait_for_server"), patch.object(verifier.subprocess, "Popen", return_value=process), \
                redirect_stdout(stdout), redirect_stderr(stderr):
            status = verifier.main()
        process.terminate.assert_called_once()
        return status, stdout.getvalue(), stderr.getvalue()

    def test_overflow_cannot_report_success(self):
        status, stdout, stderr = self.run_with_overflow(True)
        self.assertEqual(status, 1)
        self.assertNotIn("UI verification passed", stdout)
        self.assertIn("mobile horizontal overflow detected", stderr)

    def test_in_bounds_still_reports_success(self):
        status, stdout, stderr = self.run_with_overflow(False)
        self.assertEqual(status, 0, stderr)
        self.assertIn("UI verification passed", stdout)
