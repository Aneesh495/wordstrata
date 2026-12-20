#!/usr/bin/env python3
"""End-to-end live browser verification of Wordstrata Lexical Atlas against the Rust axum server."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import time
import urllib.request

from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN = ROOT / "target" / "release" / "wordstrata"
CHROME_BIN = pathlib.Path.home() / "Library/Caches/ms-playwright/chromium_headless_shell-1254/chrome-headless-shell-mac-arm64/chrome-headless-shell"
ASSETS_DIR = ROOT / "docs" / "assets"


def wait_for_server(url: str, proc: subprocess.Popen[bytes], timeout: float = 15.0) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
            raise RuntimeError(f"Server exited early ({proc.returncode}): {err}")
        try:
            with opener.open(url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"Server did not become ready at {url}")


def main() -> int:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    port = 8791
    proc = subprocess.Popen(
        [
            str(BIN),
            "serve",
            "--index-dir",
            str(ROOT / "data" / "index"),
            "--reference-dir",
            str(ROOT / "data" / "reference"),
            "--web-dir",
            str(ROOT / "web" / "dist"),
            "--port",
            str(port),
        ],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        wait_for_server(f"http://127.0.0.1:{port}/api/v1/health", proc)
        console_errors: list[str] = []
        page_errors: list[str] = []

        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path=str(CHROME_BIN) if CHROME_BIN.exists() else None,
                headless=True,
                args=["--no-proxy-server"],
            )
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")
            page.wait_for_selector("svg.main-svg", timeout=10000)

            # Test keyboard scrubbing on SVG chart
            chart = page.locator("svg.main-svg")
            chart.focus()
            page.keyboard.press("ArrowRight")
            page.keyboard.press("ArrowRight")
            assert page.locator(".hover-readout").first.is_visible()
            svg_boxes = page.evaluate("[...document.querySelectorAll('svg')].filter(s => s.getBoundingClientRect().width > 20).length")
            assert svg_boxes >= 3, f"expected >= 3 rendered SVGs, got {svg_boxes}"

            # Test guided example: Out-of-Lexicon & OCR Medial-s
            page.get_by_role("button", name="OCR Medial-s (beft)").click()
            page.wait_for_timeout(400)
            assert "beft" in page.url

            # Test search input & submission
            term_input = page.locator("#term-input")
            term_input.fill("freedom")
            page.get_by_role("button", name="Analyze Series").click()
            page.wait_for_timeout(500)
            assert "freedom" in page.url

            # Capture desktop screenshot
            desktop_shot = ASSETS_DIR / "atlas_desktop.png"
            page.screenshot(path=str(desktop_shot), full_page=True)

            # Test mobile viewport (390x844) and check horizontal overflow
            page.set_viewport_size({"width": 390, "height": 844})
            page.wait_for_timeout(300)
            overflow = page.evaluate("document.documentElement.scrollWidth > window.innerWidth + 2")
            mobile_shot = ASSETS_DIR / "atlas_mobile.png"
            page.screenshot(path=str(mobile_shot), full_page=False)

            browser.close()

        if console_errors or page_errors:
            print("Browser errors detected:", console_errors, page_errors, file=sys.stderr)
            return 1
        if overflow:
            print("Browser error: mobile horizontal overflow detected", file=sys.stderr)
            return 1
        print(f"UI verification passed. Screenshots saved to {desktop_shot} and {mobile_shot}")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
