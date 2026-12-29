"""Verify native series semantics, exact historical aggregate rows and mobile."""
import json
import os
import sys
from urllib.request import urlopen
from playwright.sync_api import sync_playwright


def run(base):
    with urlopen(base + "history.json", timeout=30) as response:
        data = json.load(response)
    assert data["site_revision"] == os.environ["GITHUB_SHA"]
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width":1280,"height":900}, accept_downloads=True)
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.goto(base, wait_until="networkidle")
        page.locator("#result").wait_for()
        assert page.locator("#rows tr[data-state=observed]").count() == 2
        assert page.locator("#rows tr[data-state=censored_below_threshold]").count() == 2
        assert page.locator("#rows tr[data-state=unavailable]").count() == 2
        assert "≤ 20" in page.locator("#rows tr").nth(1).inner_text()
        page.select_option("#mode","1")
        page.locator("#count").fill("0")
        page.locator("#run").click()
        assert page.locator("#rows tr[data-state=measurable_zero]").count() == 3
        page.locator("#ingested").uncheck()
        assert page.locator("#rows tr[data-state=unavailable]").count() == 6
        page.locator("#ingested").check()
        page.select_option("#corpus-b","6")
        assert "No overlap declared" in page.locator("#overlap").inner_text()
        with page.expect_download() as info:
            page.locator("#export").click()
        original = json.load(open(info.value.path()))
        assert original["synthetic"] and original["coverage"]["measurable_zero_years"] == 3
        assert page.locator("#history .hist-row").count() == 8
        page.select_option("#hist-metric","active_years")
        for item in data["records"]:
            assert page.locator(f'[data-corpus="{item["corpus"]}"] strong').inner_text() == str(item["active_years"])
        page.set_viewport_size({"width":375,"height":800})
        page.select_option("#mode","0")
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        assert not errors, errors
        browser.close()
    print("Native Wordstrata WASM four-state semantics, overlap guard, exact synthetic export, historical aggregates and mobile verified.")


if __name__ == "__main__":
    run(sys.argv[1])
