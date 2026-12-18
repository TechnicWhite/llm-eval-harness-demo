"""Render an HTML report to a PNG at 1920 px wide with Playwright Chromium.

Usage: python scripts/screenshot_report.py [report.html] [out.png] [--expand]
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
args = [a for a in sys.argv[1:] if not a.startswith("--")]
report = Path(args[0]) if args else ROOT / "reports" / "report.html"
out = Path(args[1]) if len(args) > 1 else ROOT / "docs" / "report.png"

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1920, "height": 1080})
    page.goto(report.resolve().as_uri())
    if "--expand" in sys.argv:
        page.evaluate("document.querySelectorAll('details').forEach(d => d.open = true)")
    page.screenshot(path=str(out), full_page=True)
    browser.close()
print(out)
