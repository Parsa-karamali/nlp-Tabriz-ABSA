#!/usr/bin/env python
"""End-to-end browser smoke test for the streamlined SP-ABSA Streamlit dashboard.

The navigation pane intentionally exposes only two sections:
``Text Analysis`` and ``Batch Analysis`` (plus the designer credit).

Chrome/Playwright checks:
* first load: exactly two navigation options, bold designer credit, no workspace
  counters/footer in the sidebar, clean console
* Text Analysis: example chip -> Analyze -> metrics/cards -> CSV/JSON downloads
  -> no-match empty state -> clear runs
* Batch Analysis: 14-sentence template, CSV upload, TXT upload, downloadable
  CSV/JSON evidence, clear batch

Usage (from the project root with the project virtual environment)::

    .venv\\Scripts\\python.exe -X utf8 scripts\\ui_smoke_test.py
    .venv\\Scripts\\python.exe -X utf8 scripts\\ui_smoke_test.py --url https://tabriz-nlp-absa.parsa-karamali1400.workers.dev

Outputs
-------
* ``outputs/ui_smoke_report.json``
* ``outputs/screenshots/e2e_*.png``
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
SHOT_DIR = ROOT / "outputs" / "screenshots"
REPORT_PATH = ROOT / "outputs" / "ui_smoke_report.json"
VIEWPORT = {"width": 1440, "height": 1000}
DEFAULT_URL = "http://localhost:8501"

CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
]

DESIGNER_CREDIT = "Designed By : Parsa Karamali , Zahra Ghasemi , Sara Abbassi Raheli"
EXAMPLE_NEGATION = "The keyboard is not comfortable and the trackpad isn't responsive."
NO_MATCH_SENTENCE = "The weather in Tabriz is sunny today and nothing else happens."
CSV_SENTENCES = [
    EXAMPLE_NEGATION,
    "The laptop has a great screen and a poor keyboard.",
    "Great screen, terrible battery life.",
    "Software works flawlessly.",
    "It has a beautiful screen and the keyboard is not comfortable.",
]
TXT_SENTENCES = [
    "The screen is dim and blurry, but the display is gorgeous.",
    "The laptop has a great screen and a poor keyboard.",
    "Great screen, terrible battery life.",
]
REMOVED_NAV_LABELS = [
    "Overview",
    "Explainability",
    "Analytics & Priority Matrix",
    "Insight Graph",
    "Lexicon Explorer",
    "Workspace",
    "Rules fired",
    "No mock data",
]


class Timeout(Exception):
    pass


def wait_until(predicate: Callable[[], Any], timeout: float = 25.0, interval: float = 0.25, what: str = "condition") -> Any:
    deadline = time.time() + timeout
    last: Any = None
    while time.time() < deadline:
        try:
            last = predicate()
        except Exception as exc:  # noqa: BLE001 - polling helper
            last = exc
        else:
            if last:
                return last
        time.sleep(interval)
    raise Timeout(f"Timed out waiting for {what} (last value: {last!r})")


def find_chrome(explicit: Optional[str]) -> Optional[str]:
    if explicit:
        return explicit
    for candidate in CHROME_CANDIDATES:
        if Path(candidate).exists():
            return candidate
    return None


def health_ok(url: str) -> bool:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/_stcore/health", timeout=5) as resp:
            return resp.read().decode("utf-8", "ignore").strip().lower() in {"ok", "healthy", "true"}
    except Exception:  # noqa: BLE001
        return False


def ensure_server(url: str) -> Optional[subprocess.Popen]:
    if health_ok(url):
        return None
    port = int(url.rstrip("/").rsplit(":", 1)[-1]) if ":" in url.rsplit("/", 1)[-1] else 8501
    print(f"[server] {url} is not reachable -- starting Streamlit on port {port} ...")
    proc = subprocess.Popen(
        [sys.executable, "-X", "utf8", "-m", "streamlit", "run", "app/app.py",
         "--server.port", str(port), "--server.headless", "true"],
        cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    deadline = time.time() + 120
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("Streamlit exited before becoming healthy")
        if health_ok(url):
            print("[server] healthy")
            return proc
        time.sleep(1.0)
    proc.terminate()
    raise RuntimeError("Streamlit did not become healthy within 120 seconds")


class Report:
    def __init__(self, url: str, browser_label: str) -> None:
        self.url = url
        self.browser_label = browser_label
        self.checks: List[Dict[str, Any]] = []
        self.screenshots: List[str] = []
        self.console_errors: List[str] = []
        self.evidence: Dict[str, Any] = {}
        self.current_section = "general"

    def section(self, title: str) -> None:
        self.current_section = title
        print(f"\n=== {title} ===")

    def check(self, name: str, ok: bool, detail: Any = "") -> bool:
        ok = bool(ok)
        self.checks.append({"section": self.current_section, "name": name, "ok": ok, "detail": str(detail)[:600]})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail != "" else ""))
        return ok

    @property
    def failed(self) -> List[Dict[str, Any]]:
        return [c for c in self.checks if not c["ok"]]

    def to_dict(self, elapsed_seconds: float) -> Dict[str, Any]:
        return {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "url": self.url,
            "browser": self.browser_label,
            "viewport": f"{VIEWPORT['width']}x{VIEWPORT['height']}",
            "elapsed_seconds": round(elapsed_seconds, 2),
            "total_checks": len(self.checks),
            "passed": len(self.checks) - len(self.failed),
            "failed": len(self.failed),
            "ok": not self.failed,
            "console_errors": self.console_errors,
            "screenshots": self.screenshots,
            "evidence": self.evidence,
            "checks": self.checks,
        }


# ---------------------------------------------------------------------------
# Page helpers
# ---------------------------------------------------------------------------
def wait_idle(page: Any, timeout: int = 45000, settle: int = 450) -> None:
    try:
        page.wait_for_function(
            """() => {
                const s = document.querySelector('[data-testid="stStatusWidget"]');
                return !s || s.offsetParent === null;
            }""",
            timeout=timeout,
        )
    except Exception:  # noqa: BLE001
        pass
    page.wait_for_timeout(settle)


def wait_visible_text(page: Any, text: str, timeout: int = 30000) -> None:
    page.get_by_text(text, exact=False).filter(visible=True).first.wait_for(timeout=timeout)


def goto(page: Any, name: str, marker: str) -> None:
    radio_opts = page.locator('[data-testid="stSidebar"] [data-testid="stRadioOption"]')
    option = radio_opts.filter(has_text=name).first
    checked = option.get_attribute("aria-checked") == "true" or option.locator('input[type="radio"]').is_checked()
    marker_visible = page.get_by_text(marker, exact=False).filter(visible=True).count() > 0
    if not (checked and marker_visible):
        option.click()
        wait_idle(page, settle=900)
    wait_visible_text(page, marker)
    wait_idle(page, settle=600)


def read_metrics(page: Any) -> List[Dict[str, str]]:
    return page.evaluate(
        """() => Array.from(document.querySelectorAll('.metric-card')).map(c => ({
            label: (c.querySelector('.metric-label')?.textContent || '').trim(),
            value: (c.querySelector('.metric-value')?.textContent || '').trim(),
            caption: (c.querySelector('.metric-caption')?.textContent || '').trim(),
        }))"""
    )


def metrics_map(page: Any) -> Dict[str, str]:
    return {m["label"]: m["value"] for m in read_metrics(page)}


def count_charts(page: Any, minimum: int = 1, timeout: float = 15.0) -> int:
    def _count() -> int:
        return int(page.evaluate("() => document.querySelectorAll('.sa-chart').length"))

    try:
        wait_until(lambda: _count() >= minimum, timeout=timeout, what=f"{minimum} lightweight SVG/HTML chart(s)")
    except Timeout:
        pass
    return _count()


def click_key_button(page: Any, key: str, settle: int = 500) -> None:
    button = page.locator(f".st-key-{key} button").first
    button.scroll_into_view_if_needed()
    button.click()
    wait_idle(page, settle=settle)


def open_expander(page: Any, text: str) -> None:
    summary = page.locator('[data-testid="stExpander"] summary').filter(has_text=text).first
    summary.scroll_into_view_if_needed()
    summary.click()
    page.wait_for_timeout(450)


def download(page: Any, key: str, save_dir: Path, timeout: int = 30000) -> Tuple[str, bytes]:
    locator = page.locator(f".st-key-{key}").locator("button, a").first
    locator.wait_for(state="visible", timeout=15000)
    locator.scroll_into_view_if_needed()
    page.wait_for_timeout(200)
    with page.expect_download(timeout=timeout) as info:
        locator.click()
    download_obj = info.value
    suggested = download_obj.suggested_filename
    path = save_dir / f"{key}__{suggested}"
    download_obj.save_as(str(path))
    data = path.read_bytes()
    wait_idle(page, settle=250)
    return suggested, data


def csv_rows(data: bytes) -> Tuple[List[str], List[Dict[str, str]]]:
    text = data.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    return list(reader.fieldnames or []), list(reader)


def shot(page: Any, report: Report, name: str, tall_height: Optional[int] = None) -> None:
    SHOT_DIR.mkdir(parents=True, exist_ok=True)
    path = SHOT_DIR / name
    page.evaluate(
        """() => {
            for (const sel of ['[data-testid="stMain"]', '[data-testid="stAppViewContainer"]', 'section.main', 'html', 'body']) {
                const el = document.querySelector(sel);
                if (el) el.scrollTop = 0;
            }
            window.scrollTo(0, 0);
        }"""
    )
    page.wait_for_timeout(350)
    if tall_height:
        page.set_viewport_size({"width": VIEWPORT["width"], "height": int(tall_height)})
        page.wait_for_timeout(900)
    try:
        page.screenshot(path=str(path))
    finally:
        if tall_height:
            page.set_viewport_size(VIEWPORT)
            page.wait_for_timeout(500)
    report.screenshots.append(str(path.relative_to(ROOT)).replace("\\", "/"))


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------
def scenario_sidebar_and_home(page: Any, report: Report) -> None:
    report.section("1 - First load, sidebar & designer credit")
    page.wait_for_selector('[data-testid="stSidebar"] [data-testid="stRadio"]', timeout=60000)
    wait_idle(page, settle=700)

    nav_options = [t.strip() for t in page.locator('[data-testid="stSidebar"] [data-testid="stRadioOption"]').all_inner_texts()]
    report.evidence["nav_options"] = nav_options
    report.check("Navigation pane exposes only Text Analysis and Batch Analysis", nav_options == ["Text Analysis", "Batch Analysis"], nav_options)

    sidebar_text = page.locator('[data-testid="stSidebar"]').inner_text()
    report.evidence["sidebar_text"] = sidebar_text
    report.check("Designer credit is present in the sidebar", DESIGNER_CREDIT in sidebar_text, sidebar_text.replace("\n", " | "))
    bold_weight = page.evaluate(
        """() => {
            const el = document.querySelector('.sa-brand-credit');
            if (!el) return {found: false};
            const cs = getComputedStyle(el);
            return {found: true, text: el.innerText.trim(), weight: parseInt(cs.fontWeight, 10) || 0, family: cs.fontFamily, color: cs.color};
        }"""
    )
    report.evidence["credit_style"] = bold_weight
    report.check("Designer credit is styled bold (font-weight >= 700)", bool(bold_weight.get("found")) and bold_weight.get("weight", 0) >= 700, bold_weight)
    report.check("Designer credit contains all three names", all(n in sidebar_text for n in ("Parsa Karamali", "Zahra Ghasemi", "Sara Abbassi Raheli")), "")

    present_removed = [label for label in REMOVED_NAV_LABELS if label.lower() in sidebar_text.lower()]
    report.check("Removed workspace stats, footer and old sections are absent from the sidebar", not present_removed, present_removed)

    hero_title = page.locator(".hero-title").first.inner_text().strip()
    report.evidence["landing_hero"] = hero_title
    report.check("Landing section is Text Analysis", hero_title == "Text Analysis", hero_title)
    report.check("Empty state is shown before any analysis", page.get_by_text("No sentence analysed yet").first.is_visible(), "")
    shot(page, report, "e2e_01_first_load.png")


def scenario_text_analysis(page: Any, report: Report, tmp: Path) -> None:
    report.section("2 - Text Analysis")
    goto(page, "Text Analysis", "Enter a review sentence")

    textarea = page.locator(".st-key-single_text textarea").first

    def chip_value() -> str:
        return textarea.input_value()

    for attempt in range(4):
        if chip_value() == EXAMPLE_NEGATION:
            break
        page.locator(".st-key-example_chip_Negation button").first.click()
        try:
            wait_until(lambda: chip_value() == EXAMPLE_NEGATION, timeout=10, what="negation sentence in textarea")
            break
        except Timeout:
            wait_idle(page, settle=600)
    value = chip_value()
    report.check("Example chip loads the negation sentence", value == EXAMPLE_NEGATION, value)

    analyze_btn = page.locator(".st-key-analyze_single button").first
    wait_until(lambda: analyze_btn.is_enabled(), timeout=15, what="Analyze button enabled")
    analyze_btn.scroll_into_view_if_needed()
    analyze_btn.click()
    # Note: the helper copy also says "Extracted triplets", so wait for actual result cards.
    wait_until(
        lambda: page.locator(".triplet-card").filter(visible=True).count() >= 2,
        timeout=40000,
        what="2 triplet result cards",
    )
    wait_idle(page, settle=900)

    m = metrics_map(page)
    report.evidence["text_metrics"] = m
    report.check("Analyze returns 2 triplets", m.get("Triplets") == "2", m)
    report.check("Analyze resolves 2 aspects", m.get("Aspects") == "2", m.get("Aspects"))
    report.check("Dominant sentiment is Negative", m.get("Dominant sentiment") == "Negative", m.get("Dominant sentiment"))

    cards_lower = " ".join(page.locator(".triplet-card").all_inner_texts()).lower()
    for needle in ("keyboard", "comfortable", "trackpad", "responsive", "negative", "noun-verb-adjective"):
        report.check(f"Triplet card shows '{needle}'", needle in cards_lower, "")
    neg_badges = page.locator(".triplet-card .badge-negated").count()
    report.check("Both triplets are flagged as negated", neg_badges == 2, f"badges={neg_badges}")

    open_expander(page, "Triplet table & downloads")
    csv_name, csv_data = download(page, "dl_text_csv", tmp)
    json_name, json_data = download(page, "dl_text_json", tmp)
    fields, rows = csv_rows(csv_data)
    report.check("Text CSV filename and columns", csv_name == "sp_absa_text_triplets.csv" and {"aspect", "attribute", "sentiment", "score", "pattern"} <= set(fields), f"{csv_name} / {fields}")
    report.check("Text CSV has 2 triplet rows", len(rows) == 2, f"{len(rows)} rows")
    csv_blob = csv_data.decode("utf-8-sig").lower()
    report.check("Text CSV contains the keyboard/comfortable/negative evidence", "keyboard" in csv_blob and "comfortable" in csv_blob and "negative" in csv_blob, "")
    payload = json.loads(json_data.decode("utf-8"))
    report.check("Text JSON payload matches the run", json_name == "sp_absa_text_triplets.json" and payload.get("triplet_count") == 2 and len(payload.get("triplets", [])) == 2 and payload.get("sentence") == EXAMPLE_NEGATION, f"{json_name} count={payload.get('triplet_count')}")
    report.evidence["text_download"] = {"csv_rows": len(rows), "json_triplets": payload.get("triplet_count")}
    open_expander(page, "Triplet table & downloads")

    shot(page, report, "e2e_02_text_analysis.png", tall_height=2100)

    textarea = page.locator(".st-key-single_text textarea").first
    textarea.fill(NO_MATCH_SENTENCE)
    page.wait_for_timeout(300)
    click_key_button(page, "analyze_single")
    wait_visible_text(page, "No triplet matched this sentence.", timeout=30000)
    wait_idle(page, settle=600)
    m = metrics_map(page)
    report.check("No-match sentence returns 0 triplets with an honest empty state", m.get("Triplets") == "0", m.get("Triplets"))

    open_expander(page, "Recent analyses in this session")
    click_key_button(page, "clear_single_runs")
    wait_idle(page, settle=800)
    wait_visible_text(page, "No sentence analysed yet", timeout=20000)
    report.check("Clearing Text Analysis runs restores the empty state", page.get_by_text("No sentence analysed yet").first.is_visible(), "")


def scenario_batch(page: Any, report: Report, tmp: Path) -> None:
    report.section("3 - Batch Analysis")
    goto(page, "Batch Analysis", "Upload reviews or use the template")

    # 14-sentence template
    click_key_button(page, "run_template_batch")
    wait_visible_text(page, "Source: Batch upload: template.csv", timeout=30000)
    wait_idle(page, settle=700)
    m = metrics_map(page)
    report.evidence["batch_template_metrics"] = m
    report.check("Template batch processes 14 sentences", m.get("Sentences processed") == "14", m)
    report.check("Template batch extracts 14 triplets", m.get("Triplets extracted") == "14", m.get("Triplets extracted"))
    report.check("Template batch sentence coverage is 100%", m.get("Sentence coverage") == "100%", m.get("Sentence coverage"))
    chart_count = count_charts(page, minimum=2)
    chart_titles = [t.strip() for t in page.locator(".sa-chart .sa-chart-title").all_inner_texts()]
    report.evidence["chart_titles"] = chart_titles
    report.check(
        "Batch pattern and sentiment charts rendered",
        chart_count >= 2 and {"Pattern coverage", "Sentiment mix"} <= set(chart_titles),
        f"{chart_count} chart(s): {chart_titles}",
    )
    donut_slices = page.locator(".sa-chart svg.sa-donut circle[data-sentiment]").count()
    report.check("Sentiment donut has live SVG segments", donut_slices >= 1, f"{donut_slices} segment(s)")

    csv_name, csv_data = download(page, "dl_batch_csv", tmp)
    json_name, json_data = download(page, "dl_batch_json", tmp)
    per_name, per_data = download(page, "dl_batch_per_csv", tmp)
    _, rows = csv_rows(csv_data)
    per_fields, per_rows = csv_rows(per_data)
    payload = json.loads(json_data.decode("utf-8"))
    pattern_counts = Counter(r.get("pattern", "") for r in rows)
    report.evidence["template_batch"] = {
        "triplets": len(rows),
        "sentences": len(per_rows),
        "patterns": dict(pattern_counts),
        "sentiments": dict(Counter(r.get("sentiment", "") for r in rows)),
    }
    valid_patterns = {"Noun-Verb-Adjective", "Verb-Adjective-Noun", "Verbless Fragment", "Conjoined Attributes", "Noun-Verb-Adverb", "Verb-Object Relation"}
    report.check("Template CSV download has 14 rows and valid patterns", csv_name == "sp_absa_batch_triplets.csv" and len(rows) == 14 and set(pattern_counts) <= valid_patterns, f"{csv_name} / {len(rows)} rows / {dict(pattern_counts)}")
    report.check("Template per-sentence CSV has 14 rows", per_name == "sp_absa_batch_per_sentence.csv" and len(per_rows) == 14 and "triplet_count" in per_fields, f"{per_name} / {len(per_rows)} rows")
    report.check("Template JSON payload is consistent", json_name == "sp_absa_batch_results.json" and payload.get("sentences_processed") == 14 and payload.get("triplet_count") == 14 and payload.get("source") == "Batch upload: template.csv", f"sentences={payload.get('sentences_processed')} triplets={payload.get('triplet_count')}")
    shot(page, report, "e2e_03_batch_template.png", tall_height=2100)

    # CSV upload: 5 non-empty sentences among 6 rows, detect 'text' among id/text/extra
    csv_path = tmp / "e2e_upload.csv"
    lines = ["id,text,extra"]
    for i, sentence in enumerate(CSV_SENTENCES, start=1):
        lines.append(f'{i},"{sentence}",row{i}')
    lines.append("6,,empty")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    uploader = page.locator('.st-key-batch_uploader input[type="file"]').first
    uploader.set_input_files(str(csv_path))
    wait_until(lambda: "e2e_upload.csv" in page.locator(".st-key-batch_uploader").inner_text(), timeout=20000, what="uploaded CSV to appear")
    wait_idle(page, settle=600)
    click_key_button(page, "run_upload_batch")
    wait_visible_text(page, "Source: Batch upload: e2e_upload.csv", timeout=30000)
    wait_idle(page, settle=700)
    m = metrics_map(page)
    report.evidence["batch_csv_metrics"] = m
    report.check("CSV upload processes 5 non-empty sentences from 6 rows", m.get("Sentences processed") == "5", m)
    report.check("CSV upload extracts 9 triplets", m.get("Triplets extracted") == "9", m.get("Triplets extracted"))
    callouts = " ".join(page.locator(".callout").all_inner_texts())
    report.check("CSV read callout names the detected 'text' column", "text" in callouts, callouts[:180])
    _, csv2 = download(page, "dl_batch_csv", tmp)
    _, json2 = download(page, "dl_batch_json", tmp)
    _, rows2 = csv_rows(csv2)
    payload2 = json.loads(json2.decode("utf-8"))
    report.check("CSV upload downloads match 9 triplets / 5 sentences", len(rows2) == 9 and payload2.get("triplet_count") == 9 and payload2.get("sentences_processed") == 5, f"csv={len(rows2)} json={payload2.get('triplet_count')}")
    file_info2 = payload2.get("file_info", {})
    report.check("CSV upload file_info records CSV, column and rows_used", file_info2.get("format") == "CSV" and file_info2.get("column") == "text" and file_info2.get("rows_used") == 5, file_info2)
    shot(page, report, "e2e_04_batch_csv.png", tall_height=1900)

    # TXT upload: 3 non-empty sentences + blank line
    txt_path = tmp / "e2e_upload.txt"
    txt_path.write_text("\n".join(TXT_SENTENCES) + "\n\n", encoding="utf-8")
    uploader = page.locator('.st-key-batch_uploader input[type="file"]').first
    uploader.set_input_files(str(txt_path))
    wait_until(lambda: "e2e_upload.txt" in page.locator(".st-key-batch_uploader").inner_text(), timeout=20000, what="uploaded TXT to appear")
    wait_idle(page, settle=600)
    click_key_button(page, "run_upload_batch")
    wait_visible_text(page, "Source: Batch upload: e2e_upload.txt", timeout=30000)
    wait_idle(page, settle=700)
    m = metrics_map(page)
    report.evidence["batch_txt_metrics"] = m
    report.check("TXT upload processes 3 sentences", m.get("Sentences processed") == "3", m)
    report.check("TXT upload extracts 7 triplets", m.get("Triplets extracted") == "7", m.get("Triplets extracted"))
    _, csv3 = download(page, "dl_batch_csv", tmp)
    _, json3 = download(page, "dl_batch_json", tmp)
    _, rows3 = csv_rows(csv3)
    payload3 = json.loads(json3.decode("utf-8"))
    file_info3 = payload3.get("file_info", {})
    report.check("TXT upload JSON records TXT format, 3 sentences and 7 triplets", file_info3.get("format") == "TXT" and payload3.get("sentences_processed") == 3 and payload3.get("triplet_count") == 7, {"file_info": file_info3, "triplets": payload3.get("triplet_count")})
    report.check("TXT upload CSV has 7 rows", len(rows3) == 7, f"{len(rows3)} rows")
    shot(page, report, "e2e_05_batch_txt.png", tall_height=1900)

    # Clear batch results
    click_key_button(page, "clear_batch", settle=700)
    wait_visible_text(page, "No batch results yet", timeout=20000)
    report.check("Clearing batch results restores the empty state", page.get_by_text("No batch results yet").first.is_visible(), "")
    shot(page, report, "e2e_06_batch_cleared.png")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL, help="Dashboard URL to test (local or public).")
    parser.add_argument("--chrome", default=os.environ.get("CHROME_PATH"), help="Path to Chrome/Chromium.")
    parser.add_argument("--headed", action="store_true", help="Show the browser window.")
    parser.add_argument("--report", default=None, help="Optional report path (default: outputs/ui_smoke_report.json).")
    args = parser.parse_args()

    url = args.url.rstrip("/") + "/"
    is_local = any(host in args.url for host in ("localhost", "127.0.0.1"))
    server = ensure_server(args.url) if is_local else None

    from playwright.sync_api import sync_playwright

    chrome = find_chrome(args.chrome)
    report = Report(args.url, f"Chromium (Playwright) {chrome or 'bundled'}")
    started = time.time()
    try:
        with sync_playwright() as p:
            launch_kwargs: Dict[str, Any] = {
                "headless": not args.headed,
                # Some networks reset UDP/443 (HTTP/3), which shows up as transient
                # ERR_QUIC_PROTOCOL_ERRORs when loading dynamic JS chunks; run the
                # smoke test over TCP for deterministic asset loading.
                "args": ["--disable-dev-shm-usage", "--disable-quic"],
            }
            if chrome:
                launch_kwargs["executable_path"] = chrome
            browser = p.chromium.launch(**launch_kwargs)
            context = browser.new_context(viewport=VIEWPORT, accept_downloads=True)
            page = context.new_page()
            page.set_default_timeout(30000)

            def on_console(msg: Any) -> None:
                if msg.type == "error":
                    report.console_errors.append(msg.text[:400])

            page.on("console", on_console)
            page.on("pageerror", lambda err: report.console_errors.append(f"PAGEERROR: {err}"[:400]))

            page.goto(url, wait_until="domcontentloaded", timeout=90000)
            with tempfile.TemporaryDirectory(prefix="sp_absa_e2e_") as tmp_dir:
                tmp = Path(tmp_dir)
                scenario_sidebar_and_home(page, report)
                scenario_text_analysis(page, report, tmp)
                scenario_batch(page, report, tmp)
            report.check("No browser console or page errors", not report.console_errors, report.console_errors[:3])
            browser.close()
    finally:
        if server is not None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except Exception:  # noqa: BLE001
                server.kill()

    elapsed = time.time() - started
    payload = report.to_dict(elapsed)
    report_path = Path(args.report) if args.report else REPORT_PATH
    if not report_path.is_absolute():
        report_path = ROOT / report_path
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n{payload['passed']}/{payload['total_checks']} checks passed in {elapsed:.1f}s | failed={payload['failed']} | console_errors={len(report.console_errors)}")
    print(f"Report: {report_path}")
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
