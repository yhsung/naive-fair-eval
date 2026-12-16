from __future__ import annotations

import contextlib
import logging
import tempfile
import threading
import urllib.parse
from datetime import UTC, datetime
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageStat
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import async_playwright
from pydantic import BaseModel, ValidationError

from fair_eval.config import EvalConfig, ModelSpec
from fair_eval.io_utils import atomic_write_json, ensure_within_dir, iter_safe_pair_files

logger = logging.getLogger(__name__)
_GOTO_TIMEOUT_MS = 20_000


class PageVerifyResult(BaseModel):
    path: str
    title: str
    console_errors: list[str]
    page_errors: list[str]
    failed_requests: list[str]
    blank_screen: bool
    dom_metrics: dict[str, Any]
    interaction_diff_ratio: float | None = None
    tooltip_detected: bool | None = None
    screenshots: dict[str, str]


class VerifyResult(BaseModel):
    schema_version: int = 1
    profile: str
    verified_at: str
    expected_html_count: int
    found_html_count: int
    keyword_matches: dict[str, str | None]
    passed: bool
    skipped: bool = False
    skip_reason: str | None = None
    summary_errors: list[str]
    pages: list[PageVerifyResult]
    suite_verify: dict[str, Any] | None = None


def _now_iso() -> str:
    return datetime.now(UTC).astimezone().isoformat()


def _is_blocked_path(raw_path: str) -> bool:
    """Return True if any decoded URL path segment targets '.fair-eval'."""
    parsed = urllib.parse.unquote(urllib.parse.urlsplit(raw_path).path)
    parts = [p for p in parsed.split("/") if p]
    return any(p.lower() == ".fair-eval" for p in parts)


class _IsolatedStaticHandler(SimpleHTTPRequestHandler):
    """Static HTTP handler that blocks access to '.fair-eval' and symlink escapes."""

    def _blocked_sentinel(self) -> str:
        return str(Path(self.directory) / "__blocked__" / ".fair-eval")

    def _is_safe_local_path(self, candidate: Path) -> bool:
        try:
            root_resolved = Path(self.directory).resolve()
            resolved = candidate.resolve()
            rel = resolved.relative_to(root_resolved)
        except (OSError, RuntimeError, ValueError):
            return False
        return not any(part.lower() == ".fair-eval" for part in rel.parts)

    def translate_path(self, path: str) -> str:
        if _is_blocked_path(path):
            return self._blocked_sentinel()
        translated = super().translate_path(path)
        if not self._is_safe_local_path(Path(translated)):
            return self._blocked_sentinel()
        return translated

    def send_head(self):
        if _is_blocked_path(self.path):
            self.send_error(404, "Not found")
            return None
        translated_path = Path(super().translate_path(self.path))
        if not self._is_safe_local_path(translated_path):
            self.send_error(404, "Not found")
            return None
        if translated_path.is_dir():
            for index in self.index_pages:
                idx_path = translated_path / index
                if idx_path.is_file() or idx_path.is_symlink():
                    if not self._is_safe_local_path(idx_path):
                        self.send_error(404, "Not found")
                        return None
                    break
        return super().send_head()

    def log_message(self, format: str, *args: Any) -> None:
        pass


def start_isolated_http_server(root_dir: Path) -> tuple[ThreadingHTTPServer, int]:
    """Start a daemon ThreadingHTTPServer bound to 127.0.0.1:0 serving root_dir."""
    handler = partial(_IsolatedStaticHandler, directory=str(root_dir))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


def discover_html_files(pair_dir: Path) -> list[Path]:
    """Discover non-metadata HTML files under pair_dir sorted by relative POSIX path."""
    return [
        p
        for p, _ in iter_safe_pair_files(pair_dir)
        if p.suffix.lower() in {".html", ".htm"}
    ]


def match_keywords(
    html_paths: list[Path], pair_dir: Path, keywords: list[str]
) -> dict[str, str | None]:
    """Match expected keywords against HTML filenames first, then page contents."""
    matches: dict[str, str | None] = {kw: None for kw in keywords}
    if not keywords:
        return matches
    contents: dict[Path, str] = {}
    for p in html_paths:
        rel = p.relative_to(pair_dir).as_posix().lower()
        body = p.read_text(encoding="utf-8", errors="replace").lower()[:20000]
        contents[p] = f"{rel}\n{body}"

    used: set[Path] = set()
    for kw in keywords:
        kw_low = kw.lower()
        # First pass: prefer distinct files matching by relative path/filename
        for p in html_paths:
            if p not in used and kw_low in p.relative_to(pair_dir).as_posix().lower():
                matches[kw] = p.relative_to(pair_dir).as_posix()
                used.add(p)
                break
        if matches[kw] is not None:
            continue
        # Second pass: fall back to content/title match (allows multi-topic single HTML)
        for p in html_paths:
            if kw_low in contents[p]:
                matches[kw] = p.relative_to(pair_dir).as_posix()
                break
    return matches


def compute_blank_screen(image_path: Path, text_length: int, media_count: int) -> bool:
    """Return True if screenshot luminance is uniform and DOM has no text or media."""
    with Image.open(image_path) as img:
        gray = img.convert("L")
        stddev = ImageStat.Stat(gray).stddev[0]
    return stddev < 1.0 and text_length == 0 and media_count == 0


def compute_image_diff_ratio(img_a: Path, img_b: Path) -> float:
    """Compute fraction of pixels whose luminance changed by more than 4 levels."""
    with Image.open(img_a) as a_raw, Image.open(img_b) as b_raw:
        a = a_raw.convert("RGB")
        b = b_raw.convert("RGB")
        if a.size != b.size:
            b = b.resize(a.size)
        diff = ImageChops.difference(a, b)
        hist = diff.convert("L").histogram()
        total = sum(hist)
        if total == 0:
            return 0.0
        # Fraction of pixels with luminance delta > 4
        changed = sum(hist[5:])
        return round(changed / total, 5)


def _safe_stem(rel_path: str) -> str:
    return rel_path.replace("/", "__").rsplit(".", 1)[0]


async def _run_arcade_probe(
    page: Any,
    pair_dir: Path,
    stem: str,
    init_abs: Path,
    canvas_count: int,
    shots: dict[str, str],
) -> float:
    with contextlib.suppress(PlaywrightError):
        start_btn = page.locator(
            "button:has-text('Start'), button:has-text('Play'), button:has-text('開始')"
        ).first
        if await start_btn.count() > 0 and await start_btn.is_visible():
            await start_btn.click(timeout=1500)
        elif canvas_count > 0:
            await page.locator("canvas").first.click(timeout=1500)

    for key in ("ArrowRight", "ArrowDown", "Space"):
        await page.keyboard.press(key)
        await page.wait_for_timeout(150)
    await page.wait_for_timeout(400)

    after_rel = f".fair-eval/screenshots/{stem}-after-input.png"
    after_abs = pair_dir / after_rel
    await page.screenshot(path=str(after_abs))
    shots["after_input"] = after_rel
    return compute_image_diff_ratio(init_abs, after_abs)


async def _run_data_chart_probe(
    page: Any,
    pair_dir: Path,
    stem: str,
    init_abs: Path,
    shots: dict[str, str],
) -> bool:
    full_rel = f".fair-eval/screenshots/{stem}-full.png"
    full_abs = pair_dir / full_rel
    try:
        await page.screenshot(path=str(full_abs), full_page=True)
    except PlaywrightError:
        await page.screenshot(path=str(full_abs))
    shots["full"] = full_rel

    chart_box = await page.evaluate(
        """() => {
            const candidates = Array.from(document.querySelectorAll('svg, canvas'));
            let best = null;
            let bestArea = 0;
            for (const el of candidates) {
                const rect = el.getBoundingClientRect();
                if (rect.width > 10 && rect.height > 10) {
                    const area = rect.width * rect.height;
                    if (area > bestArea) {
                        bestArea = area;
                        best = el;
                    }
                }
            }
            if (!best) return null;
            best.scrollIntoView({block: 'center', inline: 'center'});
            const r = best.getBoundingClientRect();
            return {x: r.left, y: r.top, w: r.width, h: r.height};
        }"""
    )
    hovered = False
    hover_rel = f".fair-eval/screenshots/{stem}-hover.png"
    hover_abs = pair_dir / hover_rel
    with tempfile.TemporaryDirectory(prefix="fair-eval-hover-") as tmp_dir:
        baseline_abs = init_abs
        if chart_box and chart_box["w"] > 10 and chart_box["h"] > 10:
            baseline_abs = Path(tmp_dir) / "pre-hover.png"
            await page.screenshot(path=str(baseline_abs))
            before_text = await page.evaluate(
                "() => document.body ? document.body.innerText : ''"
            )
            for fx, fy in ((0.5, 0.5), (0.35, 0.4), (0.65, 0.6)):
                hx = chart_box["x"] + chart_box["w"] * fx
                hy = chart_box["y"] + chart_box["h"] * fy
                await page.mouse.move(hx, hy)
                await page.wait_for_timeout(200)
                after_text = await page.evaluate(
                    "() => document.body ? document.body.innerText : ''"
                )
                if after_text != before_text:
                    hovered = True
                    break
        await page.screenshot(path=str(hover_abs))
        shots["hover"] = hover_rel
        return hovered or (compute_image_diff_ratio(baseline_abs, hover_abs) > 0.0005)


async def _verify_single_page(
    browser: Any,
    port: int,
    pair_dir: Path,
    html_path: Path,
    eval_cfg: EvalConfig,
) -> PageVerifyResult:
    rel = html_path.relative_to(pair_dir).as_posix()
    stem = _safe_stem(rel)
    url = f"http://127.0.0.1:{port}/{urllib.parse.quote(rel)}"

    context = await browser.new_context(
        viewport={
            "width": eval_cfg.verify.viewport.width,
            "height": eval_cfg.verify.viewport.height,
        }
    )
    try:
        page = await context.new_page()
        console_errors: list[str] = []
        page_errors: list[str] = []
        failed_requests: list[str] = []
        local_prefix = f"http://127.0.0.1:{port}"

        page.on(
            "console",
            lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
        )
        page.on("pageerror", lambda err: page_errors.append(str(err)))
        page.on(
            "requestfailed",
            lambda req: (
                failed_requests.append(f"FAILED {req.url}")
                if req.url.startswith(local_prefix)
                else None
            ),
        )
        page.on(
            "response",
            lambda resp: (
                failed_requests.append(f"HTTP {resp.status} {resp.url}")
                if resp.status >= 400 and resp.url.startswith(local_prefix)
                else None
            ),
        )

        title = ""
        metrics: dict[str, Any] = {}
        blank = True
        shots: dict[str, str] = {}
        diff_ratio: float | None = None
        tooltip_detected: bool | None = None

        try:
            await page.goto(url, wait_until="domcontentloaded", timeout=_GOTO_TIMEOUT_MS)
            await page.wait_for_timeout(800)

            init_rel = f".fair-eval/screenshots/{stem}-initial.png"
            init_abs = pair_dir / init_rel
            await page.screenshot(path=str(init_abs))
            shots["initial"] = init_rel

            title = await page.title()
            metrics = await page.evaluate(
                """() => ({
                    canvas_count: document.querySelectorAll('canvas').length,
                    svg_count: document.querySelectorAll('svg').length,
                    text_length: (document.body ? document.body.innerText.trim() : '').length,
                })"""
            )
            blank = compute_blank_screen(
                init_abs,
                metrics["text_length"],
                metrics["canvas_count"] + metrics["svg_count"],
            )

            if eval_cfg.verify.profile == "arcade_games":
                diff_ratio = await _run_arcade_probe(
                    page, pair_dir, stem, init_abs, metrics["canvas_count"], shots
                )
            elif eval_cfg.verify.profile == "data_chart":
                tooltip_detected = await _run_data_chart_probe(
                    page, pair_dir, stem, init_abs, shots
                )
        except PlaywrightError as exc:
            logger.warning("Playwright error verifying %s: %s", rel, exc)
            page_errors.append(f"Playwright error: {exc}")

        return PageVerifyResult(
            path=rel,
            title=title,
            console_errors=console_errors,
            page_errors=page_errors,
            failed_requests=failed_requests,
            blank_screen=blank,
            dom_metrics=metrics,
            interaction_diff_ratio=diff_ratio,
            tooltip_detected=tooltip_detected,
            screenshots=shots,
        )
    finally:
        await context.close()


async def verify_candidate(
    model_slug: str,
    eval_cfg: EvalConfig,
    output_dir: Path,
    force: bool = False,
) -> tuple[VerifyResult, bool]:
    """Verify generated HTML artifacts for a (model, eval) candidate pair."""
    pair_dir = ensure_within_dir(output_dir / model_slug / eval_cfg.slug, output_dir)
    meta_dir = pair_dir / ".fair-eval"
    run_json_path = meta_dir / "run.json"
    verify_json_path = meta_dir / "verify.json"

    if not run_json_path.exists():
        skipped_res = VerifyResult(
            profile=eval_cfg.verify.profile,
            verified_at=_now_iso(),
            expected_html_count=eval_cfg.verify.expected_html_count,
            found_html_count=0,
            keyword_matches={k: None for k in eval_cfg.verify.expected_keywords},
            passed=False,
            skipped=True,
            skip_reason="run.json does not exist",
            summary_errors=["run.json missing"],
            pages=[],
        )
        return skipped_res, True

    if (
        not force
        and verify_json_path.exists()
        and verify_json_path.stat().st_mtime >= run_json_path.stat().st_mtime
    ):
        try:
            existing = VerifyResult.model_validate_json(verify_json_path.read_text(encoding="utf-8"))
            return existing, True
        except (OSError, UnicodeDecodeError, ValidationError) as exc:
            logger.warning("Ignoring corrupt cached %s: %s", verify_json_path, exc)

    html_files = discover_html_files(pair_dir)
    keyword_matches = match_keywords(html_files, pair_dir, eval_cfg.verify.expected_keywords)
    screenshots_dir = meta_dir / "screenshots"
    screenshots_dir.mkdir(parents=True, exist_ok=True)

    if not html_files:
        res = VerifyResult(
            profile=eval_cfg.verify.profile,
            verified_at=_now_iso(),
            expected_html_count=eval_cfg.verify.expected_html_count,
            found_html_count=0,
            keyword_matches=keyword_matches,
            passed=False,
            skipped=True,
            skip_reason="No HTML artifacts generated",
            summary_errors=["No HTML files found in output directory"],
            pages=[],
        )
        atomic_write_json(verify_json_path, res.model_dump())
        return res, False

    server, port = start_isolated_http_server(pair_dir)
    page_results: list[PageVerifyResult] = []
    try:
        async with async_playwright() as pw:
            browser = await pw.chromium.launch()
            try:
                for html_path in html_files:
                    page_results.append(
                        await _verify_single_page(browser, port, pair_dir, html_path, eval_cfg)
                    )
            finally:
                await browser.close()
    finally:
        server.shutdown()
        server.server_close()

    summary_errors: list[str] = []
    if len(html_files) < eval_cfg.verify.expected_html_count:
        summary_errors.append(
            f"Expected at least {eval_cfg.verify.expected_html_count} HTML files, found {len(html_files)}"
        )
    missing_kws = [k for k, v in keyword_matches.items() if v is None]
    if missing_kws:
        summary_errors.append(f"Missing expected keywords: {missing_kws}")
    for p in page_results:
        if p.page_errors:
            summary_errors.append(f"{p.path}: {len(p.page_errors)} uncaught pageerror(s)")
        if p.failed_requests:
            summary_errors.append(f"{p.path}: {len(p.failed_requests)} failed local request(s)")
        if p.blank_screen:
            summary_errors.append(f"{p.path}: blank screen detected")

    result = VerifyResult(
        profile=eval_cfg.verify.profile,
        verified_at=_now_iso(),
        expected_html_count=eval_cfg.verify.expected_html_count,
        found_html_count=len(html_files),
        keyword_matches=keyword_matches,
        passed=len(summary_errors) == 0,
        summary_errors=summary_errors,
        pages=page_results,
    )
    atomic_write_json(verify_json_path, result.model_dump())
    return result, False


async def verify_matrix(
    models: list[ModelSpec],
    evals: list[EvalConfig],
    output_dir: Path,
    force: bool = False,
) -> list[tuple[str, str, VerifyResult, bool]]:
    """Run verification across all (model, eval) pairs sequentially."""
    results: list[tuple[str, str, VerifyResult, bool]] = []
    for m in models:
        for ev in evals:
            res, skipped = await verify_candidate(m.slug, ev, output_dir, force=force)
            results.append((m.slug, ev.slug, res, skipped))
    return results
