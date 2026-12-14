from __future__ import annotations

import contextlib
from datetime import UTC, datetime
from pathlib import Path

from playwright.async_api import BrowserContext, async_playwright
from playwright.async_api import Error as PlaywrightError
from pydantic import BaseModel

from fair_eval.config import EvalConfig, ReferenceUrlSpec
from fair_eval.io_utils import atomic_write_json, atomic_write_text, ensure_within_dir

_CHALLENGE_MARKERS = (
    "verify you are human",
    "just a moment",
    "checking your browser",
    "captcha",
    "access denied",
    "sign in to continue",
    "please log in",
)

_EXTRACT_TEXT_JS = """() => {
    const txt = document.body ? document.body.innerText : '';
    const svgTexts = Array.from(document.querySelectorAll('svg text'))
        .map(el => el.textContent.trim()).filter(Boolean);
    return svgTexts.length
        ? txt + '\\n\\n[SVG Text Nodes]\\n' + svgTexts.join(' | ')
        : txt;
}"""


class ReferenceCaptureMeta(BaseModel):
    """Metadata describing a single captured reference URL snapshot."""

    id: str
    url: str
    description: str
    captured_at: str
    http_status: int | None
    title: str | None
    warning: str | None
    viewport_png: str
    full_png: str
    text_file: str


def detect_page_warning(status: int | None, title: str | None, text: str) -> str | None:
    """Return a diagnostic warning when a reference page appears gated or errored."""
    reasons: list[str] = []
    if status is None:
        reasons.append("No HTTP status recorded")
    elif status >= 400:
        reasons.append(f"HTTP {status} response")
    combined = f"{title or ''}\n{text[:2000]}".lower()
    if any(marker in combined for marker in _CHALLENGE_MARKERS):
        reasons.append("Possible bot/login wall detected; review screenshot or add manual_notes.md")
    return "; ".join(reasons) if reasons else None


def _ref_filenames(ref_id: str) -> tuple[str, str, str, str]:
    prefix = f"ref-{ref_id}"
    return (
        f"{prefix}-meta.json",
        f"{prefix}-viewport.png",
        f"{prefix}-full.png",
        f"{prefix}-text.txt",
    )


def _load_cached_meta(ref_dir: Path, ref_id: str) -> ReferenceCaptureMeta | None:
    meta_name, vp_name, full_name, txt_name = _ref_filenames(ref_id)
    meta_path = ref_dir / meta_name
    if (
        meta_path.exists()
        and (ref_dir / vp_name).exists()
        and (ref_dir / full_name).exists()
        and (ref_dir / txt_name).exists()
    ):
        return ReferenceCaptureMeta.model_validate_json(meta_path.read_text(encoding="utf-8"))
    return None


async def _capture_single_reference(
    context: BrowserContext,
    ref: ReferenceUrlSpec,
    ref_dir: Path,
) -> ReferenceCaptureMeta:
    meta_name, vp_name, full_name, txt_name = _ref_filenames(ref.id)
    meta_path = ref_dir / meta_name

    page = await context.new_page()
    try:
        status: int | None = None
        warning_extra: str | None = None
        try:
            response = await page.goto(ref.url, wait_until="domcontentloaded", timeout=30000)
            status = response.status if response else None
            with contextlib.suppress(PlaywrightError):
                await page.wait_for_load_state("networkidle", timeout=15000)
            await page.wait_for_timeout(2000)
        except PlaywrightError as exc:
            warning_extra = f"Navigation warning: {exc}"

        await page.screenshot(path=str(ref_dir / vp_name))
        try:
            await page.screenshot(path=str(ref_dir / full_name), full_page=True)
        except PlaywrightError:
            await page.screenshot(path=str(ref_dir / full_name))

        title = await page.title()
        body_text = await page.evaluate(_EXTRACT_TEXT_JS)
        atomic_write_text(ref_dir / txt_name, body_text or "")

        warning = detect_page_warning(status, title, body_text or "")
        if warning_extra:
            warning = f"{warning_extra}; {warning}" if warning else warning_extra

        meta = ReferenceCaptureMeta(
            id=ref.id,
            url=ref.url,
            description=ref.description,
            captured_at=datetime.now(UTC).astimezone().isoformat(),
            http_status=status,
            title=title,
            warning=warning,
            viewport_png=vp_name,
            full_png=full_name,
            text_file=txt_name,
        )
        atomic_write_json(meta_path, meta.model_dump())
        return meta
    finally:
        await page.close()


async def prepare_eval_references(
    eval_cfg: EvalConfig,
    output_dir: Path,
    force: bool = False,
) -> list[ReferenceCaptureMeta]:
    """Capture Playwright snapshots and text for an eval's reference URLs."""
    if not eval_cfg.reference_urls:
        return []

    ref_dir = ensure_within_dir(output_dir / "_references" / eval_cfg.slug, output_dir)
    ref_dir.mkdir(parents=True, exist_ok=True)

    cached_by_id: dict[str, ReferenceCaptureMeta] = {}
    if not force:
        for ref in eval_cfg.reference_urls:
            cached = _load_cached_meta(ref_dir, ref.id)
            if cached is not None:
                cached_by_id[ref.id] = cached

    if len(cached_by_id) == len(eval_cfg.reference_urls):
        return [cached_by_id[ref.id] for ref in eval_cfg.reference_urls]

    results: list[ReferenceCaptureMeta] = []
    async with async_playwright() as pw:
        browser = await pw.chromium.launch()
        try:
            context = await browser.new_context(
                viewport={
                    "width": eval_cfg.verify.viewport.width,
                    "height": eval_cfg.verify.viewport.height,
                }
            )
            try:
                for ref in eval_cfg.reference_urls:
                    if ref.id in cached_by_id:
                        results.append(cached_by_id[ref.id])
                        continue
                    results.append(await _capture_single_reference(context, ref, ref_dir))
            finally:
                await context.close()
        finally:
            await browser.close()
    return results


async def prepare_all(
    evals: list[EvalConfig],
    output_dir: Path,
    force: bool = False,
) -> dict[str, list[ReferenceCaptureMeta]]:
    """Capture reference snapshots for all evaluations that specify reference URLs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, list[ReferenceCaptureMeta]] = {}
    for ev in evals:
        if ev.reference_urls:
            out[ev.slug] = await prepare_eval_references(ev, output_dir, force=force)
    return out
