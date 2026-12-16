from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import shutil
import signal
import tempfile
import urllib.parse
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import docx
import openpyxl
import pptx
import pypdf
import pypdfium2 as pdfium
from PIL import Image
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import async_playwright
from pydantic import BaseModel, Field

from fair_eval.io_utils import atomic_write_text, ensure_within_dir, iter_safe_pair_files
from fair_eval.verifier import start_isolated_http_server

logger = logging.getLogger(__name__)

MAX_EXTRACTED_CHARS = 40_000
SOFFICE_TIMEOUT_SEC = 60.0
EXCEL_ERROR_TOKENS: tuple[str, ...] = (
    "#REF!",
    "#DIV/0!",
    "#VALUE!",
    "#NAME?",
    "#N/A",
    "#NUM!",
)
OFFICE_RENDER_EXTS = frozenset({".xlsx", ".xlsm", ".docx", ".pptx", ".doc", ".ppt"})
TEXT_EXTS = frozenset(
    {
        ".csv",
        ".tsv",
        ".json",
        ".md",
        ".txt",
        ".py",
        ".sql",
        ".yaml",
        ".yml",
        ".xml",
        ".ipynb",
        ".overpassql",
    }
)
IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp"})
_IGNORED_FILENAMES = frozenset({".ds_store", "thumbs.db"})


class RenderImageMeta(BaseModel):
    source_rel_path: str
    rel_path: str
    page_number: int
    total_pages: int
    truncated_pages: bool = False
    width: int | None = None
    height: int | None = None


class FileInspectResult(BaseModel):
    rel_path: str
    extension: str
    size_bytes: int
    is_primary: bool
    extracted_rel_path: str | None = None
    truncated: bool = False
    page_count: int | None = None
    dimensions: list[int] | None = None
    formula_errors: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    fatal: bool = False
    render_paths: list[str] = Field(default_factory=list)


class TaskVerifyResult(BaseModel):
    schema_version: int = 2
    profile: str = "gdpval_deliverables"
    verified_at: str
    found_deliverable_count: int
    passed: bool
    skipped: bool = False
    skip_reason: str | None = None
    summary_errors: list[str] = Field(default_factory=list)
    files: list[FileInspectResult] = Field(default_factory=list)
    renders: list[RenderImageMeta] = Field(default_factory=list)


def _now_iso() -> str:
    return datetime.now(UTC).astimezone().isoformat()


def find_soffice_bin() -> str | None:
    """Locate LibreOffice `soffice` binary on PATH or Homebrew default location."""
    found = shutil.which("soffice")
    if found:
        return found
    hb = Path("/opt/homebrew/bin/soffice")
    if hb.exists() and os.access(hb, os.X_OK):
        return str(hb)
    return None


def select_page_indices(total_pages: int, max_pages: int) -> list[int]:
    """Return 0-based page indices keeping first N-1 pages and the final page."""
    if total_pages <= 0 or max_pages <= 0:
        return []
    if total_pages <= max_pages:
        return list(range(total_pages))
    if max_pages == 1:
        return [total_pages - 1]
    return [*range(max_pages - 1), total_pages - 1]


def _safe_stem(rel_path: str) -> str:
    cleaned = rel_path.replace("/", "__").replace(" ", "_")
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in cleaned)


def discover_deliverables(task_dir: Path) -> list[tuple[Path, Path, bool]]:
    """Discover deliverable files prioritizing `deliverables/` and skipping OS/temp junk."""
    if not task_dir.is_dir():
        return []
    items: list[tuple[Path, Path, bool]] = []
    for abs_path, rel_path in iter_safe_pair_files(task_dir):
        name_low = rel_path.name.lower()
        if name_low in _IGNORED_FILENAMES or rel_path.name.startswith("~$"):
            continue
        if any(part == "__pycache__" or part.startswith(".git") for part in rel_path.parts):
            continue
        is_primary = bool(rel_path.parts and rel_path.parts[0] == "deliverables")
        items.append((abs_path, rel_path, is_primary))
    items.sort(key=lambda item: (not item[2], item[1].as_posix()))
    return items


async def _kill_proc(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    if os.name == "posix" and proc.pid is not None:
        with contextlib.suppress(ProcessLookupError, OSError):
            os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(ProcessLookupError):
        proc.kill()
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(proc.communicate(), timeout=3.0)


async def _run_soffice_convert(
    src_file: Path,
    out_dir: Path,
    target_format: str,
    *,
    soffice_bin: str,
    semaphore: asyncio.Semaphore,
    timeout_sec: float = SOFFICE_TIMEOUT_SEC,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    expected_ext = f".{target_format.split(':')[0].lower()}"
    async with semaphore:
        with tempfile.TemporaryDirectory(prefix="fair-eval-lo-") as lo_profile:
            profile_uri = Path(lo_profile).resolve().as_uri()
            cmd = [
                soffice_bin,
                "--headless",
                f"-env:UserInstallation={profile_uri}",
                "--convert-to",
                target_format,
                "--outdir",
                str(out_dir),
                str(src_file),
            ]
            spawn_kwargs: dict[str, Any] = {"start_new_session": True} if os.name == "posix" else {}
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                **spawn_kwargs,
            )
            try:
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(), timeout=timeout_sec
                )
            except TimeoutError as exc:
                await _kill_proc(proc)
                raise TimeoutError(
                    f"soffice conversion timed out after {timeout_sec}s for {src_file.name}"
                ) from exc
            except BaseException:
                await _kill_proc(proc)
                raise

            if proc.returncode != 0:
                stderr_txt = stderr_b.decode("utf-8", errors="replace").strip()
                stdout_txt = stdout_b.decode("utf-8", errors="replace").strip()
                detail = stderr_txt or stdout_txt or f"exit code {proc.returncode}"
                raise RuntimeError(f"soffice conversion failed ({proc.returncode}): {detail[:300]}")

    expected = out_dir / f"{src_file.stem}{expected_ext}"
    if expected.exists():
        return expected
    candidates = sorted(out_dir.glob(f"*{expected_ext}"))
    if candidates:
        return candidates[0]
    raise RuntimeError(f"soffice did not produce {expected_ext} output for {src_file.name}")


async def convert_office_to_pdf(
    src_file: Path,
    out_dir: Path,
    *,
    soffice_bin: str,
    semaphore: asyncio.Semaphore,
    timeout_sec: float = SOFFICE_TIMEOUT_SEC,
) -> Path:
    """Convert an Office file into PDF inside `out_dir` using headless LibreOffice."""
    return await _run_soffice_convert(
        src_file,
        out_dir,
        "pdf",
        soffice_bin=soffice_bin,
        semaphore=semaphore,
        timeout_sec=timeout_sec,
    )


async def recalculate_xlsx_cached_values(
    src_file: Path,
    out_dir: Path,
    *,
    soffice_bin: str,
    semaphore: asyncio.Semaphore,
    timeout_sec: float = SOFFICE_TIMEOUT_SEC,
) -> Path | None:
    """Recalculate workbook formulas into a temporary copy via soffice."""
    try:
        return await _run_soffice_convert(
            src_file,
            out_dir,
            "xlsx",
            soffice_bin=soffice_bin,
            semaphore=semaphore,
            timeout_sec=timeout_sec,
        )
    except (OSError, RuntimeError, TimeoutError) as exc:
        logger.debug("xlsx formula recalc fallback failed for %s: %s", src_file.name, exc)
        return None


def render_pdf_to_pngs(
    pdf_path: Path,
    source_rel: str,
    renders_dir: Path,
    renders_rel_prefix: str,
    *,
    max_pages: int = 6,
    dpi: int = 150,
) -> tuple[int, list[RenderImageMeta]]:
    """Render selected pages of `pdf_path` to PNG files and return total page count + metadata."""
    renders_dir.mkdir(parents=True, exist_ok=True)
    stem = _safe_stem(source_rel)
    scale = dpi / 72.0
    metas: list[RenderImageMeta] = []
    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        total_pages = len(pdf)
        indices = select_page_indices(total_pages, max_pages)
        truncated = total_pages > len(indices)
        for idx in indices:
            page = pdf[idx]
            try:
                bitmap = page.render(scale=scale)
                pil_img = bitmap.to_pil()
                try:
                    page_no = idx + 1
                    png_name = f"{stem}-p{page_no:02d}.png"
                    out_png = ensure_within_dir(renders_dir / png_name, renders_dir)
                    pil_img.save(out_png, format="PNG")
                    width, height = pil_img.size
                finally:
                    pil_img.close()
            finally:
                page.close()
            metas.append(
                RenderImageMeta(
                    source_rel_path=source_rel,
                    rel_path=f"{renders_rel_prefix}/{png_name}",
                    page_number=idx + 1,
                    total_pages=total_pages,
                    truncated_pages=truncated,
                    width=width,
                    height=height,
                )
            )
        return total_pages, metas
    finally:
        pdf.close()


def _truncate_markdown(text: str) -> tuple[str, bool]:
    if len(text) <= MAX_EXTRACTED_CHARS:
        return text, False
    notice = (
        f"\n\n...[TRUNCATED after {MAX_EXTRACTED_CHARS} chars; "
        f"original length {len(text)} chars]...\n"
    )
    return text[:MAX_EXTRACTED_CHARS] + notice, True


def _format_cell(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    return str(val).replace("\n", " ").replace("|", "\\|").strip()


def _extract_xlsx_sync(
    src_path: Path,
    values_path: Path,
) -> tuple[str, list[str], bool]:
    wb_formula = openpyxl.load_workbook(src_path, data_only=False, read_only=True)
    wb_value = openpyxl.load_workbook(values_path, data_only=True, read_only=True)
    lines: list[str] = [f"# Workbook: `{src_path.name}`", ""]
    formula_errors: list[str] = []
    needs_recalc = False

    try:
        for sheet_name in wb_formula.sheetnames:
            ws_f = wb_formula[sheet_name]
            ws_v = wb_value[sheet_name] if sheet_name in wb_value.sheetnames else None
            max_r = ws_f.max_row or 0
            max_c = ws_f.max_column or 0
            lines.append(f"## Sheet: `{sheet_name}` ({max_r} rows x {max_c} cols)")
            lines.append("")

            rows_f = list(ws_f.iter_rows(values_only=False))
            rows_v = list(ws_v.iter_rows(values_only=True)) if ws_v is not None else []
            formula_notes: list[str] = []

            for r_idx, row_cells in enumerate(rows_f):
                val_row = rows_v[r_idx] if r_idx < len(rows_v) else ()
                display_row: list[str] = []
                row_has_data = False
                for c_idx, cell in enumerate(row_cells):
                    raw_f = cell.value
                    raw_v = val_row[c_idx] if c_idx < len(val_row) else None
                    coord = getattr(cell, "coordinate", f"R{r_idx + 1}C{c_idx + 1}")
                    is_formula = isinstance(raw_f, str) and raw_f.startswith("=")
                    if is_formula:
                        if raw_v is None:
                            needs_recalc = True
                        formula_notes.append(f"- `{sheet_name}!{coord}`: `{raw_f}` -> `{raw_v}`")
                    for probe in (raw_f, raw_v):
                        if isinstance(probe, str):
                            for err_tok in EXCEL_ERROR_TOKENS:
                                if err_tok in probe:
                                    formula_errors.append(f"{sheet_name}!{coord}: {err_tok}")
                    shown = raw_v if (is_formula and raw_v is not None) else raw_f
                    txt = _format_cell(shown)
                    if txt:
                        row_has_data = True
                    display_row.append(txt)
                if row_has_data:
                    lines.append("| " + " | ".join(display_row) + " |")
            if formula_notes:
                lines.append("")
                lines.append("### Formulas")
                lines.extend(formula_notes[:200])
            lines.append("")
    finally:
        wb_formula.close()
        wb_value.close()

    dedup_errors = list(dict.fromkeys(formula_errors))
    return "\n".join(lines), dedup_errors, needs_recalc


def _extract_docx_sync(src_path: Path) -> str:
    doc = docx.Document(str(src_path))
    lines: list[str] = [f"# Document: `{src_path.name}`", ""]

    header_lines: list[str] = []
    footer_lines: list[str] = []
    for sec in doc.sections:
        for p in sec.header.paragraphs:
            if p.text.strip():
                header_lines.append(p.text.strip())
        for p in sec.footer.paragraphs:
            if p.text.strip():
                footer_lines.append(p.text.strip())

    if header_lines:
        lines.append("## Headers")
        lines.extend(dict.fromkeys(header_lines))
        lines.append("")

    lines.append("## Body")
    for p in doc.paragraphs:
        txt = p.text.strip()
        if not txt:
            continue
        style_name = (p.style.name or "").lower() if p.style else ""
        if style_name.startswith("heading"):
            suffix = "".join(ch for ch in style_name if ch.isdigit())
            level = min(max(int(suffix) if suffix else 2, 1), 4)
            lines.append(f"{'#' * (level + 1)} {txt}")
        else:
            lines.append(txt)
        lines.append("")

    for t_idx, tbl in enumerate(doc.tables, start=1):
        lines.append(f"### Table {t_idx}")
        for row in tbl.rows:
            cells = [_format_cell(c.text) for c in row.cells]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    if footer_lines:
        lines.append("## Footers")
        lines.extend(dict.fromkeys(footer_lines))
        lines.append("")

    return "\n".join(lines)


def _extract_pptx_sync(src_path: Path) -> tuple[str, int]:
    prs = pptx.Presentation(str(src_path))
    lines: list[str] = [
        f"# Presentation: `{src_path.name}` ({len(prs.slides)} slides)",
        "",
    ]
    for idx, slide in enumerate(prs.slides, start=1):
        title_shape = slide.shapes.title
        title_txt = ""
        if title_shape and title_shape.has_text_frame:
            title_txt = title_shape.text_frame.text.strip()
        lines.append(f"## Slide {idx}" + (f": {title_txt}" if title_txt else ""))
        for shape in slide.shapes:
            if title_shape is not None and shape == title_shape:
                continue
            if getattr(shape, "has_text_frame", False) and shape.has_text_frame:
                txt = shape.text_frame.text.strip()
                if txt:
                    lines.append(txt)
            if getattr(shape, "has_table", False) and shape.has_table:
                for row in shape.table.rows:
                    cells = [_format_cell(c.text) for c in row.cells]
                    lines.append("| " + " | ".join(cells) + " |")
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                lines.append(f"\n**Speaker Notes:** {notes}")
        lines.append("")
    return "\n".join(lines), len(prs.slides)


def _extract_pdf_sync(src_path: Path) -> tuple[str, int]:
    reader = pypdf.PdfReader(str(src_path))
    total = len(reader.pages)
    lines: list[str] = [f"# PDF: `{src_path.name}` ({total} pages)", ""]
    for idx, page in enumerate(reader.pages, start=1):
        txt = (page.extract_text() or "").strip()
        lines.append(f"## Page {idx}")
        lines.append(txt if txt else "[No extractable text / scanned page]")
        lines.append("")
    return "\n".join(lines), total


async def _inspect_html_file(
    root_dir: Path,
    rel_path: Path,
    renders_dir: Path,
    renders_rel_prefix: str,
    *,
    render_visuals: bool,
) -> tuple[str, list[str], list[RenderImageMeta]]:
    rel_posix = rel_path.as_posix()
    errors: list[str] = []
    renders: list[RenderImageMeta] = []
    text_out = ""
    server, port = start_isolated_http_server(root_dir)
    try:
        async with async_playwright() as pw:
            browser = await pw.chromium.launch()
            try:
                context = await browser.new_context(viewport={"width": 1440, "height": 900})
                try:
                    page = await context.new_page()
                    page.on("pageerror", lambda err: errors.append(f"pageerror: {err}"))
                    url = f"http://127.0.0.1:{port}/{urllib.parse.quote(rel_posix)}"
                    await page.goto(url, wait_until="domcontentloaded", timeout=20_000)
                    await page.wait_for_timeout(500)
                    title = await page.title()
                    body_text = await page.evaluate(
                        "() => document.body ? document.body.innerText : ''"
                    )
                    text_out = f"# HTML: `{rel_posix}`\nTitle: {title}\n\n{body_text or ''}"
                    if render_visuals:
                        renders_dir.mkdir(parents=True, exist_ok=True)
                        png_name = f"{_safe_stem(rel_posix)}-p01.png"
                        out_png = ensure_within_dir(renders_dir / png_name, renders_dir)
                        await page.screenshot(path=str(out_png), full_page=True)
                        with Image.open(out_png) as img:
                            w, h = img.size
                        renders.append(
                            RenderImageMeta(
                                source_rel_path=rel_posix,
                                rel_path=f"{renders_rel_prefix}/{png_name}",
                                page_number=1,
                                total_pages=1,
                                truncated_pages=False,
                                width=w,
                                height=h,
                            )
                        )
                finally:
                    await context.close()
            finally:
                await browser.close()
    except PlaywrightError as exc:
        errors.append(f"Playwright HTML inspect error: {exc}")
    finally:
        server.shutdown()
        server.server_close()
    return text_out, errors, renders


async def inspect_file(
    src_path: Path,
    rel_path: Path,
    is_primary: bool,
    extracted_dir: Path,
    renders_dir: Path,
    *,
    root_dir: Path | None = None,
    extracted_rel_prefix: str = ".fair-eval/extracted",
    renders_rel_prefix: str = ".fair-eval/renders",
    max_rendered_pages: int = 6,
    render_visuals: bool = True,
    soffice_bin: str | None = None,
    soffice_semaphore: asyncio.Semaphore | None = None,
) -> tuple[FileInspectResult, list[RenderImageMeta]]:
    """Extract structured Markdown and optionally render PNG previews for a single file."""
    rel_posix = rel_path.as_posix()
    ext = src_path.suffix.lower()
    size_bytes = src_path.stat().st_size
    extracted_dir.mkdir(parents=True, exist_ok=True)

    if size_bytes == 0:
        return (
            FileInspectResult(
                rel_path=rel_posix,
                extension=ext,
                size_bytes=0,
                is_primary=is_primary,
                errors=["0-byte empty file"],
                fatal=True,
            ),
            [],
        )

    sem = soffice_semaphore if soffice_semaphore is not None else asyncio.Semaphore(2)
    extracted_text = ""
    formula_errors: list[str] = []
    errors: list[str] = []
    page_count: int | None = None
    dimensions: list[int] | None = None
    renders: list[RenderImageMeta] = []
    fatal = False

    try:
        if ext in {".xlsx", ".xlsm"}:
            extracted_text, formula_errors, needs_recalc = _extract_xlsx_sync(src_path, src_path)
            if needs_recalc and soffice_bin:
                with tempfile.TemporaryDirectory(prefix="fair-eval-recalc-") as tmp_calc:
                    recalc_path = await recalculate_xlsx_cached_values(
                        src_path,
                        Path(tmp_calc),
                        soffice_bin=soffice_bin,
                        semaphore=sem,
                    )
                    if recalc_path is not None:
                        extracted_text, formula_errors, _ = _extract_xlsx_sync(
                            src_path, recalc_path
                        )
        elif ext == ".docx":
            extracted_text = _extract_docx_sync(src_path)
        elif ext == ".pptx":
            extracted_text, page_count = _extract_pptx_sync(src_path)
        elif ext == ".pdf":
            extracted_text, page_count = _extract_pdf_sync(src_path)
            if render_visuals:
                page_count, renders = render_pdf_to_pngs(
                    src_path,
                    rel_posix,
                    renders_dir,
                    renders_rel_prefix,
                    max_pages=max_rendered_pages,
                )
        elif ext in IMAGE_EXTS:
            with Image.open(src_path) as img_verify:
                img_verify.verify()
            with Image.open(src_path) as img:
                w, h = img.size
                dimensions = [w, h]
                extracted_text = f"# Image: `{rel_posix}`\nDimensions: {w}x{h} ({img.format})"
                if render_visuals:
                    renders_dir.mkdir(parents=True, exist_ok=True)
                    png_name = f"{_safe_stem(rel_posix)}-p01.png"
                    out_png = ensure_within_dir(renders_dir / png_name, renders_dir)
                    img.convert("RGBA").save(out_png, format="PNG")
                    renders.append(
                        RenderImageMeta(
                            source_rel_path=rel_posix,
                            rel_path=f"{renders_rel_prefix}/{png_name}",
                            page_number=1,
                            total_pages=1,
                            truncated_pages=False,
                            width=w,
                            height=h,
                        )
                    )
        elif ext in {".html", ".htm"}:
            base_root = root_dir if root_dir is not None else src_path.parent
            extracted_text, html_errs, renders = await _inspect_html_file(
                base_root,
                rel_path,
                renders_dir,
                renders_rel_prefix,
                render_visuals=render_visuals,
            )
            errors.extend(html_errs)
            page_count = 1
        elif ext in TEXT_EXTS:
            raw_txt = src_path.read_text(encoding="utf-8")
            line_count = len(raw_txt.splitlines())
            extracted_text = (
                f"# Text File: `{rel_posix}` ({line_count} lines)\n\n```\n{raw_txt}\n```"
            )
        else:
            extracted_text = (
                f"# Binary / Other File: `{rel_posix}` ({size_bytes} bytes, ext={ext or 'none'})"
            )

        if render_visuals and ext in OFFICE_RENDER_EXTS and soffice_bin:
            with tempfile.TemporaryDirectory(prefix="fair-eval-pdf-") as tmp_pdf_dir:
                pdf_path = await convert_office_to_pdf(
                    src_path,
                    Path(tmp_pdf_dir),
                    soffice_bin=soffice_bin,
                    semaphore=sem,
                )
                total_p, pdf_renders = render_pdf_to_pngs(
                    pdf_path,
                    rel_posix,
                    renders_dir,
                    renders_rel_prefix,
                    max_pages=max_rendered_pages,
                )
                page_count = page_count or total_p
                renders.extend(pdf_renders)
    # Isolate arbitrary third-party parser failures so corrupt deliverables do not abort siblings.
    except Exception as exc:  # noqa: BLE001
        fatal = True
        errors.append(f"Failed inspecting {rel_posix}: {exc}")

    extracted_rel_path: str | None = None
    truncated = False
    if extracted_text:
        clipped, truncated = _truncate_markdown(extracted_text)
        md_name = f"{_safe_stem(rel_posix)}.extracted.md"
        md_abs = ensure_within_dir(extracted_dir / md_name, extracted_dir)
        atomic_write_text(md_abs, clipped)
        extracted_rel_path = f"{extracted_rel_prefix}/{md_name}"

    return (
        FileInspectResult(
            rel_path=rel_posix,
            extension=ext,
            size_bytes=size_bytes,
            is_primary=is_primary,
            extracted_rel_path=extracted_rel_path,
            truncated=truncated,
            page_count=page_count,
            dimensions=dimensions,
            formula_errors=formula_errors,
            errors=errors,
            fatal=fatal,
            render_paths=[r.rel_path for r in renders],
        ),
        renders,
    )


async def inspect_directory(
    root_dir: Path,
    extracted_dir: Path,
    renders_dir: Path,
    *,
    run_status: str = "ok",
    max_rendered_pages: int = 6,
    render_visuals: bool = True,
    extracted_rel_prefix: str = ".fair-eval/extracted",
    renders_rel_prefix: str = ".fair-eval/renders",
    soffice_bin: str | None = None,
    soffice_semaphore: asyncio.Semaphore | None = None,
) -> TaskVerifyResult:
    """Inspect all discovered deliverable files under `root_dir` and return TaskVerifyResult."""
    discovered = discover_deliverables(root_dir)
    if not discovered:
        return TaskVerifyResult(
            verified_at=_now_iso(),
            found_deliverable_count=0,
            passed=False,
            skipped=True,
            skip_reason="no_deliverable",
            summary_errors=["No deliverable files found"],
            files=[],
            renders=[],
        )

    sem = soffice_semaphore if soffice_semaphore is not None else asyncio.Semaphore(2)
    files_out: list[FileInspectResult] = []
    renders_out: list[RenderImageMeta] = []
    summary_errors: list[str] = []

    for abs_path, rel_path, is_primary in discovered:
        f_res, f_renders = await inspect_file(
            abs_path,
            rel_path,
            is_primary,
            extracted_dir,
            renders_dir,
            root_dir=root_dir,
            extracted_rel_prefix=extracted_rel_prefix,
            renders_rel_prefix=renders_rel_prefix,
            max_rendered_pages=max_rendered_pages,
            render_visuals=render_visuals,
            soffice_bin=soffice_bin,
            soffice_semaphore=sem,
        )
        files_out.append(f_res)
        renders_out.extend(f_renders)
        if f_res.fatal:
            summary_errors.extend(f_res.errors)

    if run_status != "ok":
        summary_errors.append(f"Run status was {run_status!r}")

    passed = run_status == "ok" and len(files_out) >= 1 and not any(f.fatal for f in files_out)
    return TaskVerifyResult(
        verified_at=_now_iso(),
        found_deliverable_count=len(files_out),
        passed=passed,
        skipped=False,
        summary_errors=summary_errors,
        files=files_out,
        renders=renders_out,
    )
