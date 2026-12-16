from __future__ import annotations

import asyncio
import io
from pathlib import Path
from unittest.mock import AsyncMock

import docx
import openpyxl
import pptx
import pytest
from PIL import Image

from fair_eval.doc_inspect import (
    convert_office_to_pdf,
    discover_deliverables,
    find_soffice_bin,
    inspect_directory,
    render_pdf_to_pngs,
    select_page_indices,
)


def _make_multipage_pdf(path: Path, num_pages: int) -> None:
    objs: list[bytes] = []
    page_ids = [4 + 2 * i for i in range(num_pages)]
    objs.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    kids = " ".join(f"{pid} 0 R" for pid in page_ids).encode("ascii")
    objs.append(
        b"2 0 obj\n<< /Type /Pages /Kids ["
        + kids
        + f"] /Count {num_pages} >>\nendobj\n".encode("ascii")
    )
    objs.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")
    for i in range(num_pages):
        pid = 4 + 2 * i
        cid = pid + 1
        text = f"Page {i + 1} of {num_pages}"
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET\n".encode("ascii")
        objs.append(
            f"{pid} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {cid} 0 R >>\nendobj\n".encode(
                "ascii"
            )
        )
        objs.append(
            f"{cid} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"endstream\nendobj\n"
        )
    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(buf.tell())
        buf.write(obj)
    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.write(
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    path.write_bytes(buf.getvalue())


def test_discover_deliverables_prioritizes_deliverables_and_ignores_junk(tmp_path: Path):
    task_dir = tmp_path / "task"
    (task_dir / "deliverables").mkdir(parents=True)
    (task_dir / "__pycache__").mkdir(parents=True)
    (task_dir / ".fair-eval").mkdir(parents=True)

    (task_dir / "deliverables" / "report.docx").write_bytes(b"docx")
    (task_dir / "notes.txt").write_text("root note", encoding="utf-8")
    (task_dir / ".DS_Store").write_bytes(b"junk")
    (task_dir / "deliverables" / "~$report.docx").write_bytes(b"lock")
    (task_dir / "__pycache__" / "mod.pyc").write_bytes(b"pyc")
    (task_dir / ".fair-eval" / "run.json").write_text("{}", encoding="utf-8")

    found = discover_deliverables(task_dir)
    assert [(rel.as_posix(), primary) for _, rel, primary in found] == [
        ("deliverables/report.docx", True),
        ("notes.txt", False),
    ]


def test_select_page_indices_and_render_pdf_truncation(tmp_path: Path):
    assert select_page_indices(4, 6) == [0, 1, 2, 3]
    assert select_page_indices(8, 6) == [0, 1, 2, 3, 4, 7]
    assert select_page_indices(5, 1) == [4]

    pdf_path = tmp_path / "eight.pdf"
    _make_multipage_pdf(pdf_path, 8)
    renders_dir = tmp_path / "renders"
    total_pages, metas = render_pdf_to_pngs(
        pdf_path,
        "deliverables/eight.pdf",
        renders_dir,
        ".fair-eval/renders",
        max_pages=6,
    )
    assert total_pages == 8
    assert len(metas) == 6
    assert [m.page_number for m in metas] == [1, 2, 3, 4, 5, 8]
    assert all(m.truncated_pages for m in metas)
    assert all((renders_dir / Path(m.rel_path).name).exists() for m in metas)


async def test_inspect_directory_extracts_formats_and_isolates_corrupt_files(tmp_path: Path):
    task_dir = tmp_path / "task"
    deliv_dir = task_dir / "deliverables"
    deliv_dir.mkdir(parents=True)

    # 1. Valid .xlsx with formula and explicit #DIV/0! error value
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Summary"
    ws["A1"] = 10
    ws["A2"] = 20
    ws["A3"] = "=SUM(A1:A2)"
    ws["B1"] = "#DIV/0!"
    wb.save(deliv_dir / "model.xlsx")

    # 2. Valid .docx with header, heading, paragraph, table
    doc = docx.Document()
    doc.sections[0].header.paragraphs[0].text = "Confidential Header"
    doc.add_heading("Executive Summary", level=1)
    doc.add_paragraph("Revenue grew 12% YoY.")
    tbl = doc.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Metric"
    tbl.cell(0, 1).text = "Value"
    tbl.cell(1, 0).text = "EBITDA"
    tbl.cell(1, 1).text = "$4.2M"
    doc.save(deliv_dir / "memo.docx")

    # 3. Valid .pptx with slide text and speaker notes
    prs = pptx.Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = "Q4 Board Update"
    slide.placeholders[1].text = "Margin expanded 150 bps."
    slide.notes_slide.notes_text_frame.text = "Mention supply chain tailwinds."
    prs.save(deliv_dir / "deck.pptx")

    # 4. Valid .pdf and .png
    _make_multipage_pdf(deliv_dir / "brief.pdf", 2)
    Image.new("RGB", (64, 48), color=(10, 20, 30)).save(deliv_dir / "chart.png")

    # 5. 0-byte and corrupt files should record fatal errors without aborting siblings
    (deliv_dir / "empty.csv").write_bytes(b"")
    (deliv_dir / "broken.xlsx").write_bytes(b"not-a-zip-xlsx")

    extracted_dir = task_dir / ".fair-eval" / "extracted"
    renders_dir = task_dir / ".fair-eval" / "renders"

    res = await inspect_directory(
        task_dir,
        extracted_dir,
        renders_dir,
        run_status="ok",
        max_rendered_pages=6,
        render_visuals=True,
        soffice_bin=None,
    )
    assert res.found_deliverable_count == 7
    assert res.passed is False  # broken.xlsx + empty.csv are fatal

    by_rel = {f.rel_path: f for f in res.files}
    assert "#DIV/0!" in " ".join(by_rel["deliverables/model.xlsx"].formula_errors)
    assert by_rel["deliverables/model.xlsx"].fatal is False
    xlsx_md = (task_dir / by_rel["deliverables/model.xlsx"].extracted_rel_path).read_text(
        encoding="utf-8"
    )
    assert "=SUM(A1:A2)" in xlsx_md

    docx_md = (task_dir / by_rel["deliverables/memo.docx"].extracted_rel_path).read_text(
        encoding="utf-8"
    )
    assert "Confidential Header" in docx_md
    assert "Executive Summary" in docx_md
    assert "EBITDA" in docx_md

    pptx_md = (task_dir / by_rel["deliverables/deck.pptx"].extracted_rel_path).read_text(
        encoding="utf-8"
    )
    assert "Q4 Board Update" in pptx_md
    assert "Mention supply chain tailwinds." in pptx_md

    pdf_md = (task_dir / by_rel["deliverables/brief.pdf"].extracted_rel_path).read_text(
        encoding="utf-8"
    )
    assert "Page 1 of 2" in pdf_md
    assert len(res.renders) >= 3  # 2 PDF pages + 1 PNG

    assert by_rel["deliverables/chart.png"].dimensions == [64, 48]
    assert by_rel["deliverables/empty.csv"].fatal is True
    assert by_rel["deliverables/broken.xlsx"].fatal is True


async def test_convert_office_to_pdf_mock_timeout_and_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    src = tmp_path / "sheet.xlsx"
    src.write_bytes(b"dummy")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    sem = asyncio.Semaphore(2)
    captured_cmds: list[list[str]] = []

    class _FakeProc:
        def __init__(self, returncode: int, hang: bool = False):
            self.returncode = returncode
            self.pid = 99999
            self._hang = hang

        async def communicate(self):
            if self._hang:
                await asyncio.sleep(5)
            return b"", b"soffice failed"

        def kill(self):
            self.returncode = -9

    async def _fake_exec_fail(*argv, **kwargs):
        captured_cmds.append(list(argv))
        return _FakeProc(returncode=1)

    monkeypatch.setattr("asyncio.create_subprocess_exec", _fake_exec_fail)
    with pytest.raises(RuntimeError, match="soffice conversion failed"):
        await convert_office_to_pdf(src, out_dir, soffice_bin="/usr/bin/soffice", semaphore=sem)

    assert any(a.startswith("-env:UserInstallation=file://") for a in captured_cmds[0])

    async def _fake_exec_hang(*argv, **kwargs):
        return _FakeProc(returncode=0, hang=True)

    monkeypatch.setattr("asyncio.create_subprocess_exec", _fake_exec_hang)
    monkeypatch.setattr("fair_eval.doc_inspect._kill_proc", AsyncMock())
    with pytest.raises(TimeoutError, match="timed out"):
        await convert_office_to_pdf(
            src, out_dir, soffice_bin="/usr/bin/soffice", semaphore=sem, timeout_sec=0.05
        )


@pytest.mark.skipif(find_soffice_bin() is None, reason="LibreOffice soffice not installed")
async def test_soffice_real_xlsx_conversion_integration(tmp_path: Path):
    soffice = find_soffice_bin()
    assert soffice is not None
    task_dir = tmp_path / "task"
    deliv_dir = task_dir / "deliverables"
    deliv_dir.mkdir(parents=True)

    wb = openpyxl.Workbook()
    ws = wb.active
    ws["A1"] = 5
    ws["A2"] = 7
    ws["A3"] = "=SUM(A1:A2)"
    wb.save(deliv_dir / "calc.xlsx")

    res = await inspect_directory(
        task_dir,
        task_dir / ".fair-eval" / "extracted",
        task_dir / ".fair-eval" / "renders",
        run_status="ok",
        soffice_bin=soffice,
        soffice_semaphore=asyncio.Semaphore(2),
    )
    assert res.passed is True
    assert len(res.renders) >= 1
    extracted_text = (task_dir / res.files[0].extracted_rel_path).read_text(encoding="utf-8")
    assert "=SUM(A1:A2)" in extracted_text
    assert "12" in extracted_text
