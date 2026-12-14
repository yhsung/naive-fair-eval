import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from fair_eval.config import EvalConfig, ReferenceUrlSpec, RubricItem
from fair_eval.prepare import (
    ReferenceCaptureMeta,
    detect_page_warning,
    prepare_all,
    prepare_eval_references,
)


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def test_detect_page_warning():
    assert detect_page_warning(200, "Models", "GPT vs Claude") is None
    assert "No HTTP status" in (detect_page_warning(None, "Timeout", "") or "")
    assert "HTTP 403" in (detect_page_warning(403, "Forbidden", "") or "")
    assert "bot/login" in (detect_page_warning(200, "Just a moment...", "Verify you are human") or "")


async def test_prepare_captures_snapshots_and_preserves_manual_notes(tmp_path: Path):
    site_dir = tmp_path / "site"
    site_dir.mkdir()
    (site_dir / "ref.html").write_text(
        "<html><head><title>AA Style</title></head><body><h1>Intelligence Index</h1>"
        "<svg width='200' height='100'><text>Model A</text></svg></body></html>",
        encoding="utf-8",
    )

    handler = partial(_QuietHandler, directory=str(site_dir))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        out_dir = tmp_path / "output"
        ref_dir = out_dir / "_references" / "demo-chart"
        ref_dir.mkdir(parents=True)
        (ref_dir / "manual_notes.md").write_text("User curated notes", encoding="utf-8")

        ev = EvalConfig(
            slug="demo-chart",
            title="Demo Chart",
            tools=["read", "write"],
            reference_urls=[
                ReferenceUrlSpec(
                    id="aa-ref", url=f"http://127.0.0.1:{port}/ref.html", description="Style"
                )
            ],
            rubric=[RubricItem(id="acc", name="Acc", weight=100, description="Accuracy")],
            prompt="draw chart",
        )
        metas = await prepare_eval_references(ev, out_dir, force=False)
        assert len(metas) == 1
        assert isinstance(metas[0], ReferenceCaptureMeta)
        assert metas[0].http_status == 200
        assert metas[0].warning is None
        assert (ref_dir / "ref-aa-ref-viewport.png").exists()
        assert (ref_dir / "ref-aa-ref-full.png").exists()
        txt = (ref_dir / "ref-aa-ref-text.txt").read_text(encoding="utf-8")
        assert "Intelligence Index" in txt
        assert "[SVG Text Nodes]" in txt
        assert "Model A" in txt
        assert (ref_dir / "manual_notes.md").read_text(encoding="utf-8") == "User curated notes"

        # Second call skips without overwriting
        mtime_before = (ref_dir / "ref-aa-ref-meta.json").stat().st_mtime_ns
        metas_again = await prepare_eval_references(ev, out_dir, force=False)
        assert len(metas_again) == 1
        assert (ref_dir / "ref-aa-ref-meta.json").stat().st_mtime_ns == mtime_before

        # force=True re-captures while preserving manual_notes.md
        metas_forced = await prepare_eval_references(ev, out_dir, force=True)
        assert len(metas_forced) == 1
        assert (ref_dir / "ref-aa-ref-meta.json").stat().st_mtime_ns > mtime_before
        assert (ref_dir / "manual_notes.md").read_text(encoding="utf-8") == "User curated notes"
    finally:
        server.shutdown()
        server.server_close()


async def test_prepare_all_records_warning_on_404_and_skips_empty_refs(tmp_path: Path):
    site_dir = tmp_path / "site"
    site_dir.mkdir()
    (site_dir / "challenge.html").write_text(
        "<html><head><title>Just a moment...</title></head>"
        "<body><p>Please verify you are human to continue.</p></body></html>",
        encoding="utf-8",
    )

    handler = partial(_QuietHandler, directory=str(site_dir))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        out_dir = tmp_path / "output"
        ev_no_refs = EvalConfig(
            slug="no-refs",
            title="No Refs",
            tools=["read", "write"],
            rubric=[RubricItem(id="acc", name="Acc", weight=100, description="Accuracy")],
            prompt="do something",
        )
        ev_with_refs = EvalConfig(
            slug="gated-eval",
            title="Gated Eval",
            tools=["read", "write"],
            reference_urls=[
                ReferenceUrlSpec(
                    id="missing-page",
                    url=f"http://127.0.0.1:{port}/does-not-exist.html",
                    description="Missing",
                ),
                ReferenceUrlSpec(
                    id="cf-page",
                    url=f"http://127.0.0.1:{port}/challenge.html",
                    description="Challenge",
                ),
            ],
            rubric=[RubricItem(id="acc", name="Acc", weight=100, description="Accuracy")],
            prompt="do something",
        )

        assert await prepare_eval_references(ev_no_refs, out_dir) == []
        result = await prepare_all([ev_no_refs, ev_with_refs], out_dir)
        assert set(result.keys()) == {"gated-eval"}
        metas = result["gated-eval"]
        assert len(metas) == 2

        missing_meta, cf_meta = metas
        assert missing_meta.http_status == 404
        assert missing_meta.warning is not None
        assert "HTTP 404" in missing_meta.warning
        ref_dir = out_dir / "_references" / "gated-eval"
        assert (ref_dir / missing_meta.viewport_png).exists()

        assert cf_meta.http_status == 200
        assert cf_meta.warning is not None
        assert "bot/login" in cf_meta.warning
        assert (ref_dir / cf_meta.viewport_png).exists()
    finally:
        server.shutdown()
        server.server_close()


async def test_prepare_isolates_pages_when_subsequent_url_fails(tmp_path: Path):
    site_dir = tmp_path / "site"
    site_dir.mkdir()
    (site_dir / "first.html").write_text(
        "<html><head><title>First Reference Title</title></head>"
        "<body><h1>First Reference Body</h1></body></html>",
        encoding="utf-8",
    )

    handler = partial(_QuietHandler, directory=str(site_dir))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        out_dir = tmp_path / "output"
        ev = EvalConfig(
            slug="isolated-pages",
            title="Isolated Pages",
            tools=["read", "write"],
            reference_urls=[
                ReferenceUrlSpec(
                    id="first-ok",
                    url=f"http://127.0.0.1:{port}/first.html",
                    description="First",
                ),
                ReferenceUrlSpec(
                    id="second-down",
                    url="http://127.0.0.1:99999/unreachable.html",
                    description="Unreachable",
                ),
            ],
            rubric=[RubricItem(id="acc", name="Acc", weight=100, description="Accuracy")],
            prompt="draw chart",
        )
        metas = await prepare_eval_references(ev, out_dir)
        assert len(metas) == 2

        first_meta, second_meta = metas
        assert first_meta.http_status == 200
        assert first_meta.title == "First Reference Title"
        assert first_meta.warning is None

        assert second_meta.http_status is None
        assert second_meta.warning is not None
        assert "Navigation warning:" in second_meta.warning
        assert second_meta.title != "First Reference Title"

        ref_dir = out_dir / "_references" / "isolated-pages"
        second_text = (ref_dir / second_meta.text_file).read_text(encoding="utf-8")
        assert "First Reference Body" not in second_text
        assert (ref_dir / second_meta.viewport_png).exists()
    finally:
        server.shutdown()
        server.server_close()
