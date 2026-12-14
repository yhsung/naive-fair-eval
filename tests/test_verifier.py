import json
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from fair_eval import verifier as verifier_mod
from fair_eval.config import EvalConfig, ModelSpec, RubricItem, VerifyConfig
from fair_eval.verifier import (
    discover_html_files,
    match_keywords,
    start_isolated_http_server,
    verify_candidate,
    verify_matrix,
)


def _write_run_json(pair_dir: Path, model_slug: str, eval_slug: str) -> None:
    meta = pair_dir / ".fair-eval"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "run.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "model_slug": model_slug,
                "model_id": "prov/mod",
                "thinking": "high",
                "eval_slug": eval_slug,
                "status": "ok",
                "exit_code": 0,
                "started_at": "2026-12-14T21:00:00+08:00",
                "finished_at": "2026-12-14T21:01:00+08:00",
                "duration_sec": 60.0,
                "usage": {},
                "cost_usd": 0.01,
                "files_created": [],
                "command_args": [],
            }
        ),
        encoding="utf-8",
    )


def test_isolated_http_server_blocks_fair_eval_dir(tmp_path: Path):
    (tmp_path / "ok.html").write_text("<h1>OK</h1>", encoding="utf-8")
    (tmp_path / ".fair-eval").mkdir()
    (tmp_path / ".fair-eval" / "run.json").write_text("{}", encoding="utf-8")

    server, port = start_isolated_http_server(tmp_path)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/ok.html") as resp:
            assert resp.status == 200
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/.fair-eval/run.json")
        assert exc_info.value.code == 404
    finally:
        server.shutdown()
        server.server_close()


async def test_verify_arcade_games_good_and_broken_and_blank(tmp_path: Path):
    out_dir = tmp_path / "output"
    ev = EvalConfig(
        slug="arcade-games",
        title="Arcade",
        tools=["read", "write"],
        verify=VerifyConfig(
            profile="arcade_games",
            expected_html_count=3,
            expected_keywords=["snake", "2048", "flappy"],
        ),
        rubric=[RubricItem(id="c", name="C", weight=100, description="Complete")],
        prompt="games",
    )

    good_dir = out_dir / "good-model" / "arcade-games"
    good_dir.mkdir(parents=True)
    _write_run_json(good_dir, "good-model", "arcade-games")
    for kw in ("snake", "2048", "flappy"):
        (good_dir / f"{kw}.html").write_text(
            f"""<!doctype html><html><head><title>{kw} game</title></head>
<body>
<h1>{kw}</h1>
<button id="start">Start</button>
<canvas id="c" width="400" height="300" style="background:#111"></canvas>
<script>
const ctx = document.getElementById('c').getContext('2d');
ctx.fillStyle = '#0f0'; ctx.fillRect(20, 20, 40, 40);
window.addEventListener('keydown', () => {{
  ctx.fillStyle = '#f00'; ctx.fillRect(100, 80, 120, 120);
}});
</script></body></html>""",
            encoding="utf-8",
        )

    res_good, skipped = await verify_candidate("good-model", ev, out_dir)
    assert not skipped
    assert res_good.passed is True
    assert res_good.found_html_count == 3
    assert all(p.interaction_diff_ratio and p.interaction_diff_ratio > 0 for p in res_good.pages)
    assert (good_dir / ".fair-eval" / "screenshots" / "snake-initial.png").exists()
    assert (good_dir / ".fair-eval" / "screenshots" / "snake-after-input.png").exists()

    # Resume skips when verify.json is newer than run.json
    _, skipped_again = await verify_candidate("good-model", ev, out_dir)
    assert skipped_again

    # Broken + blank HTML
    bad_dir = out_dir / "bad-model" / "arcade-games"
    bad_dir.mkdir(parents=True)
    _write_run_json(bad_dir, "bad-model", "arcade-games")
    (bad_dir / "snake.html").write_text(
        "<html><body><script>nonExistentFunc();</script></body></html>",
        encoding="utf-8",
    )
    res_bad, _ = await verify_candidate("bad-model", ev, out_dir)
    assert res_bad.passed is False
    assert res_bad.pages[0].blank_screen is True
    assert len(res_bad.pages[0].page_errors) >= 1


async def test_verify_data_chart_with_hover_tooltip(tmp_path: Path):
    out_dir = tmp_path / "output"
    ev = EvalConfig(
        slug="opencode-go-chart",
        title="Chart",
        tools=["read", "write"],
        verify=VerifyConfig(profile="data_chart", expected_html_count=1),
        rubric=[RubricItem(id="c", name="C", weight=100, description="Chart")],
        prompt="chart",
    )
    pair_dir = out_dir / "chart-model" / "opencode-go-chart"
    pair_dir.mkdir(parents=True)
    _write_run_json(pair_dir, "chart-model", "opencode-go-chart")
    (pair_dir / "index.html").write_text(
        """<!doctype html><html><head><title>Chart</title></head><body>
<h1>Intelligence Index vs Cost</h1>
<svg id="chart" width="800" height="500" style="border:1px solid #ccc">
  <circle cx="400" cy="250" r="30" fill="#2563eb"/>
  <text x="10" y="20">Model A</text>
  <text x="10" y="40">Cost</text>
</svg>
<div id="tip" style="display:none;position:fixed;left:410px;top:250px;">Model A: 72</div>
<script>
document.getElementById('chart').addEventListener('mousemove', () => {
  document.getElementById('tip').style.display = 'block';
});
</script></body></html>""",
        encoding="utf-8",
    )
    res, _ = await verify_candidate("chart-model", ev, out_dir)
    assert res.passed is True
    assert res.pages[0].dom_metrics["svg_count"] == 1
    assert res.pages[0].tooltip_detected is True
    assert (pair_dir / ".fair-eval" / "screenshots" / "index-full.png").exists()
    assert (pair_dir / ".fair-eval" / "screenshots" / "index-hover.png").exists()


def test_isolated_http_server_blocks_encoded_and_nested_fair_eval(tmp_path: Path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / ".fair-eval").mkdir()
    (tmp_path / "sub" / ".fair-eval" / "secret.txt").write_text("secret", encoding="utf-8")
    (tmp_path / ".fair-eval").mkdir()
    (tmp_path / ".fair-eval" / "run.json").write_text("{}", encoding="utf-8")

    server, port = start_isolated_http_server(tmp_path)
    try:
        for blocked_path in (
            "/%2efair-eval/run.json",
            "/.FAIR-EVAL/run.json",
            "/sub/.fair-eval/secret.txt",
        ):
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(f"http://127.0.0.1:{port}{blocked_path}")
            assert exc_info.value.code == 404
    finally:
        server.shutdown()
        server.server_close()


def test_discover_html_files_and_match_keywords(tmp_path: Path):
    (tmp_path / ".fair-eval").mkdir()
    (tmp_path / ".fair-eval" / "ignored.html").write_text("<p>snake</p>", encoding="utf-8")
    (tmp_path / "b.htm").write_text("<html><body>flappy bird</body></html>", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "snake.html").write_text("<html><body>game</body></html>", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("2048", encoding="utf-8")

    found = discover_html_files(tmp_path)
    assert [p.relative_to(tmp_path).as_posix() for p in found] == ["b.htm", "sub/snake.html"]

    matches = match_keywords(found, tmp_path, ["snake", "flappy", "tetris"])
    assert matches == {
        "snake": "sub/snake.html",
        "flappy": "b.htm",
        "tetris": None,
    }
    assert match_keywords(found, tmp_path, []) == {}


async def test_verify_candidate_missing_run_no_html_force_and_matrix(tmp_path: Path):
    out_dir = tmp_path / "output"
    ev = EvalConfig(
        slug="generic-eval",
        title="Generic",
        tools=["read", "write"],
        verify=VerifyConfig(profile="generic", expected_html_count=1),
        rubric=[RubricItem(id="c", name="C", weight=100, description="Generic")],
        prompt="generic",
    )

    # Path traversal rejected
    with pytest.raises(ValueError, match="escapes allowed root"):
        await verify_candidate("../escape", ev, out_dir)

    # Missing run.json skips without creating verify.json
    missing_dir = out_dir / "missing-run" / "generic-eval"
    missing_dir.mkdir(parents=True)
    res_missing, skipped_missing = await verify_candidate("missing-run", ev, out_dir)
    assert skipped_missing is True
    assert res_missing.skipped is True
    assert res_missing.skip_reason == "run.json does not exist"
    assert not (missing_dir / ".fair-eval" / "verify.json").exists()

    # No HTML files -> writes verify.json with skipped=True, returns skipped=False
    empty_dir = out_dir / "no-html" / "generic-eval"
    empty_dir.mkdir(parents=True)
    _write_run_json(empty_dir, "no-html", "generic-eval")
    res_empty, skipped_empty = await verify_candidate("no-html", ev, out_dir)
    assert skipped_empty is False
    assert res_empty.skipped is True
    assert res_empty.passed is False
    assert (empty_dir / ".fair-eval" / "verify.json").exists()

    # Generic profile with failed local asset request and force=True
    gen_dir = out_dir / "gen-model" / "generic-eval"
    gen_dir.mkdir(parents=True)
    _write_run_json(gen_dir, "gen-model", "generic-eval")
    (gen_dir / "app.html").write_text(
        "<!doctype html><html><head><title>App</title></head>"
        "<body><h1>Hello</h1><script src='/missing.js'></script></body></html>",
        encoding="utf-8",
    )
    res_fail, _ = await verify_candidate("gen-model", ev, out_dir)
    assert res_fail.passed is False
    assert any("HTTP 404" in req for req in res_fail.pages[0].failed_requests)
    assert res_fail.pages[0].interaction_diff_ratio is None
    assert res_fail.pages[0].tooltip_detected is None

    # Fix missing asset and verify force=True re-runs
    (gen_dir / "missing.js").write_text("console.log('ok');", encoding="utf-8")
    res_fixed, skipped_forced = await verify_candidate("gen-model", ev, out_dir, force=True)
    assert skipped_forced is False
    assert res_fixed.passed is True

    models = [ModelSpec(slug="gen-model", model="prov/mod")]
    matrix = await verify_matrix(models, [ev], out_dir)
    assert len(matrix) == 1
    assert matrix[0][0] == "gen-model"
    assert matrix[0][1] == "generic-eval"
    assert matrix[0][2].passed is True
    assert matrix[0][3] is True


async def test_verify_candidate_re_verifies_on_corrupt_verify_json(tmp_path: Path):
    out_dir = tmp_path / "output"
    ev = EvalConfig(
        slug="generic-eval",
        title="Generic",
        tools=["read", "write"],
        verify=VerifyConfig(profile="generic", expected_html_count=1),
        rubric=[RubricItem(id="c", name="C", weight=100, description="Generic")],
        prompt="generic",
    )
    pair_dir = out_dir / "corrupt-cache" / "generic-eval"
    pair_dir.mkdir(parents=True)
    _write_run_json(pair_dir, "corrupt-cache", "generic-eval")
    (pair_dir / "index.html").write_text(
        "<!doctype html><html><head><title>OK</title></head><body><h1>Hello</h1></body></html>",
        encoding="utf-8",
    )
    verify_json = pair_dir / ".fair-eval" / "verify.json"
    verify_json.write_text("{corrupt json", encoding="utf-8")

    res, skipped = await verify_candidate("corrupt-cache", ev, out_dir)
    assert skipped is False
    assert res.passed is True
    assert res.found_html_count == 1
    assert json.loads(verify_json.read_text(encoding="utf-8"))["passed"] is True


async def test_verify_candidate_handles_playwright_timeout_without_crashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(verifier_mod, "_GOTO_TIMEOUT_MS", 500)
    out_dir = tmp_path / "output"
    ev = EvalConfig(
        slug="hang-eval",
        title="Hang",
        tools=["read", "write"],
        verify=VerifyConfig(profile="generic", expected_html_count=2),
        rubric=[RubricItem(id="c", name="C", weight=100, description="Generic")],
        prompt="generic",
    )
    pair_dir = out_dir / "hang-model" / "hang-eval"
    pair_dir.mkdir(parents=True)
    _write_run_json(pair_dir, "hang-model", "hang-eval")
    (pair_dir / "a-hang.html").write_text(
        "<!doctype html><html><body><script>while (true) {}</script></body></html>",
        encoding="utf-8",
    )
    (pair_dir / "b-ok.html").write_text(
        "<!doctype html><html><head><title>Good</title></head><body><h1>Works</h1></body></html>",
        encoding="utf-8",
    )

    res, skipped = await verify_candidate("hang-model", ev, out_dir)
    assert skipped is False
    assert res.passed is False
    assert res.found_html_count == 2
    assert len(res.pages) == 2
    assert any("Playwright error:" in err for err in res.pages[0].page_errors)
    assert res.pages[1].blank_screen is False
    assert res.pages[1].page_errors == []
    verify_json = pair_dir / ".fair-eval" / "verify.json"
    assert verify_json.exists()
    assert json.loads(verify_json.read_text(encoding="utf-8"))["passed"] is False


def test_discover_html_files_and_http_server_block_symlinks(tmp_path: Path):
    import os

    (tmp_path / "good.html").write_text("<h1>Safe</h1>", encoding="utf-8")
    (tmp_path / ".fair-eval").mkdir()
    (tmp_path / ".fair-eval" / "run.json").write_text('{"secret": "leaked"}', encoding="utf-8")
    (tmp_path / ".fair-eval" / "hidden.html").write_text("<h1>Hidden</h1>", encoding="utf-8")
    (tmp_path / "sub").mkdir()

    os.symlink(".fair-eval/run.json", tmp_path / "leak-run.html")
    os.symlink(".fair-eval/hidden.html", tmp_path / "leak-hidden.html")
    os.symlink("/etc/passwd", tmp_path / "leak-passwd.html")
    os.symlink(".fair-eval", tmp_path / "leak-dir")
    os.symlink("/etc", tmp_path / "leak-etc")
    os.symlink("/etc/passwd", tmp_path / "sub" / "index.html")

    found = discover_html_files(tmp_path)
    assert [p.relative_to(tmp_path).as_posix() for p in found] == ["good.html"]

    server, port = start_isolated_http_server(tmp_path)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/good.html") as resp:
            assert resp.status == 200
        for blocked_path in (
            "/leak-run.html",
            "/leak-hidden.html",
            "/leak-passwd.html",
            "/leak-dir/run.json",
            "/leak-etc/passwd",
            "/sub/",
        ):
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(f"http://127.0.0.1:{port}{blocked_path}")
            assert exc_info.value.code == 404, f"Expected 404 for {blocked_path}"
    finally:
        server.shutdown()
        server.server_close()


async def test_verify_data_chart_skips_icon_svg_and_scrolls_below_fold(tmp_path: Path):
    out_dir = tmp_path / "output"
    ev = EvalConfig(
        slug="opencode-go-chart",
        title="Chart",
        tools=["read", "write"],
        verify=VerifyConfig(profile="data_chart", expected_html_count=1),
        rubric=[RubricItem(id="c", name="C", weight=100, description="Chart")],
        prompt="chart",
    )

    pair_dir = out_dir / "icon-scroll-model" / "opencode-go-chart"
    pair_dir.mkdir(parents=True)
    _write_run_json(pair_dir, "icon-scroll-model", "opencode-go-chart")
    (pair_dir / "index.html").write_text(
        """<!doctype html><html><head><title>Chart</title></head><body>
<header>
  <svg id="icon" width="24" height="24"><circle cx="12" cy="12" r="10" fill="#64748b"/></svg>
  <h1>Intelligence Index vs Cost</h1>
</header>
<div style="height: 1200px">Scroll spacer</div>
<svg id="chart" width="800" height="500" style="border:1px solid #ccc">
  <circle cx="400" cy="250" r="30" fill="#2563eb"/>
</svg>
<div id="tip" style="display:none;">Model A: 72</div>
<script>
document.getElementById('chart').addEventListener('mousemove', () => {
  document.getElementById('tip').style.display = 'block';
});
</script></body></html>""",
        encoding="utf-8",
    )
    res, _ = await verify_candidate("icon-scroll-model", ev, out_dir)
    assert res.passed is True
    assert res.pages[0].dom_metrics["svg_count"] == 2
    assert res.pages[0].tooltip_detected is True

    # Below-the-fold chart without any hover effect must still report tooltip_detected=False
    static_dir = out_dir / "static-scroll-model" / "opencode-go-chart"
    static_dir.mkdir(parents=True)
    _write_run_json(static_dir, "static-scroll-model", "opencode-go-chart")
    (static_dir / "index.html").write_text(
        """<!doctype html><html><head><title>Static Chart</title></head><body>
<header>
  <svg id="icon" width="24" height="24"><circle cx="12" cy="12" r="10" fill="#64748b"/></svg>
  <h1>Static Chart</h1>
</header>
<div style="height: 1200px">Scroll spacer</div>
<svg id="chart" width="800" height="500" style="border:1px solid #ccc">
  <circle cx="400" cy="250" r="30" fill="#2563eb"/>
</svg></body></html>""",
        encoding="utf-8",
    )
    res_static, _ = await verify_candidate("static-scroll-model", ev, out_dir)
    assert res_static.passed is True
    assert res_static.pages[0].tooltip_detected is False
