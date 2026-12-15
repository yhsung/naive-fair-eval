import json
import stat
import sys
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from fair_eval.cli import _build_deny_paths, app, check_playwright_chromium


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def _write_mock_omp(path: Path) -> Path:
    path.write_text(
        """#!/usr/bin/env python3
import json
import pathlib
import sys

if sys.argv[1:3] == ["models", "--json"]:
    print(json.dumps({"models": [
        {"selector": "mock/good", "id": "good", "thinking": ["high"]},
        {"selector": "mock/broken", "id": "broken", "thinking": ["low"]},
        {"selector": "mock/judge", "id": "judge", "thinking": ["high"]},
    ]}))
    sys.exit(0)

if sys.argv[1:2] == ["--version"]:
    print("omp/19.5.1")
    sys.exit(0)

args = sys.argv[1:]
model = next(a.split("=", 1)[1] for a in args if a.startswith("--model="))
cwd = pathlib.Path(next(a.split("=", 1)[1] for a in args if a.startswith("--cwd=")))
sess = pathlib.Path(next(a.split("=", 1)[1] for a in args if a.startswith("--session-dir=")))
sess.mkdir(parents=True, exist_ok=True)
(sess / "s.jsonl").write_text("{}\\n", encoding="utf-8")

if model == "mock/judge":
    prompt = args[-1]
    assert "model-good" not in prompt and "model-broken" not in prompt
    assert "mock/good" not in prompt and "mock/broken" not in prompt
    cid = "Candidate-" + prompt.split("Candidate-")[1].split()[0].strip(".,:")
    verify = json.loads((cwd / "verify_summary.json").read_text())
    score_val = 9.0 if verify["passed"] else 3.0
    out = {
        "candidate_id": cid,
        "scores": [
            {"criterion_id": "acc", "score": score_val, "evidence": "checked"},
            {"criterion_id": "ux", "score": score_val, "evidence": "checked"},
        ],
        "strengths": ["ok"],
        "weaknesses": [] if verify["passed"] else ["js error"],
        "overall_comment": "done",
    }
    print(json.dumps({"type": "yield", "data": out, "cost_usd": 0.01}))
    sys.exit(0)

if model == "mock/good":
    (cwd / "chart.html").write_text(
        "<html><head><title>Good</title></head><body>"
        "<svg width='400' height='200'>"
        "<circle cx='200' cy='100' r='40' fill='blue'/>"
        "</svg></body></html>",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "type": "result",
                "usage": {"input_tokens": 100, "output_tokens": 50},
                "cost_usd": 0.05,
            }
        )
    )
    sys.exit(0)

if model == "mock/broken":
    (cwd / "chart.html").write_text(
        "<html><head><title>Bad</title></head><body><script>throwBoom();</script></body></html>",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "type": "result",
                "usage": {"input_tokens": 100, "output_tokens": 50},
                "cost_usd": 0.04,
            }
        )
    )
    sys.exit(0)
""",
        encoding="utf-8",
    )
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def _write_two_model_config(cfg_path: Path) -> None:
    cfg_path.write_text(
        """
defaults:
  max_time: "2m"
  max_cost: 1.0
  concurrency: 2
judge:
  model: "mock/judge"
  thinking: "high"
  max_time: "2m"
  max_cost: 1.0
models:
  - slug: "model-good"
    model: "mock/good"
    thinking: "high"
  - slug: "model-broken"
    model: "mock/broken"
    thinking: "low"
""",
        encoding="utf-8",
    )


def _write_mini_chart_eval(eval_dir: Path, port: int | None = None) -> None:
    eval_dir.mkdir(parents=True)
    (eval_dir / "prompt.md").write_text("Draw a chart", encoding="utf-8")
    refs_block = (
        f"""reference_urls:
  - id: "style"
    url: "http://127.0.0.1:{port}/style.html"
    description: "Style ref"
"""
        if port is not None
        else "reference_urls: []\n"
    )
    (eval_dir / "eval.yaml").write_text(
        f"""
slug: "{eval_dir.name}"
title: "Mini Chart"
tools: ["read", "write"]
{refs_block}verify:
  profile: "data_chart"
  expected_html_count: 1
rubric:
  - id: "acc"
    name: "Accuracy"
    weight: 50
    description: "Data accuracy"
  - id: "ux"
    name: "UX"
    weight: 50
    description: "Chart UX"
""",
        encoding="utf-8",
    )


def test_full_pipeline_e2e_with_mock_omp_and_real_playwright(tmp_path: Path):
    # 1. Start local reference page server
    ref_site = tmp_path / "ref_site"
    ref_site.mkdir()
    (ref_site / "style.html").write_text(
        "<html><head><title>Ref Style</title></head><body><h1>Reference</h1></body></html>",
        encoding="utf-8",
    )
    srv = ThreadingHTTPServer(("127.0.0.1", 0), partial(_QuietHandler, directory=str(ref_site)))
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    try:
        # 2. Setup configs & evals
        cfg_path = tmp_path / "models.yaml"
        _write_two_model_config(cfg_path)
        evals_dir = tmp_path / "evals"
        _write_mini_chart_eval(evals_dir / "mini-chart", port=port)

        # 3. Mock omp binary supporting models --json, --version, candidate mode, and judge mode
        mock_omp = _write_mock_omp(tmp_path / "omp")

        out_dir = tmp_path / "output"
        runner = CliRunner()
        res = runner.invoke(
            app,
            [
                "all",
                "--config",
                str(cfg_path),
                "--evals-dir",
                str(evals_dir),
                "--output-dir",
                str(out_dir),
                "--omp-bin",
                str(mock_omp),
            ],
        )
        assert res.exit_code == 0, res.output

        trial_one = out_dir / "001"
        summary = json.loads((trial_one / "_reports" / "summary.json").read_text(encoding="utf-8"))
        assert summary["trial_id"] == "001"
        assert summary["leaderboard"][0]["model_slug"] == "model-good"
        assert summary["leaderboard"][0]["avg_score"] == 90.0
        assert summary["leaderboard"][1]["model_slug"] == "model-broken"
        assert summary["leaderboard"][1]["avg_score"] == 30.0
        assert (trial_one / "model-good" / "mini-chart" / "chart.html").exists()
        assert (trial_one / "_reports" / "report.html").exists()
        assert (out_dir / "_references" / "mini-chart" / "ref-style-viewport.png").exists()

        # Resume check: re-running `run --trial 001` skips both completed candidates without creating 002
        res_resume = runner.invoke(
            app,
            [
                "run",
                "--config",
                str(cfg_path),
                "--evals-dir",
                str(evals_dir),
                "--output-dir",
                str(out_dir),
                "--trial",
                "001",
                "--omp-bin",
                str(mock_omp),
            ],
        )
        assert res_resume.exit_code == 0, res_resume.output
        assert "skipped" in res_resume.output.lower()
        assert not (out_dir / "002").exists()

        # Running `run` without `--trial` allocates monotonic trial 002 and executes fresh
        res_next = runner.invoke(
            app,
            [
                "run",
                "--config",
                str(cfg_path),
                "--evals-dir",
                str(evals_dir),
                "--output-dir",
                str(out_dir),
                "--omp-bin",
                str(mock_omp),
            ],
        )
        assert res_next.exit_code == 0, res_next.output
        assert "skipped" not in res_next.output.lower()
        assert (out_dir / "002" / "model-good" / "mini-chart" / ".fair-eval" / "run.json").exists()
        run_002 = json.loads(
            (out_dir / "002" / "model-good" / "mini-chart" / ".fair-eval" / "run.json").read_text(
                encoding="utf-8"
            )
        )
        assert run_002["trial_id"] == "002"
        judge_001 = json.loads(
            (trial_one / "model-good" / "mini-chart" / ".fair-eval" / "judge.json").read_text(
                encoding="utf-8"
            )
        )
        if sys.platform == "darwin":
            assert run_002["sandbox_backend"] == "seatbelt"
            assert judge_001["sandbox_backend"] == "seatbelt"
    finally:
        srv.shutdown()
        srv.server_close()


def test_validate_command_and_missing_playwright_error(tmp_path: Path, monkeypatch):
    cfg_path = tmp_path / "models.yaml"
    _write_two_model_config(cfg_path)
    evals_dir = tmp_path / "evals"
    _write_mini_chart_eval(evals_dir / "mini-chart")
    mock_omp = _write_mock_omp(tmp_path / "omp")

    runner = CliRunner()
    ok = runner.invoke(
        app,
        [
            "validate",
            "--config",
            str(cfg_path),
            "--evals-dir",
            str(evals_dir),
            "--omp-bin",
            str(mock_omp),
        ],
    )
    assert ok.exit_code == 0, ok.output
    assert "Validation passed" in ok.output
    assert "Loaded 2 model(s) and 1 eval(s)." in ok.output

    # Missing model in catalog fails validate cleanly
    bad_cfg = tmp_path / "bad-models.yaml"
    bad_cfg.write_text(
        cfg_path.read_text(encoding="utf-8").replace("mock/broken", "mock/nonexistent"),
        encoding="utf-8",
    )
    bad = runner.invoke(
        app,
        [
            "validate",
            "--config",
            str(bad_cfg),
            "--evals-dir",
            str(evals_dir),
            "--omp-bin",
            str(mock_omp),
        ],
    )
    assert bad.exit_code != 0
    assert "Unresolved models" in bad.output

    # Missing or empty Playwright Chromium binary raises RuntimeError and fails validate
    class _FakePlaywrightCtx:
        def __init__(self, exe_path: str) -> None:
            self._exe_path = exe_path

        def __enter__(self):
            return SimpleNamespace(chromium=SimpleNamespace(executable_path=self._exe_path))

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr("fair_eval.cli.sync_playwright", lambda: _FakePlaywrightCtx(""))
    with pytest.raises(RuntimeError, match="playwright install chromium"):
        check_playwright_chromium()

    monkeypatch.setattr(
        "fair_eval.cli.sync_playwright",
        lambda: _FakePlaywrightCtx(str(tmp_path / "missing-chromium")),
    )
    with pytest.raises(RuntimeError, match="playwright install chromium"):
        check_playwright_chromium()

    missing_pw = runner.invoke(
        app,
        [
            "validate",
            "--config",
            str(cfg_path),
            "--evals-dir",
            str(evals_dir),
            "--omp-bin",
            str(mock_omp),
        ],
    )
    assert missing_pw.exit_code != 0
    assert "playwright install chromium" in missing_pw.output


def test_individual_subcommands_and_matrix_filtering(tmp_path: Path):
    cfg_path = tmp_path / "models.yaml"
    _write_two_model_config(cfg_path)
    evals_dir = tmp_path / "evals"
    _write_mini_chart_eval(evals_dir / "eval-one")
    _write_mini_chart_eval(evals_dir / "eval-two")
    mock_omp = _write_mock_omp(tmp_path / "omp")
    out_dir = tmp_path / "output"
    runner = CliRunner()

    # Report with no trials yet fails cleanly
    no_trials = runner.invoke(
        app,
        [
            "report",
            "--config",
            str(cfg_path),
            "--evals-dir",
            str(evals_dir),
            "--output-dir",
            str(out_dir),
        ],
    )
    assert no_trials.exit_code == 1
    assert "No trial directories" in no_trials.output

    # Invalid --trial exits cleanly with error
    bad_trial = runner.invoke(
        app,
        [
            "report",
            "--config",
            str(cfg_path),
            "--evals-dir",
            str(evals_dir),
            "--output-dir",
            str(out_dir),
            "--trial",
            "../bad",
        ],
    )
    assert bad_trial.exit_code == 1
    assert "Invalid trial ID" in bad_trial.output

    # Invalid filter slug exits cleanly with error
    bad_filter = runner.invoke(
        app,
        [
            "report",
            "--config",
            str(cfg_path),
            "--evals-dir",
            str(evals_dir),
            "--output-dir",
            str(out_dir),
            "--models",
            "does-not-exist",
        ],
    )
    assert bad_filter.exit_code != 0
    assert "Unknown model slugs" in bad_filter.output

    # Run each subcommand individually filtered to model-good & eval-one
    common_args = [
        "--config",
        str(cfg_path),
        "--evals-dir",
        str(evals_dir),
        "--output-dir",
        str(out_dir),
    ]
    res_prep = runner.invoke(app, ["prepare", *common_args, "--evals", "eval-one"])
    assert res_prep.exit_code == 0, res_prep.output

    res_run = runner.invoke(
        app,
        [
            "run",
            *common_args,
            "--models",
            "model-good",
            "--evals",
            "eval-one",
            "--concurrency",
            "1",
            "--omp-bin",
            str(mock_omp),
        ],
    )
    assert res_run.exit_code == 0, res_run.output
    assert (out_dir / "001").is_dir()

    res_verify = runner.invoke(
        app, ["verify", *common_args, "--models", "model-good", "--evals", "eval-one"]
    )
    assert res_verify.exit_code == 0, res_verify.output
    assert "PASS" in res_verify.output

    res_judge = runner.invoke(
        app,
        [
            "judge",
            *common_args,
            "--models",
            "model-good",
            "--evals",
            "eval-one",
            "--omp-bin",
            str(mock_omp),
        ],
    )
    assert res_judge.exit_code == 0, res_judge.output
    assert "90.0" in res_judge.output

    res_report = runner.invoke(
        app, ["report", *common_args, "--models", "model-good", "--evals", "eval-one"]
    )
    assert res_report.exit_code == 0, res_report.output

    # --force with --trial 001 re-runs inside 001 instead of allocating 002
    res_force = runner.invoke(
        app,
        [
            "run",
            *common_args,
            "--trial",
            "001",
            "--models",
            "model-good",
            "--evals",
            "eval-one",
            "--force",
            "--omp-bin",
            str(mock_omp),
        ],
    )
    assert res_force.exit_code == 0, res_force.output
    assert "skipped" not in res_force.output.lower()
    assert not (out_dir / "002").exists()

    trial_one = out_dir / "001"
    assert not (trial_one / "model-broken").exists()
    assert not (trial_one / "model-good" / "eval-two").exists()
    summary = json.loads((trial_one / "_reports" / "summary.json").read_text(encoding="utf-8"))
    assert summary["trial_id"] == "001"
    assert [row["model_slug"] for row in summary["leaderboard"]] == ["model-good"]
    assert summary["evals"] == ["eval-one"]


def test_cli_handles_playwright_error_with_rich_markup_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from playwright.async_api import Error as AsyncPlaywrightError
    from playwright.sync_api import Error as SyncPlaywrightError

    cfg_path = tmp_path / "models.yaml"
    _write_two_model_config(cfg_path)
    evals_dir = tmp_path / "evals"
    _write_mini_chart_eval(evals_dir / "mini-chart")
    mock_omp = _write_mock_omp(tmp_path / "omp")
    out_dir = tmp_path / "output"
    runner = CliRunner()

    async def _boom_prepare(*args, **kwargs):
        raise AsyncPlaywrightError("Browser error [bold]markup[/broken] in prepare")

    monkeypatch.setattr("fair_eval.cli.prepare_all", _boom_prepare)
    res_prep = runner.invoke(
        app,
        [
            "prepare",
            "--config",
            str(cfg_path),
            "--evals-dir",
            str(evals_dir),
            "--output-dir",
            str(out_dir),
        ],
    )
    assert res_prep.exit_code == 1, res_prep.output
    assert isinstance(res_prep.exception, SystemExit)
    assert "[bold]markup[/broken]" in res_prep.output
    assert "Traceback" not in res_prep.output

    (out_dir / "001").mkdir(parents=True)

    async def _boom_verify(*args, **kwargs):
        raise AsyncPlaywrightError("Verify error [bold]markup[/broken] in verify")

    monkeypatch.setattr("fair_eval.cli.verify_matrix", _boom_verify)
    res_verify = runner.invoke(
        app,
        [
            "verify",
            "--config",
            str(cfg_path),
            "--evals-dir",
            str(evals_dir),
            "--output-dir",
            str(out_dir),
        ],
    )
    assert res_verify.exit_code == 1, res_verify.output
    assert isinstance(res_verify.exception, SystemExit)
    assert "[bold]markup[/broken]" in res_verify.output
    assert "Traceback" not in res_verify.output

    def _boom_sync_pw():
        raise SyncPlaywrightError("Sync error [bold]markup[/broken]")

    monkeypatch.setattr("fair_eval.cli.check_playwright_chromium", _boom_sync_pw)
    res_val = runner.invoke(
        app,
        [
            "validate",
            "--config",
            str(cfg_path),
            "--evals-dir",
            str(evals_dir),
            "--omp-bin",
            str(mock_omp),
        ],
    )
    assert res_val.exit_code == 1, res_val.output
    assert isinstance(res_val.exception, SystemExit)
    assert "[bold]markup[/broken]" in res_val.output
    assert "Traceback" not in res_val.output

    # Dynamic warnings in validate / prepare must also escape Rich markup
    monkeypatch.setattr("fair_eval.cli.check_playwright_chromium", lambda: None)
    monkeypatch.setattr(
        "fair_eval.cli.validate_omp_models",
        lambda *a, **kw: ["Warning with [bold]markup[/broken] inside"],
    )
    res_warn = runner.invoke(
        app,
        [
            "validate",
            "--config",
            str(cfg_path),
            "--evals-dir",
            str(evals_dir),
            "--omp-bin",
            str(mock_omp),
        ],
    )
    assert res_warn.exit_code == 0, res_warn.output
    assert "[bold]markup[/broken]" in res_warn.output


def test_cli_no_sandbox_flag_and_fail_closed_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg_path = tmp_path / "models.yaml"
    _write_two_model_config(cfg_path)
    evals_dir = tmp_path / "evals"
    _write_mini_chart_eval(evals_dir / "mini-chart")
    mock_omp = _write_mock_omp(tmp_path / "omp")
    out_dir = tmp_path / "output"
    runner = CliRunner()

    # --no-sandbox prints warning and records sandbox_backend == "off"
    res = runner.invoke(
        app,
        [
            "all",
            "--config",
            str(cfg_path),
            "--evals-dir",
            str(evals_dir),
            "--output-dir",
            str(out_dir),
            "--models",
            "model-good",
            "--evals",
            "mini-chart",
            "--omp-bin",
            str(mock_omp),
            "--no-sandbox",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "sandbox is disabled" in res.output.lower()
    run_meta = json.loads(
        (out_dir / "001" / "model-good" / "mini-chart" / ".fair-eval" / "run.json").read_text(
            encoding="utf-8"
        )
    )
    judge_meta = json.loads(
        (out_dir / "001" / "model-good" / "mini-chart" / ".fair-eval" / "judge.json").read_text(
            encoding="utf-8"
        )
    )
    assert run_meta["sandbox_backend"] == "off"
    assert judge_meta["sandbox_backend"] == "off"

    # Fail-closed on unsupported platform / broken sandbox exits cleanly with code 1
    monkeypatch.setattr("fair_eval.sandbox.sys.platform", "linux")
    for subcmd in ("validate", "run", "judge", "all"):
        args = [
            subcmd,
            "--config",
            str(cfg_path),
            "--evals-dir",
            str(evals_dir),
            "--omp-bin",
            str(mock_omp),
        ]
        if subcmd != "validate":
            args.extend(["--output-dir", str(out_dir)])
        fail_res = runner.invoke(app, args)
        assert fail_res.exit_code == 1
        assert "Traceback" not in fail_res.output
        assert "--no-sandbox" in fail_res.output


def test_build_deny_paths_normalizes_relative_and_cli_relative_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    real_ws = tmp_path / "real_ws"
    real_ws.mkdir()
    link_ws = tmp_path / "link_ws"
    link_ws.symlink_to(real_ws)

    _write_two_model_config(real_ws / "models.yaml")
    _write_mini_chart_eval(real_ws / "evals" / "mini-chart")
    mock_omp = _write_mock_omp(tmp_path / "omp")

    monkeypatch.chdir(tmp_path)
    deny_paths = _build_deny_paths(
        Path("link_ws/models.yaml"), Path("link_ws/evals"), Path("link_ws/output")
    )
    assert deny_paths
    assert all(p.is_absolute() for p in deny_paths)
    assert (tmp_path.resolve() / "link_ws" / "evals") in deny_paths
    assert (real_ws / "evals").resolve() in deny_paths
    assert (real_ws / "models.yaml").resolve() in deny_paths
    assert (real_ws / "output").resolve() in deny_paths

    monkeypatch.chdir(real_ws)
    runner = CliRunner()
    val_res = runner.invoke(
        app,
        [
            "validate",
            "--config",
            "models.yaml",
            "--evals-dir",
            "evals",
            "--omp-bin",
            str(mock_omp),
        ],
    )
    assert val_res.exit_code == 0, val_res.output

    run_res = runner.invoke(
        app,
        [
            "run",
            "--config",
            "models.yaml",
            "--evals-dir",
            "evals",
            "--output-dir",
            "output",
            "--models",
            "model-good",
            "--evals",
            "mini-chart",
            "--omp-bin",
            str(mock_omp),
        ],
    )
    assert run_res.exit_code == 0, run_res.output


def test_multi_model_judge_e2e_pipeline(tmp_path: Path):
    mock_omp = tmp_path / "omp"
    mock_omp.write_text(
        """#!/usr/bin/env python3
import json, pathlib, sys

if sys.argv[1:3] == ["models", "--json"]:
    print(json.dumps({"models": [
        {"selector": "mock/good", "id": "good", "thinking": ["high"]},
        {"selector": "mock/judge-a", "id": "judge-a", "thinking": ["high"]},
        {"selector": "mock/judge-b", "id": "judge-b", "thinking": ["medium"]},
        {"selector": "mock/judge-c", "id": "judge-c", "thinking": ["high"]},
    ]}))
    sys.exit(0)

if sys.argv[1:2] == ["--version"]:
    print("omp/19.5.1")
    sys.exit(0)

args = sys.argv[1:]
model = next(a.split("=", 1)[1] for a in args if a.startswith("--model="))
cwd = pathlib.Path(next(a.split("=", 1)[1] for a in args if a.startswith("--cwd=")))
sess = pathlib.Path(next(a.split("=", 1)[1] for a in args if a.startswith("--session-dir=")))
sess.mkdir(parents=True, exist_ok=True)
(sess / "s.jsonl").write_text("{}\\n", encoding="utf-8")

score_by_judge = {"mock/judge-a": 7.0, "mock/judge-b": 8.0, "mock/judge-c": 9.0}
if model in score_by_judge:
    prompt = args[-1]
    cid = "Candidate-" + prompt.split("Candidate-")[1].split()[0].strip(".,:")
    val = score_by_judge[model]
    out = {
        "candidate_id": cid,
        "scores": [
            {"criterion_id": "acc", "score": val, "evidence": f"checked by {model}"},
            {"criterion_id": "ux", "score": val, "evidence": f"checked by {model}"},
        ],
        "strengths": ["ok"],
        "weaknesses": [],
        "overall_comment": f"comment {model}",
    }
    print(json.dumps({"type": "yield", "data": out, "cost_usd": 0.01}))
    sys.exit(0)

if model == "mock/good":
    (cwd / "chart.html").write_text(
        "<html><head><title>Good</title></head><body><svg width='400' height='200'>"
        "<circle cx='200' cy='100' r='40' fill='blue'/></svg></body></html>",
        encoding="utf-8",
    )
    print(json.dumps({"type": "result", "usage": {"input_tokens": 100, "output_tokens": 50}, "cost_usd": 0.05}))
    sys.exit(0)
""",
        encoding="utf-8",
    )
    mock_omp.chmod(mock_omp.stat().st_mode | stat.S_IEXEC)

    cfg_path = tmp_path / "models.yaml"
    cfg_path.write_text(
        """
defaults:
  max_time: "2m"
  max_cost: 1.0
  concurrency: 2
  judge_concurrency: 2
judges:
  - slug: "judge-a"
    model: "mock/judge-a"
    thinking: "high"
  - slug: "judge-b"
    model: "mock/judge-b"
    thinking: "medium"
  - slug: "judge-c"
    model: "mock/judge-c"
    thinking: "high"
models:
  - slug: "model-good"
    model: "mock/good"
    thinking: "high"
""",
        encoding="utf-8",
    )
    evals_dir = tmp_path / "evals"
    _write_mini_chart_eval(evals_dir / "mini-chart")
    out_dir = tmp_path / "output"
    runner = CliRunner()

    res = runner.invoke(
        app,
        [
            "all",
            "--config",
            str(cfg_path),
            "--evals-dir",
            str(evals_dir),
            "--output-dir",
            str(out_dir),
            "--omp-bin",
            str(mock_omp),
            "--no-sandbox",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "80.0 (±8.2, 3/3)" in res.output

    meta_dir = out_dir / "001" / "model-good" / "mini-chart" / ".fair-eval"
    for slug in ("judge-a", "judge-b", "judge-c"):
        assert (meta_dir / "judges" / f"{slug}.json").exists()

    agg = json.loads((meta_dir / "judge.json").read_text(encoding="utf-8"))
    assert agg["schema_version"] == 2
    assert agg["judge_count"] == 3
    assert agg["weighted_total"] == 80.0
    assert agg["score_std"] == 8.16
    assert agg["score_spread"] == 20.0

    summary = json.loads((out_dir / "001" / "_reports" / "summary.json").read_text(encoding="utf-8"))
    assert summary["schema_version"] == 2
    assert summary["leaderboard"][0]["avg_score"] == 80.0
    assert summary["leaderboard"][0]["avg_score_std"] == 8.16

    # Re-running `judge --concurrency 3` hits cache for all 3 judges
    res_judge = runner.invoke(
        app,
        [
            "judge",
            "--config",
            str(cfg_path),
            "--evals-dir",
            str(evals_dir),
            "--output-dir",
            str(out_dir),
            "--trial",
            "001",
            "--concurrency",
            "3",
            "--omp-bin",
            str(mock_omp),
            "--no-sandbox",
        ],
    )
    assert res_judge.exit_code == 0, res_judge.output
    assert "skipped" in res_judge.output.lower()
