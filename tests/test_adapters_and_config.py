from pathlib import Path

import pytest
from pydantic import ValidationError

from fair_eval.config import EvalConfig, GdpvalConfig, load_eval_config


def test_gdpval_eval_config_loads_without_prompt_or_rubric(tmp_path: Path):
    eval_dir = tmp_path / "gdpval"
    eval_dir.mkdir()
    (eval_dir / "eval.yaml").write_text(
        """
kind: "gdpval"
slug: "gdpval"
title: "GDPval-AA Real-World Knowledge Work"
tools:
  - read
  - write
  - bash
max_time: "20m"
max_cost: 3.0
""",
        encoding="utf-8",
    )

    cfg = load_eval_config(eval_dir)
    assert cfg.kind == "gdpval"
    assert cfg.prompt is None
    assert cfg.rubric == []
    assert cfg.reference_urls == []
    assert cfg.eval_dir == eval_dir.resolve()
    assert cfg.gdpval is not None
    assert cfg.gdpval.dataset_repo == "openai/gdpval"
    assert cfg.gdpval.revision == "main"
    assert cfg.gdpval.default_subset == "stratified-18"
    assert cfg.gdpval.include_gold_deliverables is True
    assert cfg.gdpval.max_rendered_pages_per_file == 6
    assert cfg.gdpval.candidate_image_cap == 8
    assert cfg.gdpval.gold_image_cap == 4


def test_gdpval_and_omp_html_mutual_exclusion_validation(tmp_path: Path):
    # omp_html remains the default and rejects gdpval block
    omp_dir = tmp_path / "omp-bad"
    omp_dir.mkdir()
    (omp_dir / "prompt.md").write_text("Build a game", encoding="utf-8")
    (omp_dir / "eval.yaml").write_text(
        """
slug: "omp-bad"
title: "Bad"
tools: ["read", "write"]
rubric:
  - id: "q"
    name: "Q"
    weight: 100
    description: "desc"
gdpval:
  default_subset: "full"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="gdpval"):
        load_eval_config(omp_dir)

    # omp_html without prompt.md still raises FileNotFoundError
    missing_prompt_dir = tmp_path / "omp-no-prompt"
    missing_prompt_dir.mkdir()
    (missing_prompt_dir / "eval.yaml").write_text(
        """
slug: "omp-no-prompt"
title: "No Prompt"
tools: ["read"]
rubric:
  - id: "q"
    name: "Q"
    weight: 100
    description: "desc"
""",
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="prompt.md"):
        load_eval_config(missing_prompt_dir)

    # gdpval rejects top-level rubric and reference_urls
    with pytest.raises(ValidationError, match="rubric"):
        EvalConfig(
            kind="gdpval",
            slug="gdpval",
            title="GDPval",
            tools=["read"],
            rubric=[{"id": "a", "name": "A", "weight": 100, "description": "d"}],  # type: ignore[list-item]
        )

    with pytest.raises(ValidationError, match="reference_urls"):
        EvalConfig(
            kind="gdpval",
            slug="gdpval",
            title="GDPval",
            tools=["read"],
            reference_urls=[{"id": "ref", "url": "https://example.com"}],  # type: ignore[list-item]
        )

    # GdpvalConfig bounds validation
    with pytest.raises(ValidationError):
        GdpvalConfig(max_rendered_pages_per_file=0)
    with pytest.raises(ValidationError):
        GdpvalConfig(default_subset="../bad")


async def test_adapter_registry_and_omp_html_delegation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from fair_eval.adapters import AdapterContext, TaskFilter, get_adapter, list_adapters
    from fair_eval.config import BenchmarkConfig, JudgeConfig, ModelSpec, RubricItem

    assert TaskFilter().is_empty is True
    assert TaskFilter(subset="full").is_empty is False
    assert "omp_html" in list_adapters()

    adapter = get_adapter("omp_html")
    assert adapter.kind == "omp_html"

    with pytest.raises(ValueError, match="Unknown eval adapter kind"):
        get_adapter("does-not-exist")

    cfg = BenchmarkConfig(
        judge=JudgeConfig(model="mock/judge"),
        models=[ModelSpec(slug="m1", model="mock/m1")],
    )
    ev = EvalConfig(
        slug="demo",
        title="Demo",
        tools=["read", "write"],
        rubric=[RubricItem(id="q", name="Q", weight=100, description="d")],
        prompt="Build demo",
    )
    ctx = AdapterContext(
        config=cfg,
        output_dir=tmp_path / "output",
        references_root=tmp_path / "output",
        force=True,
    )

    called: dict[str, object] = {}

    async def _fake_prepare_all(evals, output_dir, force=False):
        called["prepare"] = ([e.slug for e in evals], output_dir, force)
        return {}

    async def _fake_verify_matrix(models, evals, output_dir, force=False):
        called["verify"] = ([m.slug for m in models], [e.slug for e in evals], output_dir, force)
        return []

    monkeypatch.setattr("fair_eval.adapters.omp_html.prepare_all", _fake_prepare_all)
    monkeypatch.setattr("fair_eval.adapters.omp_html.verify_matrix", _fake_verify_matrix)

    prep_summary = await adapter.prepare(ev, ctx)
    assert prep_summary.eval_slug == "demo"
    assert prep_summary.item_count == 0
    assert called["prepare"] == (["demo"], tmp_path / "output", True)

    verify_res = await adapter.verify_matrix([ev], [cfg.models[0]], ctx)
    assert verify_res == []
    assert called["verify"] == (["m1"], ["demo"], tmp_path / "output", True)


async def test_check_playwright_chromium_pf1_hook_and_run_judge_delegation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from types import SimpleNamespace

    import fair_eval.cli
    from fair_eval.adapters import AdapterContext, get_adapter
    from fair_eval.adapters.omp_html import check_playwright_chromium
    from fair_eval.config import BenchmarkConfig, JudgeConfig, ModelSpec, RubricItem

    class _FakePlaywrightCtx:
        def __init__(self, exe_path: str) -> None:
            self._exe_path = exe_path

        def __enter__(self):
            return SimpleNamespace(chromium=SimpleNamespace(executable_path=self._exe_path))

        def __exit__(self, exc_type, exc, tb):
            return False

    # PF-1: check_playwright_chromium honors monkeypatches on fair_eval.cli.sync_playwright
    monkeypatch.setattr(fair_eval.cli, "sync_playwright", lambda: _FakePlaywrightCtx(""))
    with pytest.raises(RuntimeError, match="playwright install chromium"):
        check_playwright_chromium()

    existing_exe = tmp_path / "chromium"
    existing_exe.write_text("bin", encoding="utf-8")
    monkeypatch.setattr(
        fair_eval.cli, "sync_playwright", lambda: _FakePlaywrightCtx(str(existing_exe))
    )
    check_playwright_chromium()

    adapter = get_adapter("omp_html")
    cfg = BenchmarkConfig(
        judge=JudgeConfig(model="mock/judge"),
        models=[ModelSpec(slug="m1", model="mock/m1")],
    )
    ev = EvalConfig(
        slug="demo",
        title="Demo",
        tools=["read", "write"],
        rubric=[RubricItem(id="q", name="Q", weight=100, description="d")],
        prompt="Build demo",
    )
    ctx = AdapterContext(
        config=cfg,
        output_dir=tmp_path / "output",
        references_root=tmp_path / "refs",
        trial_id="001",
        omp_bin="/mock/omp",
        concurrency=2,
        force=True,
    )

    assert adapter.validate(ev, ctx) == []

    called: dict[str, object] = {}

    async def _fake_run_matrix(**kwargs):
        called["run"] = kwargs
        return []

    async def _fake_judge_matrix(**kwargs):
        called["judge"] = kwargs
        return []

    monkeypatch.setattr("fair_eval.adapters.omp_html.run_matrix", _fake_run_matrix)
    monkeypatch.setattr("fair_eval.adapters.omp_html.judge_matrix", _fake_judge_matrix)

    assert await adapter.run_matrix([ev], [cfg.models[0]], ctx) == []
    assert called["run"]["output_dir"] == tmp_path / "output"
    assert called["run"]["trial_id"] == "001"
    assert called["run"]["omp_bin"] == "/mock/omp"
    assert called["run"]["concurrency"] == 2
    assert called["run"]["force"] is True
    assert [e.slug for e in called["run"]["evals"]] == ["demo"]
    assert [m.slug for m in called["run"]["models"]] == ["m1"]

    assert await adapter.judge_matrix([ev], [cfg.models[0]], ctx) == []
    assert called["judge"]["output_dir"] == tmp_path / "output"
    assert called["judge"]["references_root"] == tmp_path / "refs"
    assert called["judge"]["omp_bin"] == "/mock/omp"
    assert called["judge"]["concurrency"] == 2
    assert called["judge"]["force"] is True
    assert [e.slug for e in called["judge"]["evals"]] == ["demo"]
    assert [m.slug for m in called["judge"]["models"]] == ["m1"]

    # Both omp_html.<fn> and cli.<fn> monkeypatches are honored when fair_eval.cli is imported
    async def _fake_cli_prepare(evals, output_dir, force=False):
        called["cli_prepare"] = ([e.slug for e in evals], output_dir, force)
        return {}

    monkeypatch.setattr(fair_eval.cli, "prepare_all", _fake_cli_prepare)
    await adapter.prepare(ev, ctx)
    assert called["cli_prepare"] == (["demo"], tmp_path / "refs", True)

    async def _fake_adapter_prepare(evals, output_dir, force=False):
        called["adapter_prepare"] = ([e.slug for e in evals], output_dir, force)
        return {}

    monkeypatch.setattr("fair_eval.adapters.omp_html.prepare_all", _fake_adapter_prepare)
    await adapter.prepare(ev, ctx)
    assert called["adapter_prepare"] == (["demo"], tmp_path / "refs", True)


def test_repo_gdpval_eval_and_stratified_18_subset():
    import yaml

    from fair_eval.config import load_eval_config

    repo_root = Path(__file__).resolve().parents[1]
    gdp_dir = repo_root / "evals" / "gdpval"
    cfg = load_eval_config(gdp_dir)
    assert cfg.kind == "gdpval"
    assert cfg.gdpval is not None
    assert cfg.gdpval.default_subset == "stratified-18"

    subset_path = gdp_dir / "subsets" / "stratified-18.yaml"
    assert subset_path.exists()
    subset = yaml.safe_load(subset_path.read_text(encoding="utf-8"))
    task_ids = subset["task_ids"]
    assert len(task_ids) == 18
    assert len(set(task_ids)) == 18


def test_cli_warns_when_task_filter_used_with_omp_html_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from typer.testing import CliRunner

    from fair_eval.cli import app

    cfg_path = tmp_path / "models.yaml"
    cfg_path.write_text(
        """
judge:
  model: "mock/judge"
models:
  - slug: "m1"
    model: "mock/m1"
""",
        encoding="utf-8",
    )
    evals_dir = tmp_path / "evals"
    omp_dir = evals_dir / "mini"
    omp_dir.mkdir(parents=True)
    (omp_dir / "prompt.md").write_text("Build a demo", encoding="utf-8")
    (omp_dir / "eval.yaml").write_text(
        """
slug: "mini"
title: "Mini"
tools: ["read", "write"]
rubric:
  - id: "q"
    name: "Q"
    weight: 100
    description: "desc"
""",
        encoding="utf-8",
    )

    monkeypatch.setattr("fair_eval.cli.prepare_all", lambda *a, **kw: _async_return({}))
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "prepare",
            "--config",
            str(cfg_path),
            "--evals-dir",
            str(evals_dir),
            "--output-dir",
            str(tmp_path / "output"),
            "--subset",
            "full",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "omp_html" in res.output
    assert "Warning:" in res.output


def test_cli_report_warns_when_task_filter_used_with_gdpval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from typer.testing import CliRunner

    from fair_eval.cli import app

    cfg_path = tmp_path / "models.yaml"
    cfg_path.write_text(
        """
judge:
  model: "mock/judge"
models:
  - slug: "m1"
    model: "mock/m1"
""",
        encoding="utf-8",
    )
    evals_dir = tmp_path / "evals"
    gdp_dir = evals_dir / "gdpval"
    gdp_dir.mkdir(parents=True)
    (gdp_dir / "eval.yaml").write_text(
        """
kind: "gdpval"
slug: "gdpval"
title: "GDPval"
tools: ["read", "write"]
""",
        encoding="utf-8",
    )
    out_dir = tmp_path / "output"
    trial_dir = out_dir / "001"
    trial_dir.mkdir(parents=True)
    reports_dir = trial_dir / "_reports"
    reports_dir.mkdir(parents=True)

    monkeypatch.setattr(
        "fair_eval.cli.generate_reports",
        lambda *a, **kw: (
            reports_dir / "summary.json",
            reports_dir / "leaderboard.md",
            reports_dir / "report.html",
        ),
    )

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "report",
            "--config",
            str(cfg_path),
            "--evals-dir",
            str(evals_dir),
            "--output-dir",
            str(out_dir),
            "--evals",
            "gdpval",
            "--subset",
            "full",
        ],
    )
    assert res.exit_code == 0, res.output
    normalized = " ".join(res.output.split())
    assert "Warning:" in normalized
    assert "--subset/--tasks/--sectors" in normalized
    assert "ignores" in normalized


async def _async_return(val):
    return val
