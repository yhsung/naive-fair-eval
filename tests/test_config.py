import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from fair_eval.config import (
    DefaultsConfig,
    EvalConfig,
    ModelSpec,
    RubricItem,
    effective_max_cost,
    effective_max_time,
    effective_thinking,
    filter_matrix,
    load_all_evals,
    load_benchmark_config,
    load_eval_config,
)
from fair_eval.io_utils import atomic_write_json, ensure_within_dir, parse_duration_seconds


def test_parse_duration_seconds():
    assert parse_duration_seconds(90) == 90.0
    assert parse_duration_seconds("45") == 45.0
    assert parse_duration_seconds("15m") == 900.0
    assert parse_duration_seconds("1.5h") == 5400.0
    with pytest.raises(ValueError):
        parse_duration_seconds("abc")
    with pytest.raises(ValueError):
        parse_duration_seconds("-5m")


def test_atomic_write_json_and_ensure_within_dir(tmp_path: Path):
    target = tmp_path / "sub" / "data.json"
    atomic_write_json(target, {"ok": True, "count": 3})
    assert json.loads(target.read_text(encoding="utf-8")) == {"ok": True, "count": 3}

    safe = ensure_within_dir(tmp_path / "sub" / "data.json", tmp_path)
    assert safe == target.resolve()
    with pytest.raises(ValueError):
        ensure_within_dir(tmp_path.parent / "outside", tmp_path)


def test_load_repo_configs_and_evals():
    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_benchmark_config(repo_root / "config" / "models.yaml")
    assert len(cfg.models) >= 2
    assert cfg.judge.model

    evals = load_all_evals(repo_root / "evals")
    slugs = {e.slug for e in evals}
    assert slugs == {"arcade-games", "opencode-go-chart"}

    arcade = next(e for e in evals if e.slug == "arcade-games")
    assert sum(r.weight for r in arcade.rubric) == 100
    assert "web_search" not in arcade.tools
    assert "write snake, 2048, flappy-bird" in arcade.prompt

    chart = next(e for e in evals if e.slug == "opencode-go-chart")
    assert sum(r.weight for r in chart.rubric) == 100
    assert "web_search" in chart.tools
    assert len(chart.reference_urls) == 2

    sel_models, sel_evals = filter_matrix(cfg, evals, [cfg.models[0].slug], ["arcade-games"])
    assert [m.slug for m in sel_models] == [cfg.models[0].slug]
    assert [e.slug for e in sel_evals] == ["arcade-games"]


def test_reject_duplicate_model_slugs_and_bad_paths(tmp_path: Path):
    cfg_file = tmp_path / "models.yaml"
    cfg_file.write_text(
        """
defaults:
  max_time: "10m"
  max_cost: 1.0
  concurrency: 1
judge:
  model: "github-copilot/claude-sonnet-5.5"
models:
  - slug: "dup-slug"
    model: "m1"
  - slug: "dup-slug"
    model: "m2"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_benchmark_config(cfg_file)

    bad_slug_file = tmp_path / "bad.yaml"
    bad_slug_file.write_text(
        """
judge:
  model: "github-copilot/claude-sonnet-5.5"
models:
  - slug: "../escape"
    model: "m1"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_benchmark_config(bad_slug_file)


def test_reject_rubric_weight_not_100_and_folder_mismatch(tmp_path: Path):
    eval_dir = tmp_path / "my-eval"
    eval_dir.mkdir()
    (eval_dir / "prompt.md").write_text("Build a demo", encoding="utf-8")
    (eval_dir / "eval.yaml").write_text(
        """
slug: "my-eval"
title: "Demo"
tools: ["read", "write"]
verify:
  profile: "generic"
  expected_html_count: 1
rubric:
  - id: "a"
    name: "A"
    weight: 40
    description: "desc"
  - id: "b"
    name: "B"
    weight: 50
    description: "desc"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_eval_config(eval_dir)

    mismatch_dir = tmp_path / "wrong-name"
    mismatch_dir.mkdir()
    (mismatch_dir / "prompt.md").write_text("Build a demo", encoding="utf-8")
    (mismatch_dir / "eval.yaml").write_text(
        """
slug: "different-name"
title: "Demo"
tools: ["read"]
rubric:
  - id: "a"
    name: "A"
    weight: 100
    description: "desc"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_eval_config(mismatch_dir)


def test_effective_helpers_and_thinking_validation(tmp_path: Path):
    defaults = DefaultsConfig(max_time="15m", max_cost=2.0, concurrency=2, thinking="medium")
    m_inherit = ModelSpec(slug="m-inherit", model="provider/m1")
    m_override = ModelSpec(slug="m-override", model="provider/m2", thinking="xhigh")
    assert effective_thinking(m_inherit, defaults) == "medium"
    assert effective_thinking(m_override, defaults) == "xhigh"

    with pytest.raises(ValidationError):
        ModelSpec(slug="m-bad-thinking", model="provider/m3", thinking="ultra")

    rubric = [RubricItem(id="r1", name="R1", weight=100, description="d")]
    eval_inherit = EvalConfig(
        slug="e-inherit", title="E1", tools=["read"], rubric=rubric, prompt="hello"
    )
    eval_override = EvalConfig(
        slug="e-override",
        title="E2",
        tools=["read"],
        max_time="30m",
        max_cost=5.0,
        rubric=rubric,
        prompt="hello",
    )
    assert effective_max_time(eval_inherit, defaults) == "15m"
    assert effective_max_cost(eval_inherit, defaults) == 2.0
    assert effective_max_time(eval_override, defaults) == "30m"
    assert effective_max_cost(eval_override, defaults) == 5.0

    with pytest.raises(ValueError):
        parse_duration_seconds(True)

    root = tmp_path / "root"
    root.mkdir()
    sibling = tmp_path / "root_sibling"
    sibling.mkdir()
    assert ensure_within_dir(root, root) == root.resolve()
    with pytest.raises(ValueError):
        ensure_within_dir(sibling, root)
