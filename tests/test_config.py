import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from fair_eval.config import (
    DefaultsConfig,
    EvalConfig,
    ModelSpec,
    RubricItem,
    SandboxConfig,
    effective_max_cost,
    effective_max_time,
    effective_thinking,
    filter_matrix,
    load_all_evals,
    load_benchmark_config,
    load_eval_config,
)
from fair_eval.io_utils import (
    allocate_next_trial_dir,
    atomic_write_json,
    ensure_within_dir,
    format_trial_id,
    latest_trial_id,
    list_trial_dirs,
    parse_duration_seconds,
    parse_trial_id,
    resolve_trial_dir,
    validate_trial_selector,
)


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
    assert slugs == {"arcade-games", "gdpval", "opencode-go-chart"}

    arcade = next(e for e in evals if e.slug == "arcade-games")
    assert sum(r.weight for r in arcade.rubric) == 100
    assert "web_search" not in arcade.tools
    assert "write snake, 2048, flappy-bird" in arcade.prompt

    chart = next(e for e in evals if e.slug == "opencode-go-chart")
    assert sum(r.weight for r in chart.rubric) == 100
    assert "web_search" in chart.tools
    assert len(chart.reference_urls) == 2

    gdp = next(e for e in evals if e.slug == "gdpval")
    assert gdp.kind == "gdpval"
    assert gdp.gdpval is not None
    assert gdp.gdpval.default_subset == "stratified-18"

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


def test_trial_id_helpers_and_monotonic_allocation(tmp_path: Path):
    import os

    assert format_trial_id(1) == "001"
    assert format_trial_id(12) == "012"
    assert format_trial_id(1000) == "1000"
    assert parse_trial_id("1") == "001"
    assert parse_trial_id(" 042 ") == "042"
    for bad_int in (0, -1, True):
        with pytest.raises(ValueError):
            format_trial_id(bad_int)
    for bad_str in ("", "0", "000", "-5", "abc", "../001", "001/sub"):
        with pytest.raises(ValueError):
            parse_trial_id(bad_str)

    out_dir = tmp_path / "output"
    assert list_trial_dirs(out_dir) == []
    assert latest_trial_id(out_dir) is None

    # No trials yet -> create_new=False raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        resolve_trial_dir(out_dir, None, create_new=False)
    with pytest.raises(FileNotFoundError):
        resolve_trial_dir(out_dir, "latest", create_new=False)
    with pytest.raises(FileNotFoundError):
        validate_trial_selector(out_dir, "latest")

    # Non-trial directories and symlinks are ignored by trial discovery
    out_dir.mkdir(parents=True)
    (out_dir / "_references").mkdir()
    (out_dir / "legacy-model").mkdir()
    os.symlink(tmp_path, out_dir / "999")

    t1_id, t1_dir = allocate_next_trial_dir(out_dir)
    assert (t1_id, t1_dir) == ("001", (out_dir / "001").resolve())
    t2_id, t2_dir = allocate_next_trial_dir(out_dir)
    assert (t2_id, t2_dir) == ("002", (out_dir / "002").resolve())

    # Gap preservation: if 005 exists (and 001..002), next is 006
    (out_dir / "005").mkdir()
    t3_id, t3_dir = allocate_next_trial_dir(out_dir)
    assert (t3_id, t3_dir) == ("006", (out_dir / "006").resolve())
    assert [n for n, _ in list_trial_dirs(out_dir)] == [1, 2, 5, 6]
    assert latest_trial_id(out_dir) == "006"

    # Explicit selector resolves normalized IDs and 'latest'
    assert resolve_trial_dir(out_dir, "1", create_new=False) == ("001", (out_dir / "001").resolve())
    assert resolve_trial_dir(out_dir, "latest", create_new=False) == ("006", (out_dir / "006").resolve())

    # Unpadded existing directory '7' matches '--trial 007'
    (out_dir / "7").mkdir()
    assert resolve_trial_dir(out_dir, "007", create_new=False) == ("7", (out_dir / "7").resolve())

    # Missing explicit trial: create_new=False errors; create_new=True creates
    with pytest.raises(FileNotFoundError):
        resolve_trial_dir(out_dir, "010", create_new=False)
    assert resolve_trial_dir(out_dir, "10", create_new=True) == ("010", (out_dir / "010").resolve())

    # Symlink or regular file at trial path is rejected
    with pytest.raises(ValueError, match="symlink"):
        resolve_trial_dir(out_dir, "999", create_new=False)
    (out_dir / "011").write_text("not a dir", encoding="utf-8")
    with pytest.raises(ValueError, match="not a directory"):
        validate_trial_selector(out_dir, "11")


def test_sandbox_config_defaults_and_validation(tmp_path: Path):
    defaults_cfg = SandboxConfig()
    assert defaults_cfg.mode == "auto"
    assert defaults_cfg.extra_read_paths == []
    assert defaults_cfg.extra_write_paths == []

    # Backward compatibility: existing BenchmarkConfig YAML without `sandbox:` still validates
    minimal_yaml = tmp_path / "minimal.yaml"
    minimal_yaml.write_text(
        """
judge:
  model: "prov/judge"
models:
  - slug: "m1"
    model: "prov/m1"
""",
        encoding="utf-8",
    )
    loaded = load_benchmark_config(minimal_yaml)
    assert loaded.sandbox.mode == "auto"
    assert loaded.sandbox.extra_read_paths == []
    assert loaded.sandbox.extra_write_paths == []

    # Explicit valid sandbox block
    custom_yaml = tmp_path / "custom.yaml"
    custom_yaml.write_text(
        """
judge:
  model: "prov/judge"
sandbox:
  mode: "seatbelt"
  extra_read_paths:
    - "~/.aws"
  extra_write_paths:
    - "~/.omp/agent/agent.db"
models:
  - slug: "m1"
    model: "prov/m1"
""",
        encoding="utf-8",
    )
    custom = load_benchmark_config(custom_yaml)
    assert custom.sandbox.mode == "seatbelt"
    assert custom.sandbox.extra_read_paths == ["~/.aws"]
    assert custom.sandbox.extra_write_paths == ["~/.omp/agent/agent.db"]

    with pytest.raises(ValidationError):
        SandboxConfig(mode="invalid-mode")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        SandboxConfig(extra_read_paths=["   "])

    with pytest.raises(ValidationError):
        SandboxConfig(extra_write_paths=[""])


def test_multi_judge_config_and_slug_derivation(tmp_path: Path):
    from fair_eval.config import JudgeConfig, resolve_judge_configs

    # 3-judge YAML with mixed explicit and omitted slugs
    multi_yaml = tmp_path / "multi.yaml"
    multi_yaml.write_text(
        """
defaults:
  concurrency: 2
  judge_concurrency: 3
judges:
  - slug: "judge-a"
    model: "prov-a/model-1"
    thinking: "high"
    max_cost: 5.0
  - model: "prov-b/Model_2"
    thinking: "medium"
  - model: "prov-c/model-3"
    thinking: "low"
models:
  - slug: "m1"
    model: "prov/m1"
""",
        encoding="utf-8",
    )
    cfg = load_benchmark_config(multi_yaml)
    assert cfg.judge is None
    assert cfg.defaults.judge_concurrency == 3
    assert [j.slug for j in cfg.effective_judges] == ["judge-a", "model_2", "model-3"]
    assert [j.thinking for j in cfg.effective_judges] == ["high", "medium", "low"]

    # Legacy single judge remains compatible via effective_judges
    single_yaml = tmp_path / "single.yaml"
    single_yaml.write_text(
        """
judge:
  model: "prov/my-judge"
  thinking: "high"
models:
  - slug: "m1"
    model: "prov/m1"
""",
        encoding="utf-8",
    )
    single_cfg = load_benchmark_config(single_yaml)
    assert single_cfg.judge is not None
    assert len(single_cfg.effective_judges) == 1
    assert single_cfg.effective_judges[0].slug == "my-judge"

    # Same model with different thinking auto-disambiguates slugs
    disambig = resolve_judge_configs(
        [
            JudgeConfig(model="prov/shared", thinking="low"),
            JudgeConfig(model="prov/shared", thinking="high"),
        ]
    )
    assert [j.slug for j in disambig] == ["shared-low", "shared-high"]

    # Identical model + thinking without distinct slug fails
    with pytest.raises(ValueError, match="Duplicate judge slug"):
        resolve_judge_configs(
            [
                JudgeConfig(model="prov/shared", thinking="high"),
                JudgeConfig(model="prov/shared", thinking="high"),
            ]
        )

    # Both judge and judges configured fails
    both_yaml = tmp_path / "both.yaml"
    both_yaml.write_text(
        """
judge:
  model: "prov/j1"
judges:
  - model: "prov/j2"
models:
  - slug: "m1"
    model: "prov/m1"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="not both"):
        load_benchmark_config(both_yaml)

    # Neither judge nor judges configured fails
    neither_yaml = tmp_path / "neither.yaml"
    neither_yaml.write_text(
        """
models:
  - slug: "m1"
    model: "prov/m1"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="must be configured"):
        load_benchmark_config(neither_yaml)

    # Empty judges list fails
    empty_yaml = tmp_path / "empty.yaml"
    empty_yaml.write_text(
        """
judges: []
models:
  - slug: "m1"
    model: "prov/m1"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="must not be empty"):
        load_benchmark_config(empty_yaml)


def test_effective_judge_concurrency():
    from fair_eval.config import effective_judge_concurrency

    with pytest.raises(ValidationError):
        DefaultsConfig(judge_concurrency=0)

    d_default = DefaultsConfig(concurrency=2)
    assert effective_judge_concurrency(d_default) == 2
    assert effective_judge_concurrency(d_default, override=4) == 4

    d_custom = DefaultsConfig(concurrency=2, judge_concurrency=3)
    assert effective_judge_concurrency(d_custom) == 3
    assert effective_judge_concurrency(d_custom, override=5) == 5

    with pytest.raises(ValueError, match="concurrency must be >= 1"):
        effective_judge_concurrency(d_custom, override=0)
