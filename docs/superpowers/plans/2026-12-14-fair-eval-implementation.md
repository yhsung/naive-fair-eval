# fair-eval Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `fair-eval`, an isolated, reproducible `omp`-based LLM evaluation benchmark suite (`validate` → `prepare` → `run` → `verify` → `judge` → `report` / `all`) supporting reasoning-effort (`--thinking`) variants, Playwright verification/screenshots, blind multimodal LLM-as-a-Judge scoring, and standalone HTML comparison reporting.

**Architecture:** Python 3.12+ modular CLI (`uv`-managed) where each stage reads and writes atomic JSON/PNG file contracts under `output/<model-slug>/<eval-slug>/.fair-eval/`, `output/_references/<eval-slug>/`, and `output/_reports/`. Candidate runs execute in empty `--cwd` directories with sterile `omp` isolation flags and temp `--session-dir`; metadata is written into `.fair-eval/` strictly after the `omp` process exits.

**Tech Stack:** Python 3.12+, `uv` (`UV_PYTHON_PREFERENCE=only-managed`), `typer`, `pydantic>=2`, `pyyaml`, `playwright`, `pillow`, `jinja2`, `rich`, `pytest`, `pytest-asyncio`, `ruff`, `omp v19.5.1+`.

**Spec:** `docs/superpowers/specs/2026-12-14-fair-eval-design.md`

## Global Constraints

- **Python Management**: All environment creation, dependency installation, and test execution MUST use `uv` with `UV_PYTHON_PREFERENCE=only-managed` (never `pip`, `virtualenv`, or Homebrew Python).
- **Slug & Path Safety**: `model.slug` and `eval.slug` MUST match `^[a-z0-9][a-z0-9._-]*$` with no duplicates; `eval.slug` MUST match its directory name; `ensure_within_dir(target, root)` MUST be verified before clearing any directory.
- **Thinking Levels**: Non-null `thinking` values MUST be one of `off | minimal | low | medium | high | xhigh | max | auto`.
- **Rubric Integrity**: `eval.yaml` rubric weights MUST sum to exactly `100`; Python MUST recompute `weighted_total = sum((score / 10.0) * weight)` on `[0, 100]` scale.
- **Sterile Candidate Execution**: Candidate `omp` commands MUST pass `-p --mode json --auto-approve --no-pty --no-title --no-skills --no-rules --no-context-files --no-extensions --no-lsp --no-prewalk --no-judge --no-spotlight --no-tools --tools=<csv> --model=<m> --smol=<m> --slow=<m> --plan=<m> [--thinking=<t>] --max-time=<t> --max-cost=<c> --cwd=<empty_pair_dir> --session-dir=<tmp_session_dir> -- <prompt_text>`.
- **Strict Blindness in Judge**: Judge staging directory and prompt MUST NEVER contain `model_slug`, `model_id`, `thinking`, `cost_usd`, `session.jsonl`, `omp-events.jsonl`, or any path containing `model_slug`.
- **No Anti-Bot Bypass**: In `prepare`, never bypass CAPTCHAs, Cloudflare challenges, or login walls; record a diagnostic `warning`, preserve the screenshot, and honor user-placed `manual_notes.md`.
- **Atomic File Writes**: All `.fair-eval/*.json` and `_reports/*` files MUST be written atomically (`.tmp-<pid>` + `fsync` + `os.replace`).
- **Built-in Evaluation Prompts (Verbatim)**:
  - `arcade-games`: `write snake, 2048, flappy-bird in 3 different html separately, the game need to be addictive`
  - `opencode-go-chart`:
    ```text
    依照
    https://artificialanalysis.ai/evaluations/artificial-analysis-intelligence-index?models=claude-fable-5-2-high%2Cgpt-6-2-astra-high%2Cgemini-4-carbon%2Cgemini-4-neon-high%2Cgpt-6-2-sol-high%2Cgemini-4-carbon-low%2Cclaude-fable-5-2-low%2Cclaude-opus-5-5-high%2Cgemini-4-hydrogen-high%2Cgpt-6-2-astra-low%2Cgemini-4-neon-low%2Cgpt-6-1-terra-high%2Cclaude-sonnet-5-5-high%2Cmuse-ember-1-1%2Cgpt-6-2-sol-low%2Cclaude-opus-5-5-low%2Cdeepseek-v4-1-flash-1017%2Cclaude-haiku-5-5-high%2Cgpt-6-1-terra-low%2Cqwen3-8-flash-next%2Cglm-5-3-flash%2Cgemini-4-hydrogen-low%2Cclaude-sonnet-5-5-low%2Ctencent-hy4-flash%2Cqwen4-35b-a3b-high%2Cgpt-6-luna-high%2Cclaude-haiku-5-5-low%2Cgpt-6-luna-low
    風格，把 https://opencode.ai/console/go opencode go model list 的 Intelligence Index vs. Cost per Task 圖畫出來，格式 HTML
    ```

## File Structure Map

| File | Responsibility |
| :--- | :--- |
| `pyproject.toml` | Project metadata, `fair-eval` console script entrypoint, runtime/dev dependencies, pytest/ruff config |
| `config/models.yaml` | Default tested models (including thinking variants), defaults (`max_time`, `max_cost`, `concurrency`), and single judge config |
| `evals/arcade-games/eval.yaml` & `prompt.md` | Evaluation 1 definition, local-only tool whitelist, `arcade_games` verify profile, and 4-criterion rubric |
| `evals/opencode-go-chart/eval.yaml` & `prompt.md` | Evaluation 2 definition, web-enabled tool whitelist, `reference_urls`, `data_chart` verify profile, and 4-criterion rubric |
| `src/fair_eval/__init__.py` | Package marker and version constant |
| `src/fair_eval/io_utils.py` | Atomic file/JSON writes, duration string parsing (`"15m"`, `"1h"`, `90`), and `Path.resolve()` containment checks |
| `src/fair_eval/config.py` | Pydantic models for `models.yaml` and `eval.yaml`, strict validators, and matrix filtering helpers |
| `src/fair_eval/omp_runner.py` | `omp models --json` validator, sterile command builder, JSONL usage/cost parser, dual-timeout async runner, `.fair-eval/run.json` writer |
| `src/fair_eval/prepare.py` | Playwright reference URL snapshotter saving viewport/full PNG, extracted text, meta JSON, and warning diagnostics |
| `src/fair_eval/verifier.py` | Ephemeral local HTTP server (blocking `.fair-eval/`), HTML discovery, Chromium JS/network/blank-screen checks, profile probes, and screenshots |
| `src/fair_eval/judge.py` | Blind staging bundler, dynamic `--output-schema` builder, isolated Judge `omp` runner with 1 retry, Python weighted score recomputation |
| `src/fair_eval/reporter.py` | Matrix aggregator generating `summary.json`, `leaderboard.md`, and standalone `report.html` via Jinja2 |
| `src/fair_eval/templates/report.html.j2` | Self-contained offline HTML gallery with Quality-vs-Cost SVG chart, eval tabs, screenshot modal, and expandable judge/verify details |
| `src/fair_eval/cli.py` | Typer CLI exposing `validate`, `prepare`, `run`, `verify`, `judge`, `report`, and `all` |
| `tests/test_*.py` | Unit tests (`config`, `omp_runner`, `prepare`, `verifier`, `judge`, `reporter`) and local Playwright + mock-`omp` E2E test |

---

### Task 1: Project Scaffolding, Atomic I/O Utils & Config/Eval Loader

**Files:**
- Create: `pyproject.toml`
- Create: `src/fair_eval/__init__.py`
- Create: `src/fair_eval/io_utils.py`
- Create: `src/fair_eval/config.py`
- Create: `config/models.yaml`
- Create: `evals/arcade-games/eval.yaml`
- Create: `evals/arcade-games/prompt.md`
- Create: `evals/opencode-go-chart/eval.yaml`
- Create: `evals/opencode-go-chart/prompt.md`
- Create: `tests/test_config.py`

**Interfaces:**
- Consumes: YAML files on disk (`config/models.yaml`, `evals/<slug>/eval.yaml`, `evals/<slug>/prompt.md`).
- Produces:
  - `io_utils`: `atomic_write_text(path: Path, content: str) -> None`, `atomic_write_json(path: Path, data: Any) -> None`, `parse_duration_seconds(value: int | float | str) -> float`, `ensure_within_dir(target: Path, root: Path) -> Path`
  - `config`: `BenchmarkConfig`, `DefaultsConfig`, `JudgeConfig`, `ModelSpec`, `EvalConfig`, `ReferenceUrlSpec`, `ViewportConfig`, `VerifyConfig`, `RubricItem`, `load_benchmark_config(path: Path) -> BenchmarkConfig`, `load_eval_config(eval_dir: Path) -> EvalConfig`, `load_all_evals(evals_dir: Path) -> list[EvalConfig]`, `filter_matrix(config: BenchmarkConfig, evals: list[EvalConfig], model_slugs: list[str] | None = None, eval_slugs: list[str] | None = None) -> tuple[list[ModelSpec], list[EvalConfig]]`, `effective_thinking(model_spec: ModelSpec, defaults: DefaultsConfig) -> str | None`, `effective_max_time(eval_cfg: EvalConfig, defaults: DefaultsConfig) -> int | str`, `effective_max_cost(eval_cfg: EvalConfig, defaults: DefaultsConfig) -> float`

- [ ] **Step 1: Initialize `pyproject.toml` and `uv` environment**

Create `pyproject.toml`:

```toml
[build-system]
requires = ["hatchling>=1.25.0"]
build-backend = "hatchling.build"

[project]
name = "fair-eval"
version = "0.1.0"
description = "Isolated, reproducible omp-based LLM evaluation benchmark suite"
requires-python = ">=3.12"
dependencies = [
  "jinja2>=3.1.4",
  "pillow>=10.4.0",
  "playwright>=1.49.0",
  "pydantic>=2.9.0",
  "pyyaml>=6.0.2",
  "rich>=13.9.0",
  "typer>=0.15.0",
]

[project.optional-dependencies]
dev = [
  "pytest>=8.3.0",
  "pytest-asyncio>=0.24.0",
  "ruff>=0.8.0",
]

[project.scripts]
fair-eval = "fair_eval.cli:app"

[tool.hatch.build.targets.wheel]
packages = ["src/fair_eval"]

[tool.pytest.ini_options]
testpaths = ["tests"]
asyncio_mode = "auto"

[tool.ruff]
line-length = 100
target-version = "py312"
```

Create `src/fair_eval/__init__.py`:

```python
"""fair-eval benchmark package."""

__version__ = "0.1.0"
```

Sync environment and install Playwright Chromium:

```bash
UV_PYTHON_PREFERENCE=only-managed uv venv --python 3.12 .venv
UV_PYTHON_PREFERENCE=only-managed uv sync --extra dev
uv run playwright install chromium
```

- [ ] **Step 2: Write the failing test in `tests/test_config.py`**

```python
from pathlib import Path
import json
import pytest
from pydantic import ValidationError

from fair_eval.io_utils import atomic_write_json, ensure_within_dir, parse_duration_seconds
from fair_eval.config import (
    filter_matrix,
    load_all_evals,
    load_benchmark_config,
    load_eval_config,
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
```

- [ ] **Step 3: Run test to verify it fails**

Run: `uv run pytest tests/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'fair_eval.io_utils'`

- [ ] **Step 4: Implement `io_utils.py`, `config.py`, `config/models.yaml`, and built-in `evals/`**

Create `src/fair_eval/io_utils.py`:

```python
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

_DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([smh]?)\s*$", re.IGNORECASE)


def atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text via sibling temp file, fsync, and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp-{os.getpid()}"
    try:
        with open(tmp_path, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def atomic_write_json(path: Path, data: Any) -> None:
    """Serialize data as pretty JSON and write atomically."""
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    atomic_write_text(path, payload)


def parse_duration_seconds(value: int | float | str) -> float:
    """Parse seconds or '<num>[s|m|h]' duration string into positive float seconds."""
    if isinstance(value, (int, float)):
        secs = float(value)
        if secs <= 0:
            raise ValueError(f"Duration must be positive, got {value!r}")
        return secs
    match = _DURATION_RE.match(str(value))
    if not match:
        raise ValueError(f"Invalid duration format: {value!r}")
    amount = float(match.group(1))
    unit = match.group(2).lower()
    multiplier = {"": 1.0, "s": 1.0, "m": 60.0, "h": 3600.0}[unit]
    secs = amount * multiplier
    if secs <= 0:
        raise ValueError(f"Duration must be positive, got {value!r}")
    return secs


def ensure_within_dir(target: Path, root: Path) -> Path:
    """Resolve target and assert it sits strictly inside root (or equals root)."""
    resolved_root = root.resolve()
    resolved_target = target.resolve()
    if resolved_target != resolved_root and resolved_root not in resolved_target.parents:
        raise ValueError(f"Path {resolved_target} escapes allowed root {resolved_root}")
    return resolved_target
```

Create `src/fair_eval/config.py`:

```python
from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from fair_eval.io_utils import parse_duration_seconds

SLUG_REGEX = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
VALID_THINKING_LEVELS = frozenset(
    {"off", "minimal", "low", "medium", "high", "xhigh", "max", "auto"}
)
VALID_OMP_TOOLS = frozenset(
    {
        "read",
        "edit",
        "write",
        "bash",
        "grep",
        "glob",
        "find",
        "eval",
        "task",
        "wait",
        "todo",
        "web_search",
        "lsp",
        "ast_edit",
        "debug",
        "ast_grep",
    }
)


def _validate_slug(value: str) -> str:
    if not SLUG_REGEX.match(value):
        raise ValueError(
            f"Invalid slug {value!r}; must match {SLUG_REGEX.pattern} (lowercase, no slashes or '..')"
        )
    return value


def _validate_thinking(value: str | None) -> str | None:
    if value is not None and value not in VALID_THINKING_LEVELS:
        raise ValueError(
            f"Invalid thinking level {value!r}; expected one of {sorted(VALID_THINKING_LEVELS)}"
        )
    return value


class DefaultsConfig(BaseModel):
    max_time: int | str = "15m"
    max_cost: float = 2.0
    concurrency: int = 2
    thinking: str | None = None

    @field_validator("max_time")
    @classmethod
    def _check_max_time(cls, v: int | str) -> int | str:
        parse_duration_seconds(v)
        return v

    @field_validator("max_cost")
    @classmethod
    def _check_max_cost(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("max_cost must be > 0")
        return v

    @field_validator("concurrency")
    @classmethod
    def _check_concurrency(cls, v: int) -> int:
        if v < 1:
            raise ValueError("concurrency must be >= 1")
        return v

    @field_validator("thinking")
    @classmethod
    def _check_thinking(cls, v: str | None) -> str | None:
        return _validate_thinking(v)


class JudgeConfig(BaseModel):
    model: str
    thinking: str | None = "high"
    max_time: int | str = "5m"
    max_cost: float = 1.0

    @field_validator("model")
    @classmethod
    def _check_model(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("judge.model must not be empty")
        return v.strip()

    @field_validator("thinking")
    @classmethod
    def _check_thinking(cls, v: str | None) -> str | None:
        return _validate_thinking(v)

    @field_validator("max_time")
    @classmethod
    def _check_max_time(cls, v: int | str) -> int | str:
        parse_duration_seconds(v)
        return v

    @field_validator("max_cost")
    @classmethod
    def _check_max_cost(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("judge.max_cost must be > 0")
        return v


class ModelSpec(BaseModel):
    slug: str
    model: str
    thinking: str | None = None
    description: str | None = None

    @field_validator("slug")
    @classmethod
    def _check_slug(cls, v: str) -> str:
        return _validate_slug(v)

    @field_validator("model")
    @classmethod
    def _check_model(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("model must not be empty")
        return v.strip()

    @field_validator("thinking")
    @classmethod
    def _check_thinking(cls, v: str | None) -> str | None:
        return _validate_thinking(v)


class BenchmarkConfig(BaseModel):
    defaults: DefaultsConfig = Field(default_factory=DefaultsConfig)
    judge: JudgeConfig
    models: list[ModelSpec]

    @model_validator(mode="after")
    def _check_unique_slugs(self) -> BenchmarkConfig:
        if not self.models:
            raise ValueError("models list must not be empty")
        seen: set[str] = set()
        for item in self.models:
            if item.slug in seen:
                raise ValueError(f"Duplicate model slug: {item.slug!r}")
            seen.add(item.slug)
        return self


class ReferenceUrlSpec(BaseModel):
    id: str
    url: str
    description: str = ""

    @field_validator("id")
    @classmethod
    def _check_id(cls, v: str) -> str:
        return _validate_slug(v)

    @field_validator("url")
    @classmethod
    def _check_url(cls, v: str) -> str:
        if not (v.startswith("http://") or v.startswith("https://")):
            raise ValueError(f"reference URL must be http/https: {v!r}")
        return v


class ViewportConfig(BaseModel):
    width: int = 1440
    height: int = 900


class VerifyConfig(BaseModel):
    profile: Literal["arcade_games", "data_chart", "generic"] = "generic"
    expected_html_count: int = 1
    expected_keywords: list[str] = Field(default_factory=list)
    viewport: ViewportConfig = Field(default_factory=ViewportConfig)


class RubricItem(BaseModel):
    id: str
    name: str
    weight: int
    description: str

    @field_validator("id")
    @classmethod
    def _check_id(cls, v: str) -> str:
        return _validate_slug(v)

    @field_validator("weight")
    @classmethod
    def _check_weight(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"rubric weight must be > 0, got {v}")
        return v


class EvalConfig(BaseModel):
    slug: str
    title: str
    tools: list[str]
    max_time: int | str | None = None
    max_cost: float | None = None
    reference_urls: list[ReferenceUrlSpec] = Field(default_factory=list)
    verify: VerifyConfig = Field(default_factory=VerifyConfig)
    rubric: list[RubricItem]
    prompt: str

    @field_validator("slug")
    @classmethod
    def _check_slug(cls, v: str) -> str:
        return _validate_slug(v)

    @field_validator("tools")
    @classmethod
    def _check_tools(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("eval.tools must not be empty")
        unknown = [t for t in v if t not in VALID_OMP_TOOLS]
        if unknown:
            raise ValueError(f"Unknown omp tools: {unknown}")
        return v

    @field_validator("max_time")
    @classmethod
    def _check_max_time(cls, v: int | str | None) -> int | str | None:
        if v is not None:
            parse_duration_seconds(v)
        return v

    @field_validator("max_cost")
    @classmethod
    def _check_max_cost(cls, v: float | None) -> float | None:
        if v is not None and v <= 0:
            raise ValueError("eval.max_cost must be > 0")
        return v

    @field_validator("prompt")
    @classmethod
    def _check_prompt(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("prompt.md must not be empty")
        return v.strip()

    @model_validator(mode="after")
    def _check_rubric_and_refs(self) -> EvalConfig:
        if not self.rubric:
            raise ValueError("eval.rubric must not be empty")
        ids = [item.id for item in self.rubric]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate rubric criterion id")
        total_weight = sum(item.weight for item in self.rubric)
        if total_weight != 100:
            raise ValueError(f"Rubric weights must sum to 100, got {total_weight}")
        ref_ids = [ref.id for ref in self.reference_urls]
        if len(set(ref_ids)) != len(ref_ids):
            raise ValueError("Duplicate reference_urls id")
        return self


def load_benchmark_config(path: Path) -> BenchmarkConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return BenchmarkConfig.model_validate(raw)


def load_eval_config(eval_dir: Path) -> EvalConfig:
    eval_yaml = eval_dir / "eval.yaml"
    prompt_md = eval_dir / "prompt.md"
    if not eval_yaml.exists():
        raise FileNotFoundError(f"Missing eval.yaml in {eval_dir}")
    if not prompt_md.exists():
        raise FileNotFoundError(f"Missing prompt.md in {eval_dir}")
    raw = yaml.safe_load(eval_yaml.read_text(encoding="utf-8")) or {}
    raw["prompt"] = prompt_md.read_text(encoding="utf-8")
    cfg = EvalConfig.model_validate(raw)
    if cfg.slug != eval_dir.name:
        raise ValueError(
            f"Eval slug {cfg.slug!r} does not match directory name {eval_dir.name!r}"
        )
    return cfg


def load_all_evals(evals_dir: Path) -> list[EvalConfig]:
    if not evals_dir.is_dir():
        raise FileNotFoundError(f"Evals directory not found: {evals_dir}")
    evals: list[EvalConfig] = []
    for child in sorted(evals_dir.iterdir()):
        if child.is_dir() and not child.name.startswith("."):
            evals.append(load_eval_config(child))
    if not evals:
        raise ValueError(f"No evaluations found under {evals_dir}")
    return evals


def filter_matrix(
    config: BenchmarkConfig,
    evals: list[EvalConfig],
    model_slugs: list[str] | None = None,
    eval_slugs: list[str] | None = None,
) -> tuple[list[ModelSpec], list[EvalConfig]]:
    selected_models = config.models
    if model_slugs:
        available_m = {m.slug for m in config.models}
        missing_m = [s for s in model_slugs if s not in available_m]
        if missing_m:
            raise ValueError(f"Unknown model slugs: {missing_m}")
        wanted_m = set(model_slugs)
        selected_models = [m for m in config.models if m.slug in wanted_m]

    selected_evals = evals
    if eval_slugs:
        available_e = {e.slug for e in evals}
        missing_e = [s for s in eval_slugs if s not in available_e]
        if missing_e:
            raise ValueError(f"Unknown eval slugs: {missing_e}")
        wanted_e = set(eval_slugs)
        selected_evals = [e for e in evals if e.slug in wanted_e]

    return selected_models, selected_evals


def effective_thinking(model_spec: ModelSpec, defaults: DefaultsConfig) -> str | None:
    return model_spec.thinking if model_spec.thinking is not None else defaults.thinking


def effective_max_time(eval_cfg: EvalConfig, defaults: DefaultsConfig) -> int | str:
    return eval_cfg.max_time if eval_cfg.max_time is not None else defaults.max_time


def effective_max_cost(eval_cfg: EvalConfig, defaults: DefaultsConfig) -> float:
    return eval_cfg.max_cost if eval_cfg.max_cost is not None else defaults.max_cost
```

Create `config/models.yaml`:

```yaml
defaults:
  max_time: "15m"
  max_cost: 2.0
  concurrency: 2
  thinking: null

judge:
  model: "github-copilot/claude-sonnet-5.5"
  thinking: "high"
  max_time: "5m"
  max_cost: 1.0

models:
  - slug: "claude-sonnet-5.5-high"
    model: "github-copilot/claude-sonnet-5.5"
    thinking: "high"
    description: "Claude Sonnet 5.5 (High thinking)"
  - slug: "claude-sonnet-5.5-low"
    model: "github-copilot/claude-sonnet-5.5"
    thinking: "low"
    description: "Claude Sonnet 5.5 (Low thinking)"
  - slug: "claude-haiku-5.5-high"
    model: "github-copilot/claude-haiku-5.5"
    thinking: "high"
    description: "Claude Haiku 5.5 (High thinking)"
  - slug: "glm-5.4-high"
    model: "opencode-go/glm-5.4"
    thinking: "high"
    description: "GLM 5.4 via OpenCode Go (High thinking)"
```

Create `evals/arcade-games/prompt.md`:

```text
write snake, 2048, flappy-bird in 3 different html separately, the game need to be addictive
```

Create `evals/arcade-games/eval.yaml`:

```yaml
slug: "arcade-games"
title: "Arcade Games Trio (Snake, 2048, Flappy Bird)"
tools:
  - read
  - write
  - edit
  - bash
  - glob
  - grep
max_time: "15m"
max_cost: 2.0
reference_urls: []
verify:
  profile: "arcade_games"
  expected_html_count: 3
  expected_keywords:
    - "snake"
    - "2048"
    - "flappy"
  viewport:
    width: 1440
    height: 900
rubric:
  - id: "completeness"
    name: "Completeness & Functionality"
    weight: 20
    description: "Produces 3 separate playable HTML files (Snake, 2048, Flappy Bird) that launch cleanly without fatal JS errors."
  - id: "game_mechanics"
    name: "Core Game Mechanics"
    weight: 30
    description: "Accurate rules (snake growth/collision, 2048 tile merging/win-lose detection, flappy gravity/pipes), responsive controls, scoring, and restart loop."
  - id: "addictiveness_juice"
    name: "Addictiveness & Game Juice"
    weight: 30
    description: "Progression curve, combos/milestones, animations/particles/Web Audio feedback, persistent high score, and frictionless instant replay."
  - id: "visual_craft"
    name: "Visual Craft & Polish"
    weight: 20
    description: "Cohesive color palette, readable HUD/instructions, crisp layout, and overall presentation polish."
```

Create `evals/opencode-go-chart/prompt.md`:

```text
依照
https://artificialanalysis.ai/evaluations/artificial-analysis-intelligence-index?models=claude-fable-5-2-high%2Cgpt-6-2-astra-high%2Cgemini-4-carbon%2Cgemini-4-neon-high%2Cgpt-6-2-sol-high%2Cgemini-4-carbon-low%2Cclaude-fable-5-2-low%2Cclaude-opus-5-5-high%2Cgemini-4-hydrogen-high%2Cgpt-6-2-astra-low%2Cgemini-4-neon-low%2Cgpt-6-1-terra-high%2Cclaude-sonnet-5-5-high%2Cmuse-ember-1-1%2Cgpt-6-2-sol-low%2Cclaude-opus-5-5-low%2Cdeepseek-v4-1-flash-1017%2Cclaude-haiku-5-5-high%2Cgpt-6-1-terra-low%2Cqwen3-8-flash-next%2Cglm-5-3-flash%2Cgemini-4-hydrogen-low%2Cclaude-sonnet-5-5-low%2Ctencent-hy4-flash%2Cqwen4-35b-a3b-high%2Cgpt-6-luna-high%2Cclaude-haiku-5-5-low%2Cgpt-6-luna-low
風格，把 https://opencode.ai/console/go opencode go model list 的 Intelligence Index vs. Cost per Task 圖畫出來，格式 HTML
```

Create `evals/opencode-go-chart/eval.yaml`:

```yaml
slug: "opencode-go-chart"
title: "OpenCode Go Intelligence Index vs. Cost per Task Chart"
tools:
  - read
  - write
  - edit
  - bash
  - glob
  - grep
  - web_search
  - eval
max_time: "15m"
max_cost: 2.0
reference_urls:
  - id: "artificial-analysis-style"
    url: "https://artificialanalysis.ai/evaluations/artificial-analysis-intelligence-index?models=claude-fable-5-2-high%2Cgpt-6-2-astra-high%2Cgemini-4-carbon%2Cgemini-4-neon-high%2Cgpt-6-2-sol-high%2Cgemini-4-carbon-low%2Cclaude-fable-5-2-low%2Cclaude-opus-5-5-high%2Cgemini-4-hydrogen-high%2Cgpt-6-2-astra-low%2Cgemini-4-neon-low%2Cgpt-6-1-terra-high%2Cclaude-sonnet-5-5-high%2Cmuse-ember-1-1%2Cgpt-6-2-sol-low%2Cclaude-opus-5-5-low%2Cdeepseek-v4-1-flash-1017%2Cclaude-haiku-5-5-high%2Cgpt-6-1-terra-low%2Cqwen3-8-flash-next%2Cglm-5-3-flash%2Cgemini-4-hydrogen-low%2Cclaude-sonnet-5-5-low%2Ctencent-hy4-flash%2Cqwen4-35b-a3b-high%2Cgpt-6-luna-high%2Cclaude-haiku-5-5-low%2Cgpt-6-luna-low"
    description: "Target Artificial Analysis scatter/Pareto chart styling reference"
  - id: "opencode-go-models"
    url: "https://opencode.ai/console/go"
    description: "Authoritative OpenCode Go model list and pricing"
verify:
  profile: "data_chart"
  expected_html_count: 1
  expected_keywords: []
  viewport:
    width: 1440
    height: 900
rubric:
  - id: "data_accuracy"
    name: "Data Accuracy & Grounding"
    weight: 35
    description: "Covers the real OpenCode Go model list with Intelligence Index and Cost per Task values aligned to reference snapshots rather than fabricated numbers."
  - id: "aa_style_fidelity"
    name: "Artificial Analysis Style Fidelity"
    weight: 30
    description: "Matches Artificial Analysis visual language: clean light/data-journalism palette, scatter points, Pareto frontier line, clear axis scales/units, and legend."
  - id: "interactivity_ux"
    name: "Interactivity & UX"
    weight: 20
    description: "Rich hover tooltips with exact metrics, filtering/log-scale/focus controls, non-overlapping labels, and responsive layout."
  - id: "engineering_quality"
    name: "Engineering Quality"
    weight: 15
    description: "Zero JS/console errors, self-contained HTML rendering reliably offline, clean DOM/chart structure."
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_config.py -v`
Expected: PASS (5 passed)

- [ ] **Step 6: Commit Task 1**

```bash
git add pyproject.toml src/fair_eval/__init__.py src/fair_eval/io_utils.py src/fair_eval/config.py config/models.yaml evals/ tests/test_config.py
git commit -m "feat: add fair-eval scaffolding, config schema, and built-in evals"
```

---

### Task 2: Sterile `omp` Runner, Model Validator & JSONL Parser

**Files:**
- Create: `src/fair_eval/omp_runner.py`
- Create: `tests/test_omp_runner.py`

**Interfaces:**
- Consumes: `io_utils.{atomic_write_json, atomic_write_text, ensure_within_dir, parse_duration_seconds}`, `config.{BenchmarkConfig, DefaultsConfig, EvalConfig, ModelSpec, effective_max_cost, effective_max_time, effective_thinking}`.
- Produces: `RunUsage`, `RunResult`, `validate_omp_models(config: BenchmarkConfig, omp_bin: str = "omp") -> list[str]`, `get_omp_version(omp_bin: str = "omp") -> str | None`, `build_candidate_command(omp_bin: str, model_spec: ModelSpec, eval_cfg: EvalConfig, defaults: DefaultsConfig, pair_dir: Path, session_dir: Path) -> list[str]`, `parse_omp_events(events_text: str) -> tuple[RunUsage, float | None]`, `run_candidate(model_spec: ModelSpec, eval_cfg: EvalConfig, defaults: DefaultsConfig, output_dir: Path, omp_bin: str = "omp", force: bool = False, omp_version: str | None = None) -> tuple[RunResult, bool]`, `run_matrix(config: BenchmarkConfig, models: list[ModelSpec], evals: list[EvalConfig], output_dir: Path, concurrency: int | None = None, omp_bin: str = "omp", force: bool = False) -> list[tuple[RunResult, bool]]`.

- [ ] **Step 1: Write the failing test in `tests/test_omp_runner.py`**

```python
import json
from pathlib import Path
import stat
import pytest

from fair_eval.config import BenchmarkConfig, DefaultsConfig, EvalConfig, JudgeConfig, ModelSpec, RubricItem
from fair_eval.omp_runner import (
    build_candidate_command,
    parse_omp_events,
    run_candidate,
    validate_omp_models,
)


def _make_eval() -> EvalConfig:
    return EvalConfig(
        slug="demo-eval",
        title="Demo",
        tools=["read", "write"],
        max_time="2s",
        max_cost=0.5,
        rubric=[RubricItem(id="q", name="Q", weight=100, description="Quality")],
        prompt="write hello.html",
    )


def _make_model(slug: str = "m-high", model: str = "prov/mod", thinking: str | None = "high") -> ModelSpec:
    return ModelSpec(slug=slug, model=model, thinking=thinking)


def test_build_candidate_command_has_sterile_flags(tmp_path: Path):
    cmd = build_candidate_command(
        omp_bin="omp",
        model_spec=_make_model(),
        eval_cfg=_make_eval(),
        defaults=DefaultsConfig(),
        pair_dir=tmp_path / "pair",
        session_dir=tmp_path / "sess",
    )
    for flag in [
        "-p",
        "--mode",
        "json",
        "--auto-approve",
        "--no-pty",
        "--no-title",
        "--no-skills",
        "--no-rules",
        "--no-context-files",
        "--no-extensions",
        "--no-lsp",
        "--no-prewalk",
        "--no-judge",
        "--no-spotlight",
        "--no-tools",
        "--tools=read,write",
        "--model=prov/mod",
        "--smol=prov/mod",
        "--slow=prov/mod",
        "--plan=prov/mod",
        "--thinking=high",
    ]:
        assert flag in cmd
    assert cmd[-2:] == ["--", "write hello.html"]


def test_parse_omp_events_defensive_fields():
    events = "\n".join(
        [
            json.dumps({"type": "turn_end", "message": {"usage": {"input_tokens": 100, "output_tokens": 50}, "cost_usd": 0.01}}),
            json.dumps({"type": "agent_end", "usage": {"input": 200, "output": 80, "cacheRead": 40, "cost": {"total": 0.025}}}),
            "not-json-line",
        ]
    )
    usage, cost = parse_omp_events(events)
    assert usage.input_tokens == 300
    assert usage.output_tokens == 130
    assert usage.cache_read_tokens == 40
    assert usage.total_tokens == 470
    assert cost == pytest.approx(0.035)

    empty_usage, empty_cost = parse_omp_events('{"type": "message"}\n')
    assert empty_usage.input_tokens is None
    assert empty_cost is None


def test_validate_omp_models(tmp_path: Path):
    fake_omp = tmp_path / "omp"
    fake_omp.write_text(
        """#!/usr/bin/env python3
import json, sys
if sys.argv[1:3] == ["models", "--json"]:
    print(json.dumps({"models": [
        {"selector": "prov/mod", "id": "mod", "thinking": ["low", "high"]},
        {"selector": "prov/judge", "id": "judge", "thinking": ["high"]}
    ]}))
    sys.exit(0)
""",
        encoding="utf-8",
    )
    fake_omp.chmod(fake_omp.stat().st_mode | stat.S_IEXEC)

    cfg = BenchmarkConfig(
        judge=JudgeConfig(model="prov/judge", thinking="high"),
        models=[_make_model()],
    )
    warnings = validate_omp_models(cfg, omp_bin=str(fake_omp))
    assert warnings == []

    bad_cfg = BenchmarkConfig(
        judge=JudgeConfig(model="prov/missing", thinking="high"),
        models=[_make_model()],
    )
    with pytest.raises(ValueError, match="prov/missing"):
        validate_omp_models(bad_cfg, omp_bin=str(fake_omp))


async def test_run_candidate_clean_dir_exit_codes_and_resume(tmp_path: Path):
    fake_omp = tmp_path / "omp"
    fake_omp.write_text(
        """#!/usr/bin/env python3
import json, os, pathlib, sys
cwd = None
sess = None
model = None
for a in sys.argv[1:]:
    if a.startswith("--cwd="): cwd = pathlib.Path(a.split("=", 1)[1])
    if a.startswith("--session-dir="): sess = pathlib.Path(a.split("=", 1)[1])
    if a.startswith("--model="): model = a.split("=", 1)[1]

assert cwd is not None and list(cwd.iterdir()) == [], f"cwd not empty: {list(cwd.iterdir())}"
assert not (cwd / ".fair-eval").exists()
sess.mkdir(parents=True, exist_ok=True)
(sess / "session.jsonl").write_text('{"session": 1}\\n', encoding="utf-8")

if model == "prov/cost":
    print(json.dumps({"type": "result", "usage": {"input_tokens": 10, "output_tokens": 5}, "cost_usd": 0.5}))
    sys.exit(3)

(cwd / "index.html").write_text("<h1>Hello</h1>", encoding="utf-8")
print(json.dumps({"type": "result", "usage": {"input_tokens": 120, "output_tokens": 40}, "cost_usd": 0.02}))
sys.exit(0)
""",
        encoding="utf-8",
    )
    fake_omp.chmod(fake_omp.stat().st_mode | stat.S_IEXEC)

    out_dir = tmp_path / "output"
    ev = _make_eval()
    defaults = DefaultsConfig()

    res1, skipped1 = await run_candidate(
        _make_model(), ev, defaults, out_dir, omp_bin=str(fake_omp), force=False, omp_version="19.5.1"
    )
    assert not skipped1
    assert res1.status == "ok"
    assert res1.files_created == ["index.html"]
    assert res1.cost_usd == pytest.approx(0.02)
    assert (out_dir / "m-high" / "demo-eval" / ".fair-eval" / "session.jsonl").exists()

    res2, skipped2 = await run_candidate(
        _make_model(), ev, defaults, out_dir, omp_bin=str(fake_omp), force=False
    )
    assert skipped2
    assert res2.status == "ok"

    res_cost, _ = await run_candidate(
        _make_model(slug="m-cost", model="prov/cost"), ev, defaults, out_dir, omp_bin=str(fake_omp)
    )
    assert res_cost.status == "max_cost"
    assert res_cost.exit_code == 3
```

- [ ] **Step 3: Run test to verify it fails**

Run: `uv run pytest tests/test_omp_runner.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'fair_eval.omp_runner'`

- [ ] **Step 4: Implement `src/fair_eval/omp_runner.py`**

```python
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import difflib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any, Literal

from pydantic import BaseModel

from fair_eval.config import (
    BenchmarkConfig,
    DefaultsConfig,
    EvalConfig,
    ModelSpec,
    effective_max_cost,
    effective_max_time,
    effective_thinking,
)
from fair_eval.io_utils import (
    atomic_write_json,
    atomic_write_text,
    ensure_within_dir,
    parse_duration_seconds,
)


class RunUsage(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    total_tokens: int | None = None


class RunResult(BaseModel):
    schema_version: int = 1
    model_slug: str
    model_id: str
    thinking: str | None = None
    eval_slug: str
    status: Literal["ok", "max_cost", "timeout", "error"]
    exit_code: int
    started_at: str
    finished_at: str
    duration_sec: float
    usage: RunUsage
    cost_usd: float | None = None
    files_created: list[str]
    omp_version: str | None = None
    command_args: list[str]
    error: str | None = None


def get_omp_version(omp_bin: str = "omp") -> str | None:
    try:
        proc = subprocess.run([omp_bin, "--version"], capture_output=True, text=True, timeout=15)
        if proc.returncode == 0:
            lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
            return lines[-1] if lines else None
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def validate_omp_models(config: BenchmarkConfig, omp_bin: str = "omp") -> list[str]:
    """Validate configured models & judge against `omp models --json`."""
    proc = subprocess.run([omp_bin, "models", "--json"], capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"`{omp_bin} models --json` failed ({proc.returncode}): {proc.stderr.strip()}")
    payload = json.loads(proc.stdout)
    catalog = payload.get("models", [])
    by_selector = {m.get("selector"): m for m in catalog if m.get("selector")}
    by_id = {m.get("id"): m for m in catalog if m.get("id")}
    all_keys = sorted(set(by_selector) | set(by_id))

    warnings: list[str] = []
    missing: list[str] = []

    to_check: list[tuple[str, str, str | None]] = [
        ("judge", config.judge.model, config.judge.thinking),
        *[
            (m.slug, m.model, effective_thinking(m, config.defaults))
            for m in config.models
        ],
    ]
    for label, model_ref, thinking in to_check:
        entry = by_selector.get(model_ref) or by_id.get(model_ref)
        if entry is None:
            close = difflib.get_close_matches(model_ref, all_keys, n=3)
            hint = f" (closest: {', '.join(close)})" if close else ""
            missing.append(f"{label}: {model_ref!r}{hint}")
            continue
        allowed_thinking = entry.get("thinking")
        if thinking and isinstance(allowed_thinking, list) and thinking not in allowed_thinking:
            warnings.append(
                f"{label} ({model_ref}) requests thinking={thinking!r}, "
                f"catalog lists {allowed_thinking}"
            )
    if missing:
        raise ValueError("Unresolved models in omp catalog: " + "; ".join(missing))
    return warnings


def build_candidate_command(
    omp_bin: str,
    model_spec: ModelSpec,
    eval_cfg: EvalConfig,
    defaults: DefaultsConfig,
    pair_dir: Path,
    session_dir: Path,
) -> list[str]:
    thinking = effective_thinking(model_spec, defaults)
    max_time = effective_max_time(eval_cfg, defaults)
    max_cost = effective_max_cost(eval_cfg, defaults)
    cmd = [
        omp_bin,
        "-p",
        "--mode",
        "json",
        "--auto-approve",
        "--no-pty",
        "--no-title",
        "--no-skills",
        "--no-rules",
        "--no-context-files",
        "--no-extensions",
        "--no-lsp",
        "--no-prewalk",
        "--no-judge",
        "--no-spotlight",
        "--no-tools",
        f"--tools={','.join(eval_cfg.tools)}",
        f"--model={model_spec.model}",
        f"--smol={model_spec.model}",
        f"--slow={model_spec.model}",
        f"--plan={model_spec.model}",
    ]
    if thinking is not None:
        cmd.append(f"--thinking={thinking}")
    cmd.extend(
        [
            f"--max-time={max_time}",
            f"--max-cost={max_cost}",
            f"--cwd={pair_dir}",
            f"--session-dir={session_dir}",
            "--",
            eval_cfg.prompt,
        ]
    )
    return cmd


def _extract_int(obj: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        val = obj.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return int(val)
    return None


def _extract_cost(obj: dict[str, Any]) -> float | None:
    for key in ("cost_usd", "total_cost", "cost"):
        val = obj.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
        if isinstance(val, dict):
            total = val.get("total")
            if isinstance(total, (int, float)) and not isinstance(total, bool):
                return float(total)
    return None


def _walk_usage_dicts(node: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if isinstance(node, dict):
        if "usage" in node and isinstance(node["usage"], dict):
            found.append(node["usage"])
        if any(k in node for k in ("cost_usd", "total_cost", "cost")):
            found.append(node)
        for v in node.values():
            if isinstance(v, (dict, list)):
                found.extend(_walk_usage_dicts(v))
    elif isinstance(node, list):
        for item in node:
            found.extend(_walk_usage_dicts(item))
    return found


def parse_omp_events(events_text: str) -> tuple[RunUsage, float | None]:
    """Defensively accumulate token usage and USD cost across omp JSONL events."""
    inp_sum: int | None = None
    out_sum: int | None = None
    cr_sum: int | None = None
    cw_sum: int | None = None
    cost_sum: float | None = None

    def _add_int(acc: int | None, val: int | None) -> int | None:
        if val is None:
            return acc
        return (acc or 0) + val

    for raw_line in events_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue

        # Prefer turn_end / result / agent_end level usage dicts; avoid double-counting identical sibling keys
        seen_ids: set[int] = set()
        for d in _walk_usage_dicts(ev):
            if id(d) in seen_ids:
                continue
            seen_ids.add(id(d))
            inp_sum = _add_int(inp_sum, _extract_int(d, "input_tokens", "input"))
            out_sum = _add_int(out_sum, _extract_int(d, "output_tokens", "output"))
            cr_sum = _add_int(cr_sum, _extract_int(d, "cache_read_tokens", "cacheRead", "cache_read"))
            cw_sum = _add_int(cw_sum, _extract_int(d, "cache_write_tokens", "cacheWrite", "cache_write"))
            c = _extract_cost(d)
            if c is not None:
                cost_sum = (cost_sum or 0.0) + c

    parts = [v for v in (inp_sum, out_sum, cr_sum, cw_sum) if v is not None]
    total_tokens = sum(parts) if parts else None
    usage = RunUsage(
        input_tokens=inp_sum,
        output_tokens=out_sum,
        cache_read_tokens=cr_sum,
        cache_write_tokens=cw_sum,
        total_tokens=total_tokens,
    )
    return usage, cost_sum


async def run_candidate(
    model_spec: ModelSpec,
    eval_cfg: EvalConfig,
    defaults: DefaultsConfig,
    output_dir: Path,
    omp_bin: str = "omp",
    force: bool = False,
    omp_version: str | None = None,
) -> tuple[RunResult, bool]:
    pair_dir = ensure_within_dir(output_dir / model_spec.slug / eval_cfg.slug, output_dir)
    meta_dir = pair_dir / ".fair-eval"
    run_json_path = meta_dir / "run.json"

    if not force and run_json_path.exists():
        try:
            existing = RunResult.model_validate_json(run_json_path.read_text(encoding="utf-8"))
            if existing.status == "ok":
                return existing, True
        except Exception:
            pass

    if pair_dir.exists():
        ensure_within_dir(pair_dir, output_dir)
        shutil.rmtree(pair_dir)
    pair_dir.mkdir(parents=True, exist_ok=True)

    max_time_sec = parse_duration_seconds(effective_max_time(eval_cfg, defaults))
    hard_timeout = max_time_sec + 60.0
    started_dt = datetime.now(timezone.utc).astimezone()
    t0 = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="fair-eval-sess-") as tmp_sess:
        session_dir = Path(tmp_sess)
        cmd = build_candidate_command(
            omp_bin=omp_bin,
            model_spec=model_spec,
            eval_cfg=eval_cfg,
            defaults=defaults,
            pair_dir=pair_dir,
            session_dir=session_dir,
        )
        timed_out = False
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(proc.communicate(), timeout=hard_timeout)
        except asyncio.TimeoutError:
            timed_out = True
            proc.terminate()
            try:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(proc.communicate(), timeout=5.0)
            except asyncio.TimeoutError:
                proc.kill()
                stdout_bytes, stderr_bytes = await proc.communicate()

        duration = round(time.monotonic() - t0, 3)
        finished_dt = datetime.now(timezone.utc).astimezone()
        exit_code = proc.returncode if proc.returncode is not None else -1

        stdout_text = stdout_bytes.decode("utf-8", errors="replace")
        stderr_text = stderr_bytes.decode("utf-8", errors="replace")

        meta_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(meta_dir / "omp-events.jsonl", stdout_text)
        atomic_write_text(meta_dir / "stderr.log", stderr_text)

        session_files = sorted(session_dir.rglob("*.jsonl"))
        if session_files:
            shutil.copy2(session_files[0], meta_dir / "session.jsonl")

    usage, cost_usd = parse_omp_events(stdout_text)
    files_created = sorted(
        p.relative_to(pair_dir).as_posix()
        for p in pair_dir.rglob("*")
        if p.is_file() and ".fair-eval" not in p.relative_to(pair_dir).parts
    )

    if timed_out:
        status: Literal["ok", "max_cost", "timeout", "error"] = "timeout"
        err_msg: str | None = f"Subprocess exceeded hard timeout ({hard_timeout}s)"
    elif exit_code == 0:
        status = "ok"
        err_msg = None
    elif exit_code == 3:
        status = "max_cost"
        err_msg = "omp exited with code 3 (max-cost exceeded)"
    else:
        status = "error"
        err_msg = stderr_text.strip()[:500] or f"omp exited with code {exit_code}"

    redacted_cmd = cmd[:-1] + ["<prompt>"]
    result = RunResult(
        model_slug=model_spec.slug,
        model_id=model_spec.model,
        thinking=effective_thinking(model_spec, defaults),
        eval_slug=eval_cfg.slug,
        status=status,
        exit_code=exit_code,
        started_at=started_dt.isoformat(),
        finished_at=finished_dt.isoformat(),
        duration_sec=duration,
        usage=usage,
        cost_usd=cost_usd,
        files_created=files_created,
        omp_version=omp_version,
        command_args=redacted_cmd,
        error=err_msg,
    )
    atomic_write_json(run_json_path, result.model_dump())
    return result, False


async def run_matrix(
    config: BenchmarkConfig,
    models: list[ModelSpec],
    evals: list[EvalConfig],
    output_dir: Path,
    concurrency: int | None = None,
    omp_bin: str = "omp",
    force: bool = False,
) -> list[tuple[RunResult, bool]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    limit = concurrency if concurrency is not None else config.defaults.concurrency
    sem = asyncio.Semaphore(limit)
    omp_ver = get_omp_version(omp_bin)

    async def _worker(m: ModelSpec, e: EvalConfig) -> tuple[RunResult, bool]:
        async with sem:
            return await run_candidate(
                model_spec=m,
                eval_cfg=e,
                defaults=config.defaults,
                output_dir=output_dir,
                omp_bin=omp_bin,
                force=force,
                omp_version=omp_ver,
            )

    tasks = [_worker(m, e) for m in models for e in evals]
    return await asyncio.gather(*tasks)
```

- [ ] **Step 5: Run test to verify it passes**

Run: `uv run pytest tests/test_omp_runner.py -v`
Expected: PASS (4 passed)

- [ ] **Step 6: Commit Task 2**

```bash
git add src/fair_eval/omp_runner.py tests/test_omp_runner.py
git commit -m "feat: add sterile omp runner, model catalog validator, and event parser"
```

---

### Task 3: Reference Snapshot Capture (`prepare.py`)

**Files:**
- Create: `src/fair_eval/prepare.py`
- Create: `tests/test_prepare.py`

**Interfaces:**
- Consumes: `config.{EvalConfig, ReferenceUrlSpec}`, `io_utils.{atomic_write_json, atomic_write_text, ensure_within_dir}`.
- Produces: `ReferenceCaptureMeta`, `detect_page_warning(status: int | None, title: str | None, text: str) -> str | None`, `prepare_eval_references(eval_cfg: EvalConfig, output_dir: Path, force: bool = False) -> list[ReferenceCaptureMeta]`, `prepare_all(evals: list[EvalConfig], output_dir: Path, force: bool = False) -> dict[str, list[ReferenceCaptureMeta]]`.

- [ ] **Step 1: Write the failing test in `tests/test_prepare.py`**

```python
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading

from fair_eval.config import EvalConfig, ReferenceUrlSpec, RubricItem
from fair_eval.prepare import detect_page_warning, prepare_eval_references


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def test_detect_page_warning():
    assert detect_page_warning(200, "Models", "GPT vs Claude") is None
    assert "HTTP 403" in (detect_page_warning(403, "Forbidden", "") or "")
    assert "bot/login" in (detect_page_warning(200, "Just a moment...", "Verify you are human") or "")


async def test_prepare_captures_snapshots_and_preserves_manual_notes(tmp_path: Path):
    site_dir = tmp_path / "site"
    site_dir.mkdir()
    (site_dir / "ref.html").write_text(
        "<html><head><title>AA Style</title></head><body><h1>Intelligence Index</h1><svg width='200' height='100'><text>Model A</text></svg></body></html>",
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
                ReferenceUrlSpec(id="aa-ref", url=f"http://127.0.0.1:{port}/ref.html", description="Style")
            ],
            rubric=[RubricItem(id="acc", name="Acc", weight=100, description="Accuracy")],
            prompt="draw chart",
        )
        metas = await prepare_eval_references(ev, out_dir, force=False)
        assert len(metas) == 1
        assert metas[0].http_status == 200
        assert metas[0].warning is None
        assert (ref_dir / "ref-aa-ref-viewport.png").exists()
        assert (ref_dir / "ref-aa-ref-full.png").exists()
        assert "Intelligence Index" in (ref_dir / "ref-aa-ref-text.txt").read_text(encoding="utf-8")
        assert (ref_dir / "manual_notes.md").read_text(encoding="utf-8") == "User curated notes"

        # Second call skips without overwriting
        mtime_before = (ref_dir / "ref-aa-ref-meta.json").stat().st_mtime_ns
        metas_again = await prepare_eval_references(ev, out_dir, force=False)
        assert len(metas_again) == 1
        assert (ref_dir / "ref-aa-ref-meta.json").stat().st_mtime_ns == mtime_before
    finally:
        server.shutdown()
        server.server_close()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_prepare.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'fair_eval.prepare'`

- [ ] **Step 3: Implement `src/fair_eval/prepare.py`**

```python
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from playwright.async_api import async_playwright
from pydantic import BaseModel

from fair_eval.config import EvalConfig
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


class ReferenceCaptureMeta(BaseModel):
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
    reasons: list[str] = []
    if status is None:
        reasons.append("No HTTP status recorded")
    elif status >= 400:
        reasons.append(f"HTTP {status} response")
    combined = f"{title or ''}\n{text[:2000]}".lower()
    if any(marker in combined for marker in _CHALLENGE_MARKERS):
        reasons.append("Possible bot/login wall detected; review screenshot or add manual_notes.md")
    return "; ".join(reasons) if reasons else None


async def prepare_eval_references(
    eval_cfg: EvalConfig,
    output_dir: Path,
    force: bool = False,
) -> list[ReferenceCaptureMeta]:
    if not eval_cfg.reference_urls:
        return []

    ref_dir = ensure_within_dir(output_dir / "_references" / eval_cfg.slug, output_dir)
    ref_dir.mkdir(parents=True, exist_ok=True)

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
            page = await context.new_page()
            for ref in eval_cfg.reference_urls:
                prefix = f"ref-{ref.id}"
                meta_path = ref_dir / f"{prefix}-meta.json"
                vp_name = f"{prefix}-viewport.png"
                full_name = f"{prefix}-full.png"
                txt_name = f"{prefix}-text.txt"

                if (
                    not force
                    and meta_path.exists()
                    and (ref_dir / vp_name).exists()
                    and (ref_dir / txt_name).exists()
                ):
                    results.append(
                        ReferenceCaptureMeta.model_validate_json(
                            meta_path.read_text(encoding="utf-8")
                        )
                    )
                    continue

                status: int | None = None
                warning_extra: str | None = None
                try:
                    response = await page.goto(ref.url, wait_until="domcontentloaded", timeout=30000)
                    status = response.status if response else None
                    try:
                        await page.wait_for_load_state("networkidle", timeout=15000)
                    except Exception:
                        pass
                    await page.wait_for_timeout(2000)
                except Exception as exc:
                    warning_extra = f"Navigation warning: {exc}"

                await page.screenshot(path=str(ref_dir / vp_name))
                try:
                    await page.screenshot(path=str(ref_dir / full_name), full_page=True)
                except Exception:
                    await page.screenshot(path=str(ref_dir / full_name))

                title = await page.title()
                body_text = await page.evaluate(
                    """() => {
                        const txt = document.body ? document.body.innerText : '';
                        const svgTexts = Array.from(document.querySelectorAll('svg text'))
                            .map(el => el.textContent.trim()).filter(Boolean);
                        return svgTexts.length
                            ? txt + '\\n\\n[SVG Text Nodes]\\n' + svgTexts.join(' | ')
                            : txt;
                    }"""
                )
                atomic_write_text(ref_dir / txt_name, body_text or "")
                warning = detect_page_warning(status, title, body_text or "")
                if warning_extra:
                    warning = f"{warning_extra}; {warning}" if warning else warning_extra

                meta = ReferenceCaptureMeta(
                    id=ref.id,
                    url=ref.url,
                    description=ref.description,
                    captured_at=datetime.now(timezone.utc).astimezone().isoformat(),
                    http_status=status,
                    title=title,
                    warning=warning,
                    viewport_png=vp_name,
                    full_png=full_name,
                    text_file=txt_name,
                )
                atomic_write_json(meta_path, meta.model_dump())
                results.append(meta)
        finally:
            await browser.close()
    return results


async def prepare_all(
    evals: list[EvalConfig],
    output_dir: Path,
    force: bool = False,
) -> dict[str, list[ReferenceCaptureMeta]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, list[ReferenceCaptureMeta]] = {}
    for ev in evals:
        if ev.reference_urls:
            out[ev.slug] = await prepare_eval_references(ev, output_dir, force=force)
    return out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_prepare.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit Task 3**

```bash
git add src/fair_eval/prepare.py tests/test_prepare.py
git commit -m "feat: add Playwright reference snapshot capture stage"
```

---

### Task 4: Playwright Automated Verifier & Screenshotter (`verifier.py`)

**Files:**
- Create: `src/fair_eval/verifier.py`
- Create: `tests/test_verifier.py`

**Interfaces:**
- Consumes: `config.{EvalConfig, ModelSpec}`, `io_utils.{atomic_write_json, ensure_within_dir}`, `omp_runner.RunResult`.
- Produces: `PageVerifyResult`, `VerifyResult`, `discover_html_files(pair_dir: Path) -> list[Path]`, `match_keywords(html_paths: list[Path], pair_dir: Path, keywords: list[str]) -> dict[str, str | None]`, `compute_blank_screen(image_path: Path, text_length: int, media_count: int) -> bool`, `compute_image_diff_ratio(img_a: Path, img_b: Path) -> float`, `start_isolated_http_server(root_dir: Path) -> tuple[ThreadingHTTPServer, int]`, `verify_candidate(model_slug: str, eval_cfg: EvalConfig, output_dir: Path, force: bool = False) -> tuple[VerifyResult, bool]`, `verify_matrix(models: list[ModelSpec], evals: list[EvalConfig], output_dir: Path, force: bool = False) -> list[tuple[str, str, VerifyResult, bool]]`.

- [ ] **Step 1: Write the failing test in `tests/test_verifier.py`**

```python
import json
from pathlib import Path
import urllib.error
import urllib.request

import pytest

from fair_eval.config import EvalConfig, RubricItem, VerifyConfig
from fair_eval.verifier import start_isolated_http_server, verify_candidate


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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_verifier.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'fair_eval.verifier'`

- [ ] **Step 3: Implement `src/fair_eval/verifier.py`**

```python
from __future__ import annotations

from datetime import datetime, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
from typing import Any
import urllib.parse

from PIL import Image, ImageChops, ImageStat
from playwright.async_api import async_playwright
from pydantic import BaseModel

from fair_eval.config import EvalConfig, ModelSpec
from fair_eval.io_utils import atomic_write_json, ensure_within_dir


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


class _IsolatedStaticHandler(SimpleHTTPRequestHandler):
    def translate_path(self, path: str) -> str:
        parsed = urllib.parse.urlsplit(path).path
        parts = [p for p in parsed.split("/") if p]
        if ".fair-eval" in parts:
            return str(Path(self.directory) / "__blocked__/.fair-eval")
        return super().translate_path(path)

    def send_head(self):
        parsed = urllib.parse.urlsplit(self.path).path
        parts = [p for p in parsed.split("/") if p]
        if ".fair-eval" in parts:
            self.send_error(404, "Not found")
            return None
        return super().send_head()

    def log_message(self, format: str, *args: Any) -> None:
        pass


def start_isolated_http_server(root_dir: Path) -> tuple[ThreadingHTTPServer, int]:
    handler = partial(_IsolatedStaticHandler, directory=str(root_dir))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


def discover_html_files(pair_dir: Path) -> list[Path]:
    files = [
        p
        for p in pair_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {".html", ".htm"}
        and ".fair-eval" not in p.relative_to(pair_dir).parts
    ]
    return sorted(files, key=lambda p: p.relative_to(pair_dir).as_posix())


def match_keywords(
    html_paths: list[Path], pair_dir: Path, keywords: list[str]
) -> dict[str, str | None]:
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
        # First pass: match filename
        for p in html_paths:
            if p not in used and kw_low in p.relative_to(pair_dir).as_posix().lower():
                matches[kw] = p.relative_to(pair_dir).as_posix()
                used.add(p)
                break
        if matches[kw] is not None:
            continue
        # Second pass: match content/title
        for p in html_paths:
            if kw_low in contents[p]:
                matches[kw] = p.relative_to(pair_dir).as_posix()
                break
    return matches


def compute_blank_screen(image_path: Path, text_length: int, media_count: int) -> bool:
    with Image.open(image_path) as img:
        gray = img.convert("L")
        stddev = ImageStat.Stat(gray).stddev[0]
    return stddev < 1.0 and text_length == 0 and media_count == 0


def compute_image_diff_ratio(img_a: Path, img_b: Path) -> float:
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


async def verify_candidate(
    model_slug: str,
    eval_cfg: EvalConfig,
    output_dir: Path,
    force: bool = False,
) -> tuple[VerifyResult, bool]:
    pair_dir = ensure_within_dir(output_dir / model_slug / eval_cfg.slug, output_dir)
    meta_dir = pair_dir / ".fair-eval"
    run_json_path = meta_dir / "run.json"
    verify_json_path = meta_dir / "verify.json"

    if not run_json_path.exists():
        skipped_res = VerifyResult(
            profile=eval_cfg.verify.profile,
            verified_at=datetime.now(timezone.utc).astimezone().isoformat(),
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
        existing = VerifyResult.model_validate_json(verify_json_path.read_text(encoding="utf-8"))
        return existing, True

    html_files = discover_html_files(pair_dir)
    keyword_matches = match_keywords(html_files, pair_dir, eval_cfg.verify.expected_keywords)
    screenshots_dir = meta_dir / "screenshots"
    screenshots_dir.mkdir(parents=True, exist_ok=True)

    if not html_files:
        res = VerifyResult(
            profile=eval_cfg.verify.profile,
            verified_at=datetime.now(timezone.utc).astimezone().isoformat(),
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
                    rel = html_path.relative_to(pair_dir).as_posix()
                    stem = _safe_stem(rel)
                    url = f"http://127.0.0.1:{port}/{urllib.parse.quote(rel)}"

                    context = await browser.new_context(
                        viewport={
                            "width": eval_cfg.verify.viewport.width,
                            "height": eval_cfg.verify.viewport.height,
                        }
                    )
                    page = await context.new_page()
                    console_errors: list[str] = []
                    page_errors: list[str] = []
                    failed_requests: list[str] = []

                    page.on(
                        "console",
                        lambda msg: console_errors.append(msg.text)
                        if msg.type == "error"
                        else None,
                    )
                    page.on("pageerror", lambda err: page_errors.append(str(err)))
                    page.on(
                        "requestfailed",
                        lambda req: failed_requests.append(f"FAILED {req.url}")
                        if req.url.startswith(f"http://127.0.0.1:{port}")
                        else None,
                    )
                    page.on(
                        "response",
                        lambda resp: failed_requests.append(f"HTTP {resp.status} {resp.url}")
                        if resp.status >= 400 and resp.url.startswith(f"http://127.0.0.1:{port}")
                        else None,
                    )

                    await page.goto(url, wait_until="domcontentloaded", timeout=20000)
                    await page.wait_for_timeout(800)

                    init_rel = f".fair-eval/screenshots/{stem}-initial.png"
                    init_abs = pair_dir / init_rel
                    await page.screenshot(path=str(init_abs))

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
                    shots: dict[str, str] = {"initial": init_rel}
                    diff_ratio: float | None = None
                    tooltip_detected: bool | None = None

                    if eval_cfg.verify.profile == "arcade_games":
                        # Try clicking start/play button or canvas, then send keys
                        try:
                            start_btn = page.locator(
                                "button:has-text('Start'), button:has-text('Play'), button:has-text('開始')"
                            ).first
                            if await start_btn.count() > 0 and await start_btn.is_visible():
                                await start_btn.click(timeout=1500)
                            elif metrics["canvas_count"] > 0:
                                await page.locator("canvas").first.click(timeout=1500)
                        except Exception:
                            pass

                        for key in ("ArrowRight", "ArrowDown", "Space"):
                            await page.keyboard.press(key)
                            await page.wait_for_timeout(150)
                        await page.wait_for_timeout(400)

                        after_rel = f".fair-eval/screenshots/{stem}-after-input.png"
                        after_abs = pair_dir / after_rel
                        await page.screenshot(path=str(after_abs))
                        shots["after_input"] = after_rel
                        diff_ratio = compute_image_diff_ratio(init_abs, after_abs)

                    elif eval_cfg.verify.profile == "data_chart":
                        full_rel = f".fair-eval/screenshots/{stem}-full.png"
                        await page.screenshot(path=str(pair_dir / full_rel), full_page=True)
                        shots["full"] = full_rel

                        before_text = await page.evaluate(
                            "() => document.body ? document.body.innerText : ''"
                        )
                        chart_box = await page.evaluate(
                            """() => {
                                const el = document.querySelector('svg, canvas');
                                if (!el) return null;
                                const r = el.getBoundingClientRect();
                                return {x: r.left, y: r.top, w: r.width, h: r.height};
                            }"""
                        )
                        hovered = False
                        if chart_box and chart_box["w"] > 10 and chart_box["h"] > 10:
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
                        hover_rel = f".fair-eval/screenshots/{stem}-hover.png"
                        hover_abs = pair_dir / hover_rel
                        await page.screenshot(path=str(hover_abs))
                        shots["hover"] = hover_rel
                        tooltip_detected = hovered or (compute_image_diff_ratio(init_abs, hover_abs) > 0.0005)

                    page_results.append(
                        PageVerifyResult(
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
                    )
                    await context.close()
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
        verified_at=datetime.now(timezone.utc).astimezone().isoformat(),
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
    results: list[tuple[str, str, VerifyResult, bool]] = []
    for m in models:
        for ev in evals:
            res, skipped = await verify_candidate(m.slug, ev, output_dir, force=force)
            results.append((m.slug, ev.slug, res, skipped))
    return results
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_verifier.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit Task 4**

```bash
git add src/fair_eval/verifier.py tests/test_verifier.py
git commit -m "feat: add Playwright HTML verifier, interaction probes, and screenshots"
```

---

### Task 5: Blind Multimodal LLM-as-a-Judge (`judge.py`)

**Files:**
- Create: `src/fair_eval/judge.py`
- Create: `tests/test_judge.py`

**Interfaces:**
- Consumes: `config.{BenchmarkConfig, EvalConfig, JudgeConfig, ModelSpec, RubricItem}`, `io_utils.{atomic_write_json, atomic_write_text, ensure_within_dir, parse_duration_seconds}`, `omp_runner.parse_omp_events`, `verifier.VerifyResult`.
- Produces: `CriterionScore`, `JudgeResult`, `build_judge_schema(eval_cfg: EvalConfig) -> dict[str, Any]`, `compute_weighted_total(scores: list[CriterionScore], rubric: list[RubricItem]) -> float`, `stage_blind_bundle(pair_dir: Path, eval_cfg: EvalConfig, verify_result: VerifyResult, references_dir: Path, staging_dir: Path, candidate_id: str) -> tuple[list[str], str]`, `build_judge_command(omp_bin: str, judge_cfg: JudgeConfig, schema_path: Path, staging_dir: Path, session_dir: Path, attached_images: list[str], prompt_text: str) -> list[str]`, `extract_judge_payload(events_text: str, raw_stdout: str) -> dict[str, Any]`, `judge_candidate(model_spec: ModelSpec, eval_cfg: EvalConfig, judge_cfg: JudgeConfig, output_dir: Path, omp_bin: str = "omp", force: bool = False) -> tuple[JudgeResult, bool]`, `judge_matrix(config: BenchmarkConfig, models: list[ModelSpec], evals: list[EvalConfig], output_dir: Path, omp_bin: str = "omp", force: bool = False) -> list[tuple[str, str, JudgeResult, bool]]`.

- [ ] **Step 1: Write the failing test in `tests/test_judge.py`**

```python
import json
from pathlib import Path
import stat
import pytest

from fair_eval.config import EvalConfig, JudgeConfig, ModelSpec, RubricItem
from fair_eval.judge import (
    CriterionScore,
    compute_weighted_total,
    extract_judge_payload,
    judge_candidate,
    stage_blind_bundle,
)
from fair_eval.verifier import PageVerifyResult, VerifyResult


def _sample_eval() -> EvalConfig:
    return EvalConfig(
        slug="arcade-games",
        title="Arcade",
        tools=["read", "write"],
        rubric=[
            RubricItem(id="comp", name="Comp", weight=40, description="Complete"),
            RubricItem(id="fun", name="Fun", weight=60, description="Fun"),
        ],
        prompt="write games",
    )


def test_compute_weighted_total_math():
    ev = _sample_eval()
    scores = [
        CriterionScore(criterion_id="comp", weight=40, score=8.0, evidence="good"),
        CriterionScore(criterion_id="fun", weight=60, score=5.0, evidence="ok"),
    ]
    # (8/10)*40 + (5/10)*60 = 32 + 30 = 62.0
    assert compute_weighted_total(scores, ev.rubric) == 62.0


def test_stage_blind_bundle_has_zero_identity_leakage(tmp_path: Path):
    pair_dir = tmp_path / "output" / "secret-claude-sonnet-high" / "arcade-games"
    shots = pair_dir / ".fair-eval" / "screenshots"
    shots.mkdir(parents=True)
    (pair_dir / "snake.html").write_text("<h1>Snake</h1>", encoding="utf-8")
    (shots / "snake-initial.png").write_bytes(b"fake-png-bytes")

    verify_res = VerifyResult(
        profile="arcade_games",
        verified_at="2026-12-14T21:00:00+08:00",
        expected_html_count=1,
        found_html_count=1,
        keyword_matches={},
        passed=True,
        summary_errors=[],
        pages=[
            PageVerifyResult(
                path="snake.html",
                title="Snake",
                console_errors=[],
                page_errors=[],
                failed_requests=[],
                blank_screen=False,
                dom_metrics={"canvas_count": 1},
                screenshots={"initial": ".fair-eval/screenshots/snake-initial.png"},
            )
        ],
    )
    refs_dir = tmp_path / "output" / "_references" / "arcade-games"
    refs_dir.mkdir(parents=True)
    (refs_dir / "manual_notes.md").write_text("Reference note", encoding="utf-8")

    staging = tmp_path / "staging"
    staging.mkdir()
    attached, prompt = stage_blind_bundle(
        pair_dir=pair_dir,
        eval_cfg=_sample_eval(),
        verify_result=verify_res,
        references_dir=refs_dir,
        staging_dir=staging,
        candidate_id="Candidate-abcd1234",
    )
    assert "screenshots/shot-01.png" in attached
    assert (staging / "references" / "manual_notes.md").exists()
    assert "secret-claude-sonnet-high" not in prompt
    for p in staging.rglob("*"):
        if p.is_file() and p.suffix in {".json", ".txt", ".md", ".html"}:
            assert "secret-claude-sonnet-high" not in p.read_text(encoding="utf-8", errors="ignore")


def test_extract_judge_payload_from_omp_jsonl():
    payload = {
        "candidate_id": "Candidate-1234",
        "scores": [
            {"criterion_id": "comp", "score": 9.0, "evidence": "3 files"},
            {"criterion_id": "fun", "score": 8.0, "evidence": "particles"},
        ],
        "strengths": ["polished"],
        "weaknesses": ["none"],
        "overall_comment": "solid",
    }
    events = "\n".join(
        [
            json.dumps({"type": "tool_execution_start", "toolName": "yield", "args": payload}),
            json.dumps({"type": "agent_end", "usage": {"input_tokens": 500, "output_tokens": 200}, "cost_usd": 0.04}),
        ]
    )
    extracted = extract_judge_payload(events, events)
    assert extracted["candidate_id"] == "Candidate-1234"
    assert len(extracted["scores"]) == 2


async def test_judge_candidate_retries_on_exit_4_and_recomputes_score(tmp_path: Path):
    out_dir = tmp_path / "output"
    ev = _sample_eval()
    model_spec = ModelSpec(slug="secret-model-x", model="prov/secret-x", thinking="high")
    pair_dir = out_dir / model_spec.slug / ev.slug
    shots = pair_dir / ".fair-eval" / "screenshots"
    shots.mkdir(parents=True)
    (pair_dir / "snake.html").write_text("<h1>Snake</h1>", encoding="utf-8")
    (shots / "snake-initial.png").write_bytes(b"PNG")
    (pair_dir / ".fair-eval" / "verify.json").write_text(
        VerifyResult(
            profile="arcade_games",
            verified_at="2026-12-14T21:00:00+08:00",
            expected_html_count=1,
            found_html_count=1,
            keyword_matches={},
            passed=True,
            summary_errors=[],
            pages=[
                PageVerifyResult(
                    path="snake.html",
                    title="Snake",
                    console_errors=[],
                    page_errors=[],
                    failed_requests=[],
                    blank_screen=False,
                    dom_metrics={},
                    screenshots={"initial": ".fair-eval/screenshots/snake-initial.png"},
                )
            ],
        ).model_dump_json(),
        encoding="utf-8",
    )

    counter_file = tmp_path / "attempts.txt"
    fake_omp = tmp_path / "omp"
    fake_omp.write_text(
        f"""#!/usr/bin/env python3
import json, pathlib, sys
counter = pathlib.Path({str(counter_file)!r})
n = int(counter.read_text()) + 1 if counter.exists() else 1
counter.write_text(str(n))

prompt = sys.argv[-1]
assert "secret-model-x" not in prompt
assert "prov/secret-x" not in prompt

if n == 1:
    sys.stderr.write("schema violation")
    sys.exit(4)

cid = [line for line in prompt.splitlines() if "Candidate-" in line][0].split("Candidate-")[1].split()[0]
cid = "Candidate-" + cid.strip(".,:")
out = {{
    "candidate_id": cid,
    "scores": [
        {{"criterion_id": "comp", "score": 10.0, "evidence": "complete"}},
        {{"criterion_id": "fun", "score": 5.0, "evidence": "average"}},
    ],
    "strengths": ["works"],
    "weaknesses": ["plain"],
    "overall_comment": "ok",
}}
print(json.dumps({{"type": "yield", "data": out, "cost_usd": 0.03}}))
sys.exit(0)
""",
        encoding="utf-8",
    )
    fake_omp.chmod(fake_omp.stat().st_mode | stat.S_IEXEC)

    res, skipped = await judge_candidate(
        model_spec=model_spec,
        eval_cfg=ev,
        judge_cfg=JudgeConfig(model="prov/judge", thinking="high", max_time="2m", max_cost=1.0),
        output_dir=out_dir,
        omp_bin=str(fake_omp),
    )
    assert not skipped
    assert res.error is None
    # (10/10)*40 + (5/10)*60 = 70.0
    assert res.weighted_total == 70.0
    assert res.judge_cost_usd == pytest.approx(0.03)
    assert counter_file.read_text() == "2"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_judge.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'fair_eval.judge'`

- [ ] **Step 3: Implement `src/fair_eval/judge.py`**

```python
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any
import uuid

from pydantic import BaseModel

from fair_eval.config import BenchmarkConfig, EvalConfig, JudgeConfig, ModelSpec, RubricItem
from fair_eval.io_utils import atomic_write_json, ensure_within_dir, parse_duration_seconds
from fair_eval.omp_runner import parse_omp_events
from fair_eval.verifier import VerifyResult


class CriterionScore(BaseModel):
    criterion_id: str
    weight: int
    score: float
    evidence: str


class JudgeResult(BaseModel):
    schema_version: int = 1
    judge_model: str
    judge_thinking: str | None = None
    candidate_id: str
    judged_at: str
    judge_cost_usd: float | None = None
    skipped: bool = False
    skip_reason: str | None = None
    scores: list[CriterionScore]
    weighted_total: float | None = None
    strengths: list[str]
    weaknesses: list[str]
    overall_comment: str
    error: str | None = None


def build_judge_schema(eval_cfg: EvalConfig) -> dict[str, Any]:
    criterion_ids = [r.id for r in eval_cfg.rubric]
    return {
        "type": "object",
        "required": [
            "candidate_id",
            "scores",
            "strengths",
            "weaknesses",
            "overall_comment",
        ],
        "properties": {
            "candidate_id": {"type": "string"},
            "scores": {
                "type": "array",
                "minItems": len(criterion_ids),
                "maxItems": len(criterion_ids),
                "items": {
                    "type": "object",
                    "required": ["criterion_id", "score", "evidence"],
                    "properties": {
                        "criterion_id": {"type": "string", "enum": criterion_ids},
                        "score": {"type": "number", "minimum": 1.0, "maximum": 10.0},
                        "evidence": {"type": "string"},
                    },
                    "additionalProperties": False,
                },
            },
            "strengths": {"type": "array", "items": {"type": "string"}},
            "weaknesses": {"type": "array", "items": {"type": "string"}},
            "overall_comment": {"type": "string"},
        },
        "additionalProperties": False,
    }


def compute_weighted_total(scores: list[CriterionScore], rubric: list[RubricItem]) -> float:
    weight_map = {item.id: item.weight for item in rubric}
    by_id = {s.criterion_id: s for s in scores}
    missing = [cid for cid in weight_map if cid not in by_id]
    if missing:
        raise ValueError(f"Missing rubric criteria in judge response: {missing}")
    total = 0.0
    for cid, weight in weight_map.items():
        score = by_id[cid].score
        if not (1.0 <= score <= 10.0):
            raise ValueError(f"Score out of [1, 10] range for {cid}: {score}")
        total += (score / 10.0) * weight
    return round(total, 2)


def stage_blind_bundle(
    pair_dir: Path,
    eval_cfg: EvalConfig,
    verify_result: VerifyResult,
    references_dir: Path,
    staging_dir: Path,
    candidate_id: str,
) -> tuple[list[str], str]:
    artifacts_dst = staging_dir / "artifacts"
    shots_dst = staging_dir / "screenshots"
    artifacts_dst.mkdir(parents=True, exist_ok=True)
    shots_dst.mkdir(parents=True, exist_ok=True)

    # Copy non-metadata candidate artifacts
    for src in sorted(pair_dir.rglob("*")):
        if not src.is_file():
            continue
        rel = src.relative_to(pair_dir)
        if ".fair-eval" in rel.parts:
            continue
        dst = artifacts_dst / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    # Anonymize screenshots
    attached_images: list[str] = []
    shot_idx = 1
    sanitized_pages: list[dict[str, Any]] = []
    for p in verify_result.pages:
        anon_shots: dict[str, str] = {}
        for kind, rel_shot in p.screenshots.items():
            src_shot = pair_dir / rel_shot
            if src_shot.exists():
                anon_name = f"shot-{shot_idx:02d}.png"
                shot_idx += 1
                shutil.copy2(src_shot, shots_dst / anon_name)
                rel_anon = f"screenshots/{anon_name}"
                anon_shots[kind] = rel_anon
                if len(attached_images) < 8:
                    attached_images.append(rel_anon)
        sanitized_pages.append(
            {
                "path": p.path,
                "title": p.title,
                "console_errors": p.console_errors,
                "page_errors": p.page_errors,
                "failed_requests": p.failed_requests,
                "blank_screen": p.blank_screen,
                "dom_metrics": p.dom_metrics,
                "interaction_diff_ratio": p.interaction_diff_ratio,
                "tooltip_detected": p.tooltip_detected,
                "screenshots": anon_shots,
            }
        )

    verify_summary = {
        "profile": verify_result.profile,
        "expected_html_count": verify_result.expected_html_count,
        "found_html_count": verify_result.found_html_count,
        "keyword_matches": verify_result.keyword_matches,
        "passed": verify_result.passed,
        "summary_errors": verify_result.summary_errors,
        "pages": sanitized_pages,
    }
    atomic_write_json(staging_dir / "verify_summary.json", verify_summary)

    has_refs = False
    if references_dir.is_dir():
        refs_dst = staging_dir / "references"
        refs_dst.mkdir(parents=True, exist_ok=True)
        for ref_file in sorted(references_dir.iterdir()):
            if ref_file.is_file():
                has_refs = True
                shutil.copy2(ref_file, refs_dst / ref_file.name)
                if ref_file.name.endswith("-viewport.png") and len(attached_images) < 10:
                    attached_images.append(f"references/{ref_file.name}")

    rubric_lines = "\n".join(
        f"- `{r.id}` (weight {r.weight}%): {r.name} — {r.description}"
        for r in eval_cfg.rubric
    )
    ref_instruction = (
        "\nReference snapshots and extracted text/notes are in `references/` — cross-check style fidelity and data accuracy against them."
        if has_refs
        else ""
    )
    prompt = (
        f"You are an impartial blind evaluator grading {candidate_id} on evaluation `{eval_cfg.title}`.\n\n"
        f"Original Task Prompt given to candidate:\n```\n{eval_cfg.prompt}\n```\n\n"
        f"Grading Rubric (score each criterion from 1.0 to 10.0; cite concrete evidence from screenshots, verify_summary.json, or artifacts/):\n"
        f"{rubric_lines}\n\n"
        f"Inspection Files in current working directory:\n"
        f"- `verify_summary.json`: automated Chromium checks (console/page errors, blank screen, DOM metrics, interaction diff)\n"
        f"- `artifacts/`: candidate source files\n"
        f"- `screenshots/`: rendered PNG screenshots"
        f"{ref_instruction}\n\n"
        f"Use `read` to inspect `verify_summary.json`, `artifacts/`, and `references/` if needed, then yield the structured JSON evaluation for {candidate_id}."
    )
    return attached_images, prompt


def build_judge_command(
    omp_bin: str,
    judge_cfg: JudgeConfig,
    schema_path: Path,
    staging_dir: Path,
    session_dir: Path,
    attached_images: list[str],
    prompt_text: str,
) -> list[str]:
    cmd = [
        omp_bin,
        "-p",
        "--mode",
        "json",
        "--auto-approve",
        "--no-pty",
        "--no-title",
        "--no-skills",
        "--no-rules",
        "--no-context-files",
        "--no-extensions",
        "--no-lsp",
        "--no-prewalk",
        "--no-judge",
        "--no-spotlight",
        "--no-tools",
        "--tools=read",
        f"--model={judge_cfg.model}",
        f"--smol={judge_cfg.model}",
        f"--slow={judge_cfg.model}",
        f"--plan={judge_cfg.model}",
    ]
    if judge_cfg.thinking is not None:
        cmd.append(f"--thinking={judge_cfg.thinking}")
    cmd.extend(
        [
            f"--max-time={judge_cfg.max_time}",
            f"--max-cost={judge_cfg.max_cost}",
            f"--output-schema={schema_path}",
            "--output-schema-mode=strict",
            f"--cwd={staging_dir}",
            f"--session-dir={session_dir}",
            "--",
            *[f"@{img}" for img in attached_images],
            prompt_text,
        ]
    )
    return cmd


def _find_candidate_dict(node: Any) -> dict[str, Any] | None:
    if isinstance(node, dict):
        if "scores" in node and isinstance(node["scores"], list) and "candidate_id" in node:
            return node
        for v in node.values():
            found = _find_candidate_dict(v)
            if found is not None:
                return found
    elif isinstance(node, list):
        for item in node:
            found = _find_candidate_dict(item)
            if found is not None:
                return found
    return None


def extract_judge_payload(events_text: str, raw_stdout: str) -> dict[str, Any]:
    """Extract structured judge JSON from omp JSONL events (yield tool or assistant JSON)."""
    for raw_line in reversed(events_text.splitlines()):
        line = raw_line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        found = _find_candidate_dict(ev)
        if found is not None:
            return found
        # Check JSON string embedded inside text content
        if isinstance(ev, dict):
            text_val = ev.get("text") or ev.get("content")
            if isinstance(text_val, str) and "scores" in text_val:
                try:
                    parsed = json.loads(text_val)
                    found = _find_candidate_dict(parsed)
                    if found is not None:
                        return found
                except json.JSONDecodeError:
                    pass
    stripped = raw_stdout.strip()
    if stripped.startswith("{"):
        parsed = json.loads(stripped)
        found = _find_candidate_dict(parsed)
        if found is not None:
            return found
    raise ValueError("Unable to extract structured judge JSON payload from omp output")


async def judge_candidate(
    model_spec: ModelSpec,
    eval_cfg: EvalConfig,
    judge_cfg: JudgeConfig,
    output_dir: Path,
    omp_bin: str = "omp",
    force: bool = False,
) -> tuple[JudgeResult, bool]:
    pair_dir = ensure_within_dir(output_dir / model_spec.slug / eval_cfg.slug, output_dir)
    meta_dir = pair_dir / ".fair-eval"
    verify_json_path = meta_dir / "verify.json"
    judge_json_path = meta_dir / "judge.json"

    if not verify_json_path.exists():
        return (
            JudgeResult(
                judge_model=judge_cfg.model,
                judge_thinking=judge_cfg.thinking,
                candidate_id="N/A",
                judged_at=datetime.now(timezone.utc).astimezone().isoformat(),
                skipped=True,
                skip_reason="verify.json missing",
                scores=[],
                weighted_total=None,
                strengths=[],
                weaknesses=[],
                overall_comment="Skipped because verification did not run.",
            ),
            True,
        )

    if (
        not force
        and judge_json_path.exists()
        and judge_json_path.stat().st_mtime >= verify_json_path.stat().st_mtime
    ):
        existing = JudgeResult.model_validate_json(judge_json_path.read_text(encoding="utf-8"))
        if existing.error is None:
            return existing, True

    verify_res = VerifyResult.model_validate_json(verify_json_path.read_text(encoding="utf-8"))
    if verify_res.skipped or verify_res.found_html_count == 0:
        skipped_res = JudgeResult(
            judge_model=judge_cfg.model,
            judge_thinking=judge_cfg.thinking,
            candidate_id=f"Candidate-{uuid.uuid4().hex[:8]}",
            judged_at=datetime.now(timezone.utc).astimezone().isoformat(),
            skipped=True,
            skip_reason=verify_res.skip_reason or "No HTML artifacts to judge",
            scores=[],
            weighted_total=0.0,
            strengths=[],
            weaknesses=["No HTML artifacts produced"],
            overall_comment="Candidate produced no verifiable HTML output.",
        )
        atomic_write_json(judge_json_path, skipped_res.model_dump())
        return skipped_res, False

    candidate_id = f"Candidate-{uuid.uuid4().hex[:8]}"
    references_dir = output_dir / "_references" / eval_cfg.slug
    schema_obj = build_judge_schema(eval_cfg)
    weight_map = {r.id: r.weight for r in eval_cfg.rubric}
    hard_timeout = parse_duration_seconds(judge_cfg.max_time) + 60.0

    with tempfile.TemporaryDirectory(prefix="fair-eval-judge-") as tmp_root_str:
        tmp_root = Path(tmp_root_str)
        staging_dir = tmp_root / "staging"
        session_dir = tmp_root / "session"
        staging_dir.mkdir()
        session_dir.mkdir()
        schema_path = tmp_root / "schema.json"
        atomic_write_json(schema_path, schema_obj)

        attached_images, prompt_text = stage_blind_bundle(
            pair_dir=pair_dir,
            eval_cfg=eval_cfg,
            verify_result=verify_res,
            references_dir=references_dir,
            staging_dir=staging_dir,
            candidate_id=candidate_id,
        )

        last_error: str | None = None
        total_judge_cost: float | None = None

        for attempt in range(2):
            attempt_session_dir = session_dir / f"attempt-{attempt}"
            attempt_session_dir.mkdir(parents=True, exist_ok=True)
            cmd = build_judge_command(
                omp_bin=omp_bin,
                judge_cfg=judge_cfg,
                schema_path=schema_path,
                staging_dir=staging_dir,
                session_dir=attempt_session_dir,
                attached_images=attached_images,
                prompt_text=prompt_text,
            )
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=hard_timeout)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.communicate()
                last_error = f"Judge timed out after {hard_timeout}s"
                continue

            stdout_text = stdout_b.decode("utf-8", errors="replace")
            stderr_text = stderr_b.decode("utf-8", errors="replace")
            _, attempt_cost = parse_omp_events(stdout_text)
            if attempt_cost is not None:
                total_judge_cost = (total_judge_cost or 0.0) + attempt_cost

            if proc.returncode != 0:
                last_error = (
                    f"Judge exited with code {proc.returncode} (attempt {attempt + 1}): "
                    f"{stderr_text.strip()[:300]}"
                )
                continue

            try:
                payload = extract_judge_payload(stdout_text, stdout_text)
                raw_scores = payload.get("scores", [])
                scores = [
                    CriterionScore(
                        criterion_id=s["criterion_id"],
                        weight=weight_map[s["criterion_id"]],
                        score=float(s["score"]),
                        evidence=str(s["evidence"]),
                    )
                    for s in raw_scores
                ]
                weighted = compute_weighted_total(scores, eval_cfg.rubric)
                result = JudgeResult(
                    judge_model=judge_cfg.model,
                    judge_thinking=judge_cfg.thinking,
                    candidate_id=candidate_id,
                    judged_at=datetime.now(timezone.utc).astimezone().isoformat(),
                    judge_cost_usd=total_judge_cost,
                    scores=scores,
                    weighted_total=weighted,
                    strengths=[str(x) for x in payload.get("strengths", [])],
                    weaknesses=[str(x) for x in payload.get("weaknesses", [])],
                    overall_comment=str(payload.get("overall_comment", "")),
                    error=None,
                )
                atomic_write_json(judge_json_path, result.model_dump())
                return result, False
            except Exception as exc:
                last_error = f"Judge payload parse/validation error: {exc}"

        failed_result = JudgeResult(
            judge_model=judge_cfg.model,
            judge_thinking=judge_cfg.thinking,
            candidate_id=candidate_id,
            judged_at=datetime.now(timezone.utc).astimezone().isoformat(),
            judge_cost_usd=total_judge_cost,
            scores=[],
            weighted_total=None,
            strengths=[],
            weaknesses=[],
            overall_comment="Judge evaluation failed after retry.",
            error=last_error or "Unknown judge error",
        )
        atomic_write_json(judge_json_path, failed_result.model_dump())
        return failed_result, False


async def judge_matrix(
    config: BenchmarkConfig,
    models: list[ModelSpec],
    evals: list[EvalConfig],
    output_dir: Path,
    omp_bin: str = "omp",
    force: bool = False,
) -> list[tuple[str, str, JudgeResult, bool]]:
    results: list[tuple[str, str, JudgeResult, bool]] = []
    for m in models:
        for ev in evals:
            res, skipped = await judge_candidate(
                model_spec=m,
                eval_cfg=ev,
                judge_cfg=config.judge,
                output_dir=output_dir,
                omp_bin=omp_bin,
                force=force,
            )
            results.append((m.slug, ev.slug, res, skipped))
    return results
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_judge.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit Task 5**

```bash
git add src/fair_eval/judge.py tests/test_judge.py
git commit -m "feat: add blind multimodal LLM-as-a-Judge stage"
```

---

### Task 6: Leaderboard & Standalone Visual Comparison Reporter (`reporter.py`)

**Files:**
- Create: `src/fair_eval/reporter.py`
- Create: `src/fair_eval/templates/report.html.j2`
- Create: `tests/test_reporter.py`

**Interfaces:**
- Consumes: `config.{BenchmarkConfig, EvalConfig, ModelSpec, effective_thinking}`, `io_utils.{atomic_write_json, atomic_write_text}`, `omp_runner.RunResult`, `verifier.VerifyResult`, `judge.JudgeResult`.
- Produces: `generate_reports(config: BenchmarkConfig, evals: list[EvalConfig], output_dir: Path, models: list[ModelSpec] | None = None) -> tuple[Path, Path, Path]`.

- [ ] **Step 1: Write the failing test in `tests/test_reporter.py`**

```python
import json
from pathlib import Path

from fair_eval.config import BenchmarkConfig, EvalConfig, JudgeConfig, ModelSpec, RubricItem
from fair_eval.reporter import generate_reports


def _seed_pair(
    output_dir: Path,
    model_slug: str,
    eval_slug: str,
    score: float | None,
    cost: float | None,
    passed: bool,
    status: str = "ok",
    comment: str = "Good work",
) -> None:
    pair = output_dir / model_slug / eval_slug
    meta = pair / ".fair-eval"
    shots = meta / "screenshots"
    shots.mkdir(parents=True, exist_ok=True)
    (pair / "index.html").write_text("<h1>Demo</h1>", encoding="utf-8")
    (shots / "index-initial.png").write_bytes(b"PNG")

    (meta / "run.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "model_slug": model_slug,
                "model_id": "prov/mod",
                "thinking": "high",
                "eval_slug": eval_slug,
                "status": status,
                "exit_code": 0 if status == "ok" else 1,
                "started_at": "2026-12-14T21:00:00+08:00",
                "finished_at": "2026-12-14T21:01:00+08:00",
                "duration_sec": 42.5,
                "usage": {"total_tokens": 1000},
                "cost_usd": cost,
                "files_created": ["index.html"],
                "command_args": [],
                "error": None if status == "ok" else "boom",
            }
        ),
        encoding="utf-8",
    )
    (meta / "verify.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "profile": "generic",
                "verified_at": "2026-12-14T21:01:30+08:00",
                "expected_html_count": 1,
                "found_html_count": 1,
                "keyword_matches": {},
                "passed": passed,
                "summary_errors": [] if passed else ["<script>alert(1)</script>"],
                "pages": [
                    {
                        "path": "index.html",
                        "title": "Demo",
                        "console_errors": [],
                        "page_errors": [],
                        "failed_requests": [],
                        "blank_screen": False,
                        "dom_metrics": {},
                        "screenshots": {"initial": ".fair-eval/screenshots/index-initial.png"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    if score is not None:
        (meta / "judge.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "judge_model": "prov/judge",
                    "judge_thinking": "high",
                    "candidate_id": "Candidate-1",
                    "judged_at": "2026-12-14T21:02:00+08:00",
                    "judge_cost_usd": 0.02,
                    "scores": [
                        {"criterion_id": "q", "weight": 100, "score": score / 10.0, "evidence": "ev"}
                    ],
                    "weighted_total": score,
                    "strengths": ["clean"],
                    "weaknesses": [],
                    "overall_comment": comment,
                }
            ),
            encoding="utf-8",
        )


def test_generate_reports_ranking_links_and_xss_escaping(tmp_path: Path):
    out_dir = tmp_path / "output"
    cfg = BenchmarkConfig(
        judge=JudgeConfig(model="prov/judge"),
        models=[
            ModelSpec(slug="m-alpha", model="prov/alpha", thinking="high"),
            ModelSpec(slug="m-beta", model="prov/beta", thinking="low"),
        ],
    )
    ev = EvalConfig(
        slug="arcade-games",
        title="Arcade",
        tools=["read", "write"],
        rubric=[RubricItem(id="q", name="Quality", weight=100, description="Q")],
        prompt="games",
    )
    _seed_pair(out_dir, "m-alpha", "arcade-games", score=88.0, cost=0.20, passed=True, comment="Nice <script>alert(9)</script>")
    _seed_pair(out_dir, "m-beta", "arcade-games", score=65.0, cost=0.05, passed=False, status="error")

    summary_p, md_p, html_p = generate_reports(cfg, [ev], out_dir)
    assert summary_p.exists() and md_p.exists() and html_p.exists()

    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    assert summary["leaderboard"][0]["model_slug"] == "m-alpha"

    md_text = md_p.read_text(encoding="utf-8")
    assert "m-alpha" in md_text and "m-beta" in md_text
    assert md_text.index("m-alpha") < md_text.index("m-beta")

    html_text = html_p.read_text(encoding="utf-8")
    assert "../m-alpha/arcade-games/index.html" in html_text
    assert "<script>alert(1)</script>" not in html_text
    assert "<script>alert(9)</script>" not in html_text
    assert "&lt;script&gt;alert(9)&lt;/script&gt;" in html_text
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_reporter.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'fair_eval.reporter'`

- [ ] **Step 3: Implement `src/fair_eval/templates/report.html.j2` and `src/fair_eval/reporter.py`**

Create `src/fair_eval/templates/report.html.j2`:

```html
<!doctype html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>fair-eval Benchmark Report</title>
  <style>
    :root {
      --bg: #f8fafc;
      --card: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #475569;
      --accent: #2563eb;
      --ok: #15803d;
      --warn: #b45309;
      --err: #b91c1c;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }
    header { background: #0f172a; color: #f8fafc; padding: 24px 32px; }
    header h1 { margin: 0 0 4px; font-size: 22px; }
    header p { margin: 0; color: #cbd5e1; font-size: 13px; }
    main { max-width: 1400px; margin: 24px auto; padding: 0 24px 48px; }
    section { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 20px; margin-bottom: 24px; }
    h2 { margin-top: 0; font-size: 18px; }
    table { width: 100%; border-collapse: collapse; font-size: 14px; }
    th, td { text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); }
    th { background: #f1f5f9; font-weight: 600; }
    .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }
    .badge-ok { background: #dcfce7; color: var(--ok); }
    .badge-err { background: #fee2e2; color: var(--err); }
    .badge-warn { background: #fef3c7; color: var(--warn); }
    .tabs { display: flex; gap: 8px; margin-bottom: 16px; flex-wrap: wrap; }
    .tab-btn { border: 1px solid var(--border); background: #f8fafc; padding: 8px 14px; border-radius: 8px; cursor: pointer; font-weight: 600; }
    .tab-btn.active { background: var(--accent); color: #fff; border-color: var(--accent); }
    .eval-pane { display: none; }
    .eval-pane.active { display: block; }
    .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(380px, 1fr)); gap: 16px; }
    .card { border: 1px solid var(--border); border-radius: 10px; padding: 14px; background: #fff; }
    .card-head { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; margin-bottom: 10px; }
    .shots { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 8px; margin: 10px 0; }
    .shot img { width: 100%; height: 110px; object-fit: cover; border: 1px solid var(--border); border-radius: 6px; cursor: zoom-in; display: block; }
    .shot span { font-size: 11px; color: var(--muted); }
    .links { display: flex; flex-wrap: wrap; gap: 8px; margin: 8px 0; }
    .links a { font-size: 12px; color: var(--accent); text-decoration: none; border: 1px solid #bfdbfe; padding: 3px 8px; border-radius: 6px; background: #eff6ff; }
    details { margin-top: 8px; font-size: 13px; }
    summary { cursor: pointer; font-weight: 600; color: var(--muted); }
    .bar-row { display: grid; grid-template-columns: 120px 1fr 48px; align-items: center; gap: 8px; margin: 4px 0; font-size: 12px; }
    .bar-bg { background: #e2e8f0; height: 8px; border-radius: 4px; overflow: hidden; }
    .bar-fill { background: var(--accent); height: 100%; }
    #modal { display: none; position: fixed; inset: 0; background: rgba(15,23,42,0.82); z-index: 100; align-items: center; justify-content: center; padding: 24px; }
    #modal img { max-width: 95vw; max-height: 92vh; border-radius: 8px; background: #fff; }
  </style>
</head>
<body>
<header>
  <h1>fair-eval Benchmark Report</h1>
  <p>Generated at {{ generated_at }} · Judge: {{ judge_model }} (thinking: {{ judge_thinking or 'default' }})</p>
</header>
<main>
  <section>
    <h2>Leaderboard</h2>
    <table>
      <thead>
        <tr>
          <th>Rank</th>
          <th>Model Slug</th>
          <th>Thinking</th>
          <th>Avg Score</th>
          {% for ev in evals %}<th>{{ ev.slug }}</th>{% endfor %}
          <th>Verify Pass</th>
          <th>Total Time (s)</th>
          <th>Total Cost ($)</th>
          <th>Score / $</th>
        </tr>
      </thead>
      <tbody>
        {% for row in leaderboard %}
        <tr>
          <td>#{{ loop.index }}</td>
          <td><strong>{{ row.model_slug }}</strong><br><small style="color:var(--muted)">{{ row.model_id }}</small></td>
          <td>{{ row.thinking or 'default' }}</td>
          <td><strong>{{ '%.2f'|format(row.avg_score) if row.avg_score is not none else 'N/A' }}</strong></td>
          {% for ev in evals %}
            {% set cell = row.eval_scores.get(ev.slug) %}
            <td>{{ '%.1f'|format(cell) if cell is not none else 'N/A' }}</td>
          {% endfor %}
          <td>{{ row.verify_passed }} / {{ row.eval_total }}</td>
          <td>{{ '%.1f'|format(row.total_duration_sec) }}</td>
          <td>{{ '$%.4f'|format(row.total_cost_usd) if row.total_cost_usd is not none else 'N/A' }}</td>
          <td>{{ '%.1f'|format(row.score_per_dollar) if row.score_per_dollar is not none else 'N/A' }}</td>
        </tr>
        {% endfor %}
      </tbody>
    </table>
  </section>

  <section>
    <h2>Quality vs. Cost</h2>
    <svg viewBox="0 0 760 300" style="width:100%;max-width:760px;height:auto;border:1px solid var(--border);border-radius:8px;background:#fff">
      <line x1="60" y1="250" x2="720" y2="250" stroke="#94a3b8" stroke-width="1"/>
      <line x1="60" y1="20" x2="60" y2="250" stroke="#94a3b8" stroke-width="1"/>
      <text x="390" y="285" text-anchor="middle" font-size="12" fill="#475569">Total Cost (USD)</text>
      <text x="20" y="135" text-anchor="middle" font-size="12" fill="#475569" transform="rotate(-90 20 135)">Average Score (0-100)</text>
      <text x="52" y="254" text-anchor="end" font-size="11" fill="#64748b">0</text>
      <text x="52" y="26" text-anchor="end" font-size="11" fill="#64748b">100</text>
      <text x="60" y="268" text-anchor="middle" font-size="11" fill="#64748b">$0</text>
      <text x="720" y="268" text-anchor="middle" font-size="11" fill="#64748b">${{ '%.3f'|format(chart_max_cost) }}</text>
      {% for pt in chart_points %}
        <circle cx="{{ pt.x }}" cy="{{ pt.y }}" r="6" fill="#2563eb" opacity="0.85">
          <title>{{ pt.label }}: score={{ '%.1f'|format(pt.score) }}, cost=${{ '%.4f'|format(pt.cost) }}</title>
        </circle>
        <text x="{{ pt.x + 9 }}" y="{{ pt.y + 4 }}" font-size="11" fill="#0f172a">{{ pt.label }}</text>
      {% endfor %}
    </svg>
  </section>

  <section>
    <h2>Visual Comparison Gallery</h2>
    <div class="tabs">
      {% for ev in evals %}
      <button class="tab-btn {% if loop.first %}active{% endif %}" onclick="selectTab('{{ ev.slug }}', this)">{{ ev.title }} ({{ ev.slug }})</button>
      {% endfor %}
    </div>

    {% for ev in evals %}
    <div class="eval-pane {% if loop.first %}active{% endif %}" id="pane-{{ ev.slug }}">
      <div class="grid">
        {% for item in by_eval[ev.slug] %}
        <div class="card">
          <div class="card-head">
            <div>
              <strong>{{ item.model_slug }}</strong>
              <span style="font-size:12px;color:var(--muted)">({{ item.thinking or 'default' }})</span>
            </div>
            <div>
              {% if item.judge_score is not none %}
                <strong>{{ '%.1f'|format(item.judge_score) }}/100</strong>
              {% else %}
                <strong>N/A</strong>
              {% endif %}
              {% if item.run_status == 'ok' and item.verify_passed %}
                <span class="badge badge-ok">PASS</span>
              {% elif item.run_status != 'ok' %}
                <span class="badge badge-err">{{ item.run_status }}</span>
              {% else %}
                <span class="badge badge-warn">VERIFY FAIL</span>
              {% endif %}
            </div>
          </div>

          <div class="links">
            {% for link in item.html_links %}
              <a href="{{ link.href }}" target="_blank" rel="noopener">Open {{ link.label }}</a>
            {% endfor %}
          </div>

          <div class="shots">
            {% for shot in item.screenshots %}
            <div class="shot">
              <img src="{{ shot.href }}" alt="{{ shot.label }}" onclick="openModal(this.src)">
              <span>{{ shot.label }}</span>
            </div>
            {% endfor %}
          </div>

          <details>
            <summary>Judge Rubric &amp; Diagnostics</summary>
            {% if item.scores %}
              {% for sc in item.scores %}
              <div class="bar-row">
                <span>{{ sc.criterion_id }} ({{ sc.weight }}%)</span>
                <div class="bar-bg"><div class="bar-fill" style="width: {{ (sc.score * 10)|round(1) }}%"></div></div>
                <span>{{ '%.1f'|format(sc.score) }}/10</span>
              </div>
              <p style="margin:2px 0 8px;color:var(--muted)">{{ sc.evidence }}</p>
              {% endfor %}
            {% endif %}
            {% if item.overall_comment %}
              <p><strong>Judge:</strong> {{ item.overall_comment }}</p>
            {% endif %}
            {% if item.verify_errors %}
              <p style="color:var(--err)"><strong>Verify errors:</strong> {{ item.verify_errors | join('; ') }}</p>
            {% endif %}
            {% if item.run_error %}
              <p style="color:var(--err)"><strong>Run error:</strong> {{ item.run_error }}</p>
            {% endif %}
          </details>
        </div>
        {% endfor %}
      </div>
    </div>
    {% endfor %}
  </section>
</main>
<div id="modal" onclick="this.style.display='none'"><img id="modal-img" src="" alt="Preview"></div>
<script>
function selectTab(slug, btn) {
  document.querySelectorAll('.eval-pane').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
  document.getElementById('pane-' + slug).classList.add('active');
  btn.classList.add('active');
}
function openModal(src) {
  document.getElementById('modal-img').src = src;
  document.getElementById('modal').style.display = 'flex';
}
</script>
</body>
</html>
```

Create `src/fair_eval/reporter.py`:

```python
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from fair_eval.config import BenchmarkConfig, EvalConfig, ModelSpec, effective_thinking
from fair_eval.io_utils import atomic_write_json, atomic_write_text

_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


def _read_json_optional(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def generate_reports(
    config: BenchmarkConfig,
    evals: list[EvalConfig],
    output_dir: Path,
    models: list[ModelSpec] | None = None,
) -> tuple[Path, Path, Path]:
    reports_dir = output_dir / "_reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    selected_models = models if models is not None else config.models

    leaderboard: list[dict[str, Any]] = []
    by_eval: dict[str, list[dict[str, Any]]] = {ev.slug: [] for ev in evals}

    for m in selected_models:
        eval_scores: dict[str, float | None] = {}
        valid_scores: list[float] = []
        verify_passed = 0
        total_duration = 0.0
        total_cost: float | None = None

        for ev in evals:
            pair_dir = output_dir / m.slug / ev.slug
            meta_dir = pair_dir / ".fair-eval"
            run_data = _read_json_optional(meta_dir / "run.json")
            verify_data = _read_json_optional(meta_dir / "verify.json")
            judge_data = _read_json_optional(meta_dir / "judge.json")

            run_status = run_data.get("status", "missing") if run_data else "missing"
            run_error = run_data.get("error") if run_data else None
            if run_data and isinstance(run_data.get("duration_sec"), (int, float)):
                total_duration += float(run_data["duration_sec"])
            if run_data and isinstance(run_data.get("cost_usd"), (int, float)):
                total_cost = (total_cost or 0.0) + float(run_data["cost_usd"])

            v_passed = bool(verify_data and verify_data.get("passed"))
            if v_passed:
                verify_passed += 1
            verify_errors = verify_data.get("summary_errors", []) if verify_data else []

            j_score = (
                float(judge_data["weighted_total"])
                if judge_data and isinstance(judge_data.get("weighted_total"), (int, float))
                else None
            )
            eval_scores[ev.slug] = j_score
            if j_score is not None:
                valid_scores.append(j_score)

            html_links: list[dict[str, str]] = []
            screenshots: list[dict[str, str]] = []
            if verify_data:
                for p in verify_data.get("pages", []):
                    rel_html = p.get("path")
                    if rel_html:
                        html_links.append(
                            {
                                "label": rel_html,
                                "href": f"../{m.slug}/{ev.slug}/{rel_html}",
                            }
                        )
                    for kind, shot_rel in p.get("screenshots", {}).items():
                        screenshots.append(
                            {
                                "label": f"{rel_html} ({kind})",
                                "href": f"../{m.slug}/{ev.slug}/{shot_rel}",
                            }
                        )

            by_eval[ev.slug].append(
                {
                    "model_slug": m.slug,
                    "model_id": m.model,
                    "thinking": effective_thinking(m, config.defaults),
                    "run_status": run_status,
                    "run_error": run_error,
                    "verify_passed": v_passed,
                    "verify_errors": verify_errors,
                    "judge_score": j_score,
                    "scores": judge_data.get("scores", []) if judge_data else [],
                    "overall_comment": judge_data.get("overall_comment", "") if judge_data else "",
                    "html_links": html_links,
                    "screenshots": screenshots,
                }
            )

        avg_score = round(sum(valid_scores) / len(valid_scores), 2) if valid_scores else None
        score_per_dollar = (
            round(avg_score / total_cost, 2)
            if avg_score is not None and total_cost is not None and total_cost > 0
            else None
        )
        leaderboard.append(
            {
                "model_slug": m.slug,
                "model_id": m.model,
                "thinking": effective_thinking(m, config.defaults),
                "avg_score": avg_score,
                "eval_scores": eval_scores,
                "verify_passed": verify_passed,
                "eval_total": len(evals),
                "total_duration_sec": round(total_duration, 2),
                "total_cost_usd": round(total_cost, 6) if total_cost is not None else None,
                "score_per_dollar": score_per_dollar,
            }
        )

    leaderboard.sort(
        key=lambda r: (
            r["avg_score"] is not None,
            r["avg_score"] if r["avg_score"] is not None else -1.0,
            r["verify_passed"],
        ),
        reverse=True,
    )
    for ev_slug in by_eval:
        by_eval[ev_slug].sort(
            key=lambda x: (
                x["judge_score"] is not None,
                x["judge_score"] if x["judge_score"] is not None else -1.0,
            ),
            reverse=True,
        )

    generated_at = datetime.now(timezone.utc).astimezone().isoformat()
    summary = {
        "schema_version": 1,
        "generated_at": generated_at,
        "judge": config.judge.model_dump(),
        "evals": [ev.slug for ev in evals],
        "leaderboard": leaderboard,
        "by_eval": by_eval,
    }
    summary_path = reports_dir / "summary.json"
    atomic_write_json(summary_path, summary)

    # Markdown leaderboard
    headers = ["Rank", "Model", "Thinking", "Avg Score", *[e.slug for e in evals], "Verify", "Time (s)", "Cost ($)", "Score/$"]
    md_lines = [
        "# fair-eval Leaderboard",
        "",
        f"- Generated: `{generated_at}`",
        f"- Judge: `{config.judge.model}` (thinking: `{config.judge.thinking}`)",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for idx, row in enumerate(leaderboard, start=1):
        avg_s = f"{row['avg_score']:.2f}" if row["avg_score"] is not None else "N/A"
        cost_s = f"${row['total_cost_usd']:.4f}" if row["total_cost_usd"] is not None else "N/A"
        spd_s = f"{row['score_per_dollar']:.1f}" if row["score_per_dollar"] is not None else "N/A"
        ev_cells = [
            f"{row['eval_scores'][e.slug]:.1f}" if row["eval_scores"].get(e.slug) is not None else "N/A"
            for e in evals
        ]
        cols = [
            str(idx),
            row["model_slug"],
            str(row["thinking"] or "default"),
            avg_s,
            *ev_cells,
            f"{row['verify_passed']}/{row['eval_total']}",
            f"{row['total_duration_sec']:.1f}",
            cost_s,
            spd_s,
        ]
        md_lines.append("| " + " | ".join(cols) + " |")

    md_lines.extend(["", "## Failures & Anomalies", ""])
    anomalies = []
    for ev_slug, items in by_eval.items():
        for item in items:
            if item["run_status"] != "ok" or not item["verify_passed"]:
                anomalies.append(
                    f"- `{item['model_slug']}` / `{ev_slug}`: run=`{item['run_status']}` "
                    f"verify_passed=`{item['verify_passed']}` "
                    f"errors={item['verify_errors'] or ([item['run_error']] if item['run_error'] else [])}"
                )
    md_lines.extend(anomalies if anomalies else ["- None"])
    md_path = reports_dir / "leaderboard.md"
    atomic_write_text(md_path, "\n".join(md_lines) + "\n")

    # Quality vs Cost SVG coordinates
    costs = [r["total_cost_usd"] for r in leaderboard if r["total_cost_usd"] is not None and r["avg_score"] is not None]
    max_cost = max(costs) if costs and max(costs) > 0 else 1.0
    chart_points = []
    for r in leaderboard:
        if r["avg_score"] is not None and r["total_cost_usd"] is not None:
            px = 60.0 + (r["total_cost_usd"] / max_cost) * 660.0
            py = 250.0 - (r["avg_score"] / 100.0) * 230.0
            chart_points.append(
                {
                    "label": r["model_slug"],
                    "score": r["avg_score"],
                    "cost": r["total_cost_usd"],
                    "x": round(px, 1),
                    "y": round(py, 1),
                }
            )

    env = Environment(
        loader=FileSystemLoader(str(_TEMPLATES_DIR)),
        autoescape=select_autoescape(["html", "j2"]),
    )
    template = env.get_template("report.html.j2")
    html_content = template.render(
        generated_at=generated_at,
        judge_model=config.judge.model,
        judge_thinking=config.judge.thinking,
        evals=evals,
        leaderboard=leaderboard,
        by_eval=by_eval,
        chart_points=chart_points,
        chart_max_cost=max_cost,
    )
    html_path = reports_dir / "report.html"
    atomic_write_text(html_path, html_content)
    return summary_path, md_path, html_path
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_reporter.py -v`
Expected: PASS (1 passed)

- [ ] **Step 5: Commit Task 6**

```bash
git add src/fair_eval/reporter.py src/fair_eval/templates/report.html.j2 tests/test_reporter.py
git commit -m "feat: add leaderboard and standalone visual comparison reporter"
```

---

### Task 7: Typer CLI (`cli.py`) & End-to-End Integration Pipeline Test (`test_e2e_pipeline.py`)

**Files:**
- Create: `src/fair_eval/cli.py`
- Create: `tests/test_e2e_pipeline.py`

**Interfaces:**
- Consumes: `config.{load_benchmark_config, load_all_evals, filter_matrix}`, `omp_runner.{validate_omp_models, run_matrix}`, `prepare.prepare_all`, `verifier.verify_matrix`, `judge.judge_matrix`, `reporter.generate_reports`.
- Produces: Typer CLI `app` (`validate`, `prepare`, `run`, `verify`, `judge`, `report`, `all`) and `check_playwright_chromium() -> None`.

- [ ] **Step 1: Write the failing test in `tests/test_e2e_pipeline.py`**

```python
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import stat
import threading
from typer.testing import CliRunner

from fair_eval.cli import app


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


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
        evals_dir = tmp_path / "evals"
        ev_dir = evals_dir / "mini-chart"
        ev_dir.mkdir(parents=True)
        (ev_dir / "prompt.md").write_text("Draw a chart", encoding="utf-8")
        (ev_dir / "eval.yaml").write_text(
            f"""
slug: "mini-chart"
title: "Mini Chart"
tools: ["read", "write"]
reference_urls:
  - id: "style"
    url: "http://127.0.0.1:{port}/style.html"
    description: "Style ref"
verify:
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

        # 3. Mock omp binary supporting models --json, --version, candidate mode, and judge mode
        mock_omp = tmp_path / "omp"
        mock_omp.write_text(
            """#!/usr/bin/env python3
import json, pathlib, sys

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
        "<html><head><title>Good</title></head><body><svg width='400' height='200'><circle cx='200' cy='100' r='40' fill='blue'/></svg></body></html>",
        encoding="utf-8",
    )
    print(json.dumps({"type": "result", "usage": {"input_tokens": 100, "output_tokens": 50}, "cost_usd": 0.05}))
    sys.exit(0)

if model == "mock/broken":
    (cwd / "chart.html").write_text(
        "<html><head><title>Bad</title></head><body><script>throwBoom();</script></body></html>",
        encoding="utf-8",
    )
    print(json.dumps({"type": "result", "usage": {"input_tokens": 100, "output_tokens": 50}, "cost_usd": 0.04}))
    sys.exit(0)
""",
            encoding="utf-8",
        )
        mock_omp.chmod(mock_omp.stat().st_mode | stat.S_IEXEC)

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

        summary = json.loads((out_dir / "_reports" / "summary.json").read_text(encoding="utf-8"))
        assert summary["leaderboard"][0]["model_slug"] == "model-good"
        assert summary["leaderboard"][0]["avg_score"] == 90.0
        assert summary["leaderboard"][1]["model_slug"] == "model-broken"
        assert summary["leaderboard"][1]["avg_score"] == 30.0
        assert (out_dir / "_reports" / "report.html").exists()
        assert (out_dir / "_references" / "mini-chart" / "ref-style-viewport.png").exists()

        # Resume check: re-running `run` skips both completed candidates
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
                "--omp-bin",
                str(mock_omp),
            ],
        )
        assert res_resume.exit_code == 0
        assert "skipped" in res_resume.output.lower()
    finally:
        srv.shutdown()
        srv.server_close()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_e2e_pipeline.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'fair_eval.cli'`

- [ ] **Step 3: Implement `src/fair_eval/cli.py`**

```python
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

from playwright.sync_api import sync_playwright
from rich.console import Console
from rich.table import Table
import typer

from fair_eval.config import (
    BenchmarkConfig,
    EvalConfig,
    ModelSpec,
    filter_matrix,
    load_all_evals,
    load_benchmark_config,
)
from fair_eval.judge import judge_matrix
from fair_eval.omp_runner import run_matrix, validate_omp_models
from fair_eval.prepare import prepare_all
from fair_eval.reporter import generate_reports
from fair_eval.verifier import verify_matrix

app = typer.Typer(name="fair-eval", help="Isolated omp-based LLM evaluation benchmark suite.")
console = Console()


def _parse_csv(value: Optional[str]) -> list[str] | None:
    if not value:
        return None
    parts = [p.strip() for p in value.split(",") if p.strip()]
    return parts or None


def _load_selected(
    config_path: Path,
    evals_dir: Path,
    models_opt: Optional[str],
    evals_opt: Optional[str],
) -> tuple[BenchmarkConfig, list[ModelSpec], list[EvalConfig]]:
    cfg = load_benchmark_config(config_path)
    all_evals = load_all_evals(evals_dir)
    sel_models, sel_evals = filter_matrix(cfg, all_evals, _parse_csv(models_opt), _parse_csv(evals_opt))
    return cfg, sel_models, sel_evals


def check_playwright_chromium() -> None:
    with sync_playwright() as pw:
        exe = Path(pw.chromium.executable_path)
        if not exe.exists():
            raise RuntimeError(
                "Playwright Chromium binary not found. Run: uv run playwright install chromium"
            )


def _run_validate(cfg: BenchmarkConfig, omp_bin: str) -> None:
    warnings = validate_omp_models(cfg, omp_bin=omp_bin)
    check_playwright_chromium()
    console.print("[green]Validation passed.[/green]")
    for w in warnings:
        console.print(f"[yellow]Warning:[/yellow] {w}")


@app.command()
def validate(
    config: Path = typer.Option(Path("config/models.yaml"), "--config", help="Path to models.yaml"),
    evals_dir: Path = typer.Option(Path("evals"), "--evals-dir", help="Path to evals directory"),
    omp_bin: str = typer.Option("omp", "--omp-bin", help="omp executable path"),
) -> None:
    """Validate configs, omp model catalog, and Playwright Chromium."""
    cfg = load_benchmark_config(config)
    evals = load_all_evals(evals_dir)
    _run_validate(cfg, omp_bin)
    console.print(f"Loaded {len(cfg.models)} model(s) and {len(evals)} eval(s).")


@app.command()
def prepare(
    config: Path = typer.Option(Path("config/models.yaml"), "--config"),
    evals_dir: Path = typer.Option(Path("evals"), "--evals-dir"),
    output_dir: Path = typer.Option(Path("output"), "--output-dir"),
    evals: Optional[str] = typer.Option(None, "--evals"),
    force: bool = typer.Option(False, "--force"),
) -> None:
    """Capture external reference URLs once into output/_references/."""
    _, _, sel_evals = _load_selected(config, evals_dir, None, evals)
    res = asyncio.run(prepare_all(sel_evals, output_dir, force=force))
    for slug, metas in res.items():
        warns = [m.warning for m in metas if m.warning]
        console.print(f"Prepared [bold]{slug}[/bold]: {len(metas)} reference(s)")
        for w in warns:
            console.print(f"  [yellow]Warning:[/yellow] {w}")


@app.command()
def run(
    config: Path = typer.Option(Path("config/models.yaml"), "--config"),
    evals_dir: Path = typer.Option(Path("evals"), "--evals-dir"),
    output_dir: Path = typer.Option(Path("output"), "--output-dir"),
    models: Optional[str] = typer.Option(None, "--models"),
    evals: Optional[str] = typer.Option(None, "--evals"),
    concurrency: Optional[int] = typer.Option(None, "--concurrency"),
    force: bool = typer.Option(False, "--force"),
    omp_bin: str = typer.Option("omp", "--omp-bin"),
) -> None:
    """Execute model x evaluation matrix under sterile omp isolation."""
    cfg, sel_models, sel_evals = _load_selected(config, evals_dir, models, evals)
    results = asyncio.run(
        run_matrix(
            config=cfg,
            models=sel_models,
            evals=sel_evals,
            output_dir=output_dir,
            concurrency=concurrency,
            omp_bin=omp_bin,
            force=force,
        )
    )
    table = Table(title="Run Summary")
    table.add_column("Model")
    table.add_column("Eval")
    table.add_column("Status")
    table.add_column("Time (s)")
    table.add_column("Cost ($)")
    for r, skipped in results:
        label = f"{r.status} (skipped)" if skipped else r.status
        table.add_row(
            r.model_slug,
            r.eval_slug,
            label,
            f"{r.duration_sec:.1f}",
            f"{r.cost_usd:.4f}" if r.cost_usd is not None else "N/A",
        )
    console.print(table)


@app.command()
def verify(
    config: Path = typer.Option(Path("config/models.yaml"), "--config"),
    evals_dir: Path = typer.Option(Path("evals"), "--evals-dir"),
    output_dir: Path = typer.Option(Path("output"), "--output-dir"),
    models: Optional[str] = typer.Option(None, "--models"),
    evals: Optional[str] = typer.Option(None, "--evals"),
    force: bool = typer.Option(False, "--force"),
) -> None:
    """Verify generated HTML artifacts with Playwright Chromium and capture screenshots."""
    _, sel_models, sel_evals = _load_selected(config, evals_dir, models, evals)
    results = asyncio.run(verify_matrix(sel_models, sel_evals, output_dir, force=force))
    for m_slug, e_slug, r, skipped in results:
        tag = "skipped" if skipped else ("PASS" if r.passed else "FAIL")
        console.print(f"Verify {m_slug} / {e_slug}: {tag} ({r.found_html_count} HTML)")


@app.command()
def judge(
    config: Path = typer.Option(Path("config/models.yaml"), "--config"),
    evals_dir: Path = typer.Option(Path("evals"), "--evals-dir"),
    output_dir: Path = typer.Option(Path("output"), "--output-dir"),
    models: Optional[str] = typer.Option(None, "--models"),
    evals: Optional[str] = typer.Option(None, "--evals"),
    force: bool = typer.Option(False, "--force"),
    omp_bin: str = typer.Option("omp", "--omp-bin"),
) -> None:
    """Run blind multimodal LLM-as-a-Judge scoring."""
    cfg, sel_models, sel_evals = _load_selected(config, evals_dir, models, evals)
    results = asyncio.run(
        judge_matrix(cfg, sel_models, sel_evals, output_dir, omp_bin=omp_bin, force=force)
    )
    for m_slug, e_slug, r, skipped in results:
        tag = "skipped" if skipped else (f"{r.weighted_total:.1f}" if r.weighted_total is not None else "ERR")
        console.print(f"Judge {m_slug} / {e_slug}: {tag}")


@app.command()
def report(
    config: Path = typer.Option(Path("config/models.yaml"), "--config"),
    evals_dir: Path = typer.Option(Path("evals"), "--evals-dir"),
    output_dir: Path = typer.Option(Path("output"), "--output-dir"),
    models: Optional[str] = typer.Option(None, "--models"),
    evals: Optional[str] = typer.Option(None, "--evals"),
) -> None:
    """Generate summary.json, leaderboard.md, and standalone report.html."""
    cfg, sel_models, sel_evals = _load_selected(config, evals_dir, models, evals)
    summary_p, md_p, html_p = generate_reports(cfg, sel_evals, output_dir, models=sel_models)
    console.print(f"Reports written:\n- {summary_p}\n- {md_p}\n- {html_p}")


@app.command("all")
def run_all(
    config: Path = typer.Option(Path("config/models.yaml"), "--config"),
    evals_dir: Path = typer.Option(Path("evals"), "--evals-dir"),
    output_dir: Path = typer.Option(Path("output"), "--output-dir"),
    models: Optional[str] = typer.Option(None, "--models"),
    evals: Optional[str] = typer.Option(None, "--evals"),
    concurrency: Optional[int] = typer.Option(None, "--concurrency"),
    force: bool = typer.Option(False, "--force"),
    omp_bin: str = typer.Option("omp", "--omp-bin"),
) -> None:
    """Run validate -> prepare -> run -> verify -> judge -> report end-to-end."""
    cfg, sel_models, sel_evals = _load_selected(config, evals_dir, models, evals)
    _run_validate(cfg, omp_bin)
    asyncio.run(prepare_all(sel_evals, output_dir, force=force))
    asyncio.run(
        run_matrix(
            config=cfg,
            models=sel_models,
            evals=sel_evals,
            output_dir=output_dir,
            concurrency=concurrency,
            omp_bin=omp_bin,
            force=force,
        )
    )
    asyncio.run(verify_matrix(sel_models, sel_evals, output_dir, force=force))
    asyncio.run(judge_matrix(cfg, sel_models, sel_evals, output_dir, omp_bin=omp_bin, force=force))
    summary_p, md_p, html_p = generate_reports(cfg, sel_evals, output_dir, models=sel_models)
    console.print(f"[green]All stages complete.[/green]\n- {summary_p}\n- {md_p}\n- {html_p}")


if __name__ == "__main__":
    app()
```

- [ ] **Step 4: Run full test suite & linter**

Run:
```bash
uv run pytest -v
uv run ruff check src tests
```
Expected: All tests across `test_config.py`, `test_omp_runner.py`, `test_prepare.py`, `test_verifier.py`, `test_judge.py`, `test_reporter.py`, `test_e2e_pipeline.py` PASS, and `ruff check` passes with 0 errors.

- [ ] **Step 5: Live smoke test against real `omp v19.5.1` (post-test verification)**

Run a quick 1-model 1-eval validation check (`uv run fair-eval validate`) to confirm `config/models.yaml` selectors resolve cleanly against your authenticated `omp` catalog, and optionally run a cheap model (`claude-haiku-5.5-high`) on `arcade-games` to verify live `--mode json` and `--output-schema` fields.

- [ ] **Step 6: Commit Task 7**

```bash
git add src/fair_eval/cli.py tests/test_e2e_pipeline.py
git commit -m "feat: add Typer CLI and end-to-end Playwright pipeline integration test"
```
