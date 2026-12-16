# Unified EvalAdapter & GDPval-AA Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Introduce a unified `EvalAdapter` plugin architecture (`omp_html` default + `gdpval` suite) to run, verify, blind-judge, and report `openai/gdpval` tasks natively inside `fair-eval` using `omp` and macOS Seatbelt isolation.

**Architecture:** Refactor stage execution behind an `EvalAdapter` protocol and registry keyed by `EvalConfig.kind` (default `"omp_html"`). Keep existing `omp_html` evaluations unchanged through a thin `OmpHtmlAdapter`, and implement `GdpvalAdapter` plus a multi-format `doc_inspect` extractor/renderer (`openpyxl`, `python-docx`, `python-pptx`, `pypdf`, `soffice`, `pypdfium2`) that stores per-task artifacts under `tasks/<task_id>/` and aggregates suite metrics into `.fair-eval/{run,verify,judge}.json` for single-column leaderboard and drill-down HTML reporting.

**Tech Stack:** Python 3.12+, Pydantic v2, PyYAML, Typer, Rich, Jinja2, asyncio, huggingface-hub, pyarrow, openpyxl, python-docx, python-pptx, pypdf, pypdfium2, Pillow, Playwright, LibreOffice (`soffice`), pytest, ruff, uv.

**Spec:** `docs/superpowers/specs/2026-12-16-gdpval-adapter-design.md`

## Global Constraints

- Python 3.12+ managed strictly via `uv` (`UV_PYTHON_PREFERENCE=only-managed uv sync --extra dev`, `uv run pytest`, `uv run ruff check src tests`). Never use bare `pip` or Homebrew Python for `.venv`.
- Line length 100, target Python 3.12 (`pyproject.toml` ruff config).
- Backward compatibility: existing `evals/arcade-games/` and `evals/opencode-go-chart/` remain untouched and 100% behaviorally identical (`kind` defaults to `"omp_html"`). Existing `tests/test_e2e_pipeline.py` monkeypatches on `fair_eval.cli.{check_playwright_chromium,prepare_all,verify_matrix}` must continue passing without modifying those existing tests.
- Hugging Face cache rule: call `huggingface_hub.snapshot_download(repo_id=..., repo_type="dataset", revision=...)` without overriding `cache_dir` so `HF_HOME` (recommended `/Volumes/Samsung980/hf-home/`) is always respected; warn if `HF_HOME` is unset.
- Strict fail-closed Seatbelt sandbox: never weaken `validate_extra_paths`, never expose `output/`, `evals/`, `config/`, repo root, or HF snapshot to candidates, and never use symlinks for candidate reference files (always `shutil.copy2` real files into `ws.work_dir/reference_files/`).
- No survivor bias & strict all-or-nothing completeness:
  - `found_deliverable_count == 0` short-circuits judge and writes deterministic `weighted_total = 0.0`, `skipped = True`, `skip_reason = "no_deliverable"`.
  - If any selected task fails judge (`weighted_total is None`) or is missing `judge.json`, suite-level `weighted_total` MUST be `None` with `error = f"{failed_count}/{len(selected_task_ids)} tasks failed judge"`.
- Non-goals (YAGNI): do NOT implement `ArtificialAnalysis/Stirrup`, pairwise Elo judging, or `tau2-bench` execution logic.
- Final verification gate: `uv run pytest` and `uv run ruff check src tests` must pass cleanly.

## File Structure

- Create: `src/fair_eval/adapters/__init__.py` — Re-export adapter protocol types and registry helpers.
- Create: `src/fair_eval/adapters/base.py` — Define `TaskFilter`, `PrepareSummary`, `AdapterContext`, and `EvalAdapter` Protocol.
- Create: `src/fair_eval/adapters/registry.py` — Adapter registration and `get_adapter(kind)` dispatch lookup.
- Create: `src/fair_eval/adapters/omp_html.py` — `OmpHtmlAdapter` wrapping existing `prepare`/`omp_runner`/`verifier`/`judge` modules.
- Create: `src/fair_eval/adapters/gdpval.py` — `GdpvalAdapter` for HF manifest, subset selection, `candidate-venv`, Seatbelt task execution, verification, blind rubric judging, and suite aggregation.
- Create: `src/fair_eval/doc_inspect.py` — Multi-format document extractor (`.xlsx`/`.docx`/`.pptx`/`.pdf`/text/images/HTML), Excel error detection, and `soffice` + `pypdfium2` PNG rendering.
- Create: `evals/gdpval/eval.yaml` — GDPval-AA suite configuration (`kind: "gdpval"`).
- Create: `evals/gdpval/subsets/stratified-18.yaml` — Locked 9-sector × 2-task subset (`18` verified `openai/gdpval` task IDs).
- Modify: `pyproject.toml` & `uv.lock` — Add `huggingface-hub`, `pyarrow`, `openpyxl`, `python-docx`, `python-pptx`, `pypdf`, `pypdfium2`.
- Modify: `src/fair_eval/config.py` — Add `EvalKind`, `GdpvalConfig`, conditional `EvalConfig` validation, and `load_eval_config()` updates.
- Modify: `src/fair_eval/sandbox.py` — Add internal `extra_ro_subpaths`, `prepend_path_dirs`, `extra_env`, and `resolve_venv_ro_subpaths()`.
- Modify: `src/fair_eval/omp_runner.py` — Add optional `task_id` and `suite_run` fields to `RunResult`.
- Modify: `src/fair_eval/verifier.py` — Add optional `suite_verify` field to `VerifyResult`.
- Modify: `src/fair_eval/judge.py` — Add `GdpvalCriterionVerdict`, optional `criteria`/`rubric_hash`/`include_gold_deliverables` on `SingleJudgeResult`, optional `suite_summary` on `JudgeResult`, and configurable `list_key` on `extract_judge_payload()`.
- Modify: `src/fair_eval/cli.py` — Dispatch lifecycle stages through `get_adapter(kind)` and add `--subset`, `--tasks`, `--sectors`.
- Modify: `src/fair_eval/reporter.py` — Read `suite_summary` and render sector breakdown table in `leaderboard.md` plus `summary.json` passthrough.
- Modify: `src/fair_eval/templates/report.html.j2` — Render Sector Score Matrix and per-task `<details>` accordion inside suite eval panes.
- Modify: `README.md` — Document `EvalAdapter` architecture, GDPval-AA setup, `HF_HOME`, `soffice`, and subset flags.
- Create: `tests/test_adapters_and_config.py`, `tests/test_doc_inspect.py`, `tests/test_gdpval_adapter.py` — Offline unit and mocked end-to-end tests.
- Modify: `tests/test_config.py`, `tests/test_sandbox.py` — Update repo eval inventory test and add Seatbelt `extra_ro_subpaths` tests.

---

### Task 1: Project Dependencies & Config Schema (`EvalKind`, `GdpvalConfig`, Conditional `EvalConfig`)

**Files:**
- Modify: `pyproject.toml:10-19` & `uv.lock`
- Modify: `src/fair_eval/config.py:305-388`
- Create: `tests/test_adapters_and_config.py`

**Interfaces:**
- Consumes: `_validate_slug`, `parse_duration_seconds`, `VALID_OMP_TOOLS`, `ReferenceUrlSpec`, `VerifyConfig`, `RubricItem` in `src/fair_eval/config.py`.
- Produces:
  - `EvalKind = Literal["omp_html", "gdpval"]`
  - `GdpvalConfig(BaseModel)` with fields `dataset_repo: str = "openai/gdpval"`, `revision: str = "main"`, `default_subset: str = "stratified-18"`, `include_gold_deliverables: bool = True`, `max_rendered_pages_per_file: int = Field(default=6, ge=1, le=20)`, `candidate_image_cap: int = Field(default=8, ge=1, le=20)`, `gold_image_cap: int = Field(default=4, ge=0, le=12)`, `candidate_venv_dir: str = "~/Library/Caches/fair-eval/candidate-venv"`
  - `EvalConfig` with `kind: EvalKind = "omp_html"`, `rubric: list[RubricItem] = Field(default_factory=list)`, `prompt: str | None = None`, `gdpval: GdpvalConfig | None = None`, `eval_dir: Path | None = Field(default=None, exclude=True)`
  - Updated `load_eval_config(eval_dir: Path) -> EvalConfig`

- [ ] **Step 1: Add GDPval and document inspection dependencies to `pyproject.toml` and sync with `uv`**

Update `dependencies` in `pyproject.toml`:

```toml
dependencies = [
  "huggingface-hub>=0.27.0",
  "jinja2>=3.1.4",
  "openpyxl>=3.1.5",
  "pillow>=10.4.0",
  "playwright>=1.49.0",
  "pyarrow>=18.0.0",
  "pydantic>=2.9.0",
  "pypdf>=5.1.0",
  "pypdfium2>=4.30.0",
  "python-docx>=1.1.2",
  "python-pptx>=1.0.2",
  "pyyaml>=6.0.2",
  "rich>=13.9.0",
  "typer>=0.15.0",
]
```

Run:
```bash
UV_PYTHON_PREFERENCE=only-managed uv sync --extra dev
```
Expected: `.venv` and `uv.lock` update cleanly with exit code 0.

- [ ] **Step 2: Write the failing tests in `tests/test_adapters_and_config.py`**

Create `tests/test_adapters_and_config.py`:

```python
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
```

- [ ] **Step 3: Run test to verify it fails**

Run:
```bash
uv run pytest tests/test_adapters_and_config.py -v
```
Expected: FAIL (`ImportError: cannot import name 'GdpvalConfig' from 'fair_eval.config'`).

- [ ] **Step 4: Implement `EvalKind`, `GdpvalConfig`, and conditional `EvalConfig` validation in `src/fair_eval/config.py`**

Edit `src/fair_eval/config.py` around lines 304-388:

```python
EvalKind = Literal["omp_html", "gdpval"]


class GdpvalConfig(BaseModel):
    dataset_repo: str = "openai/gdpval"
    revision: str = "main"
    default_subset: str = "stratified-18"
    include_gold_deliverables: bool = True
    max_rendered_pages_per_file: int = Field(default=6, ge=1, le=20)
    candidate_image_cap: int = Field(default=8, ge=1, le=20)
    gold_image_cap: int = Field(default=4, ge=0, le=12)
    candidate_venv_dir: str = "~/Library/Caches/fair-eval/candidate-venv"

    @field_validator("dataset_repo", "revision", "candidate_venv_dir")
    @classmethod
    def _check_non_empty(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("GdpvalConfig string fields must not be empty")
        return stripped

    @field_validator("default_subset")
    @classmethod
    def _check_default_subset(cls, v: str) -> str:
        return _validate_slug(v)


class EvalConfig(BaseModel):
    kind: EvalKind = "omp_html"
    slug: str
    title: str
    tools: list[str]
    max_time: int | str | None = None
    max_cost: float | None = None
    reference_urls: list[ReferenceUrlSpec] = Field(default_factory=list)
    verify: VerifyConfig = Field(default_factory=VerifyConfig)
    rubric: list[RubricItem] = Field(default_factory=list)
    prompt: str | None = None
    gdpval: GdpvalConfig | None = None
    eval_dir: Path | None = Field(default=None, exclude=True)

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
    def _check_prompt(cls, v: str | None) -> str | None:
        if v is None:
            return None
        if not v.strip():
            raise ValueError("prompt.md must not be empty")
        return v.strip()

    @model_validator(mode="after")
    def _check_kind_and_fields(self) -> EvalConfig:
        if self.kind == "omp_html":
            if self.gdpval is not None:
                raise ValueError("eval.gdpval is only valid when kind == 'gdpval'")
            if not self.prompt or not self.prompt.strip():
                raise ValueError("prompt.md must not be empty")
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

        if self.kind == "gdpval":
            if self.rubric:
                raise ValueError("Top-level rubric is not allowed when kind == 'gdpval'")
            if self.reference_urls:
                raise ValueError("reference_urls is not allowed when kind == 'gdpval'")
            if self.gdpval is None:
                self.gdpval = GdpvalConfig()
            return self

        raise ValueError(f"Unsupported eval kind: {self.kind!r}")
```

And update `load_eval_config(eval_dir: Path) -> EvalConfig`:

```python
def load_eval_config(eval_dir: Path) -> EvalConfig:
    eval_yaml = eval_dir / "eval.yaml"
    prompt_md = eval_dir / "prompt.md"
    if not eval_yaml.exists():
        raise FileNotFoundError(f"Missing eval.yaml in {eval_dir}")
    raw = yaml.safe_load(eval_yaml.read_text(encoding="utf-8")) or {}
    kind = raw.get("kind", "omp_html")
    if prompt_md.exists():
        raw["prompt"] = prompt_md.read_text(encoding="utf-8")
    elif kind == "omp_html":
        raise FileNotFoundError(f"Missing prompt.md in {eval_dir}")
    cfg = EvalConfig.model_validate(raw).model_copy(update={"eval_dir": eval_dir.resolve()})
    if cfg.slug != eval_dir.name:
        raise ValueError(
            f"Eval slug {cfg.slug!r} does not match directory name {eval_dir.name!r}"
        )
    return cfg
```

- [ ] **Step 5: Run tests and ruff check**

Run:
```bash
uv run pytest tests/test_adapters_and_config.py tests/test_config.py -v && uv run ruff check src tests
```
Expected: All tests pass and `ruff` reports zero issues.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml uv.lock src/fair_eval/config.py tests/test_adapters_and_config.py
git commit -m "feat: add gdpval dependencies and conditional EvalConfig schema"
```

---

### Task 2: Seatbelt Sandbox Extensions (`extra_ro_subpaths`, `prepend_path_dirs`, `extra_env`, `resolve_venv_ro_subpaths`)

**Files:**
- Modify: `src/fair_eval/sandbox.py:58-72,236-394`
- Modify: `tests/test_sandbox.py`

**Interfaces:**
- Consumes: `SandboxSpec`, `sanitize_env`, `build_seatbelt_profile`, `_collect_ancestors`, `_is_within_or_equal`, `_paths_overlap` in `src/fair_eval/sandbox.py`.
- Produces:
  - `SandboxSpec.extra_ro_subpaths: tuple[Path, ...] = ()`
  - `SandboxSpec.prepend_path_dirs: tuple[Path, ...] = ()`
  - `SandboxSpec.extra_env: tuple[tuple[str, str], ...] = ()`
  - `resolve_venv_ro_subpaths(venv_dir: Path, *, home_real: Path | None = None) -> tuple[Path, ...]`

- [ ] **Step 1: Write the failing tests in `tests/test_sandbox.py`**

Append to `tests/test_sandbox.py`:

```python
def test_seatbelt_extra_ro_subpaths_prepend_path_and_extra_env(tmp_path: Path):
    from fair_eval.sandbox import resolve_venv_ro_subpaths

    home = tmp_path / "home"
    (home / ".omp" / "agent").mkdir(parents=True)
    sb_parent = tmp_path / "sandboxes"
    run_root = sb_parent / "run-gdp"
    work = run_root / "work"
    sess = run_root / "session"
    tmp_dir = run_root / "tmp"
    for d in (work, sess, tmp_dir):
        d.mkdir(parents=True)

    repo_root = tmp_path / "repo"
    out_dir = repo_root / "output"
    out_dir.mkdir(parents=True)

    # Simulate a uv-managed Python toolchain symlinked inside candidate-venv
    uv_py_root = home / ".local" / "share" / "uv" / "python" / "cpython-3.12.8"
    (uv_py_root / "bin").mkdir(parents=True)
    real_py = uv_py_root / "bin" / "python3.12"
    real_py.write_text("#!/bin/sh\n", encoding="utf-8")

    cand_venv = home / "Library" / "Caches" / "fair-eval" / "candidate-venv"
    (cand_venv / "bin").mkdir(parents=True)
    os.symlink(real_py, cand_venv / "bin" / "python3")

    ro_subpaths = resolve_venv_ro_subpaths(cand_venv, home_real=home)
    assert ro_subpaths == (cand_venv.resolve(), uv_py_root.resolve())

    spec = SandboxSpec(
        stage="run",
        sandbox_parent=sb_parent,
        run_root=run_root,
        work_dir=work,
        work_writable=True,
        session_dir=sess,
        tmp_dir=tmp_dir,
        omp_bin="omp",
        deny_paths=(out_dir, repo_root),
        extra_ro_subpaths=ro_subpaths,
        prepend_path_dirs=(cand_venv.resolve() / "bin",),
        extra_env=(
            ("MPLCONFIGDIR", str(tmp_dir.resolve() / "mpl")),
            ("XDG_CONFIG_HOME", str(tmp_dir.resolve() / "xdg-config")),
        ),
    )

    profile = build_seatbelt_profile(spec, home_real=home)
    assert f'(allow file-read* (subpath "{cand_venv.resolve()}"))' in profile
    assert f'(allow file-read* (subpath "{uv_py_root.resolve()}"))' in profile
    assert f'(allow file-write* (subpath "{cand_venv.resolve()}"))' not in profile
    assert f'(deny file-read* (subpath "{home.resolve()}"))' in profile
    assert f'(deny file-read* (subpath "{out_dir.resolve()}"))' in profile

    env = sanitize_env(
        spec,
        base_env={"PATH": f"{home / 'bin'}:/opt/homebrew/bin:/usr/bin:/bin", "HOME": str(home)},
        home_real=home,
    )
    path_parts = env["PATH"].split(os.pathsep)
    assert path_parts[0] == str(cand_venv.resolve() / "bin")
    assert str(home / "bin") not in path_parts
    assert env["MPLCONFIGDIR"] == str(tmp_dir.resolve() / "mpl")
    assert env["XDG_CONFIG_HOME"] == str(tmp_dir.resolve() / "xdg-config")

    # extra_ro_subpaths must reject overlapping deny_paths or broad roots
    bad_spec = SandboxSpec(
        stage="run",
        sandbox_parent=sb_parent,
        run_root=run_root,
        work_dir=work,
        work_writable=True,
        session_dir=sess,
        tmp_dir=tmp_dir,
        omp_bin="omp",
        deny_paths=(out_dir, repo_root),
        extra_ro_subpaths=(out_dir,),
    )
    with pytest.raises(ValueError, match="protected"):
        build_seatbelt_profile(bad_spec, home_real=home)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Seatbelt only")
def test_seatbelt_extra_ro_subpath_real_probe(tmp_path: Path):
    backend = SeatbeltSandbox()
    backend.check_available()

    sb_parent = (tmp_path / "sb-parent").resolve()
    project_root = (tmp_path / "project").resolve()
    project_root.mkdir(parents=True)
    ro_tool_dir = (tmp_path / "ro-tools").resolve()
    ro_tool_dir.mkdir(parents=True)
    (ro_tool_dir / "pkg.txt").write_text("installed-ok", encoding="utf-8")

    py3 = _sys_python3()
    with sandbox_workspace("run", sandbox_parent=sb_parent) as ws:
        probe = ws.run_root / "probe_ro.py"
        probe.write_text(
            """
import json, pathlib, sys
ro_file = pathlib.Path(sys.argv[1])
out = {"read": ro_file.read_text(encoding="utf-8")}
try:
    (ro_file.parent / "tamper.txt").write_text("nope", encoding="utf-8")
    out["write"] = "ALLOWED"
except PermissionError:
    out["write"] = "EPERM"
print(json.dumps(out))
""",
            encoding="utf-8",
        )
        spec = SandboxSpec(
            stage="run",
            sandbox_parent=sb_parent,
            run_root=ws.run_root,
            work_dir=ws.work_dir,
            work_writable=True,
            session_dir=ws.session_dir,
            tmp_dir=ws.tmp_dir,
            omp_bin=py3,
            deny_paths=(project_root,),
            extra_ro_subpaths=(ro_tool_dir,),
        )
        sb_cmd = backend.prepare_command([py3, str(probe), str(ro_tool_dir / "pkg.txt")], spec)
        proc = subprocess.run(
            sb_cmd.argv,
            cwd=str(sb_cmd.cwd),
            env=sb_cmd.env,
            capture_output=True,
            text=True,
            check=True,
        )
        res = json.loads(proc.stdout)
        assert res["read"] == "installed-ok"
        assert res["write"] == "EPERM"
```

- [ ] **Step 2: Run test to verify it fails**

Run:
```bash
uv run pytest tests/test_sandbox.py -v
```
Expected: FAIL (`ImportError: cannot import name 'resolve_venv_ro_subpaths' from 'fair_eval.sandbox'`).

- [ ] **Step 3: Implement `extra_ro_subpaths`, `prepend_path_dirs`, `extra_env`, and `resolve_venv_ro_subpaths` in `src/fair_eval/sandbox.py`**

Update `SandboxSpec` (around line 58):

```python
@dataclass(frozen=True)
class SandboxSpec:
    stage: Literal["run", "judge", "validate"]
    sandbox_parent: Path
    run_root: Path
    work_dir: Path
    work_writable: bool
    session_dir: Path
    tmp_dir: Path
    omp_bin: str
    deny_paths: tuple[Path, ...] = ()
    extra_read_paths: tuple[Path, ...] = ()
    extra_write_paths: tuple[Path, ...] = ()
    extra_ro_files: tuple[Path, ...] = ()
    extra_ro_subpaths: tuple[Path, ...] = ()
    prepend_path_dirs: tuple[Path, ...] = ()
    extra_env: tuple[tuple[str, str], ...] = ()
```

Add `resolve_venv_ro_subpaths` right below `validate_extra_paths`:

```python
def resolve_venv_ro_subpaths(
    venv_dir: Path,
    *,
    home_real: Path | None = None,
) -> tuple[Path, ...]:
    """Resolve read-only subpaths for an isolated Python venv and its managed interpreter root."""
    home = (home_real if home_real is not None else Path.home()).resolve()
    volumes = Path("/Volumes")
    broad_roots = (Path("/"), home, home.parent, volumes, volumes.resolve(), Path("/Users"))

    resolved_venv = Path(os.path.expanduser(str(venv_dir))).resolve()
    candidates: list[Path] = []

    def _add_if_safe(candidate: Path) -> None:
        res = candidate.resolve()
        if any(_is_within_or_equal(root, res) for root in broad_roots):
            raise ValueError(f"Managed venv subpath is too broad and forbidden: {res}")
        if res not in candidates:
            candidates.append(res)

    _add_if_safe(resolved_venv)
    for py_name in ("python3", "python"):
        py_link = resolved_venv / "bin" / py_name
        if py_link.exists() or py_link.is_symlink():
            py_real = py_link.resolve()
            if not _is_within_or_equal(py_real, resolved_venv):
                toolchain_root = py_real.parent.parent
                if toolchain_root.exists():
                    _add_if_safe(toolchain_root)
            break
    return tuple(candidates)
```

Update `sanitize_env` (around lines 278-304):

```python
    allow_read_resolved = [
        p.resolve() for p in (*spec.extra_read_paths, *spec.extra_ro_subpaths)
    ]

    raw_path = env.get("PATH", "")
    kept_parts: list[str] = []
    for entry in raw_path.split(os.pathsep):
        if not entry:
            continue
        entry_path = Path(entry)
        try:
            entry_res = entry_path.resolve()
        except OSError:
            continue
        if any(_is_within_or_equal(entry_res, deny_dir) for deny_dir in deny_dirs):
            continue
        if _is_within_or_equal(entry_res, home) and not any(
            _is_within_or_equal(entry_res, allowed) for allowed in allow_read_resolved
        ):
            continue
        kept_parts.append(entry)

    prepended = [str(p.resolve()) for p in spec.prepend_path_dirs]
    combined_parts = prepended + [p for p in kept_parts if p not in prepended]
    env["PATH"] = os.pathsep.join(combined_parts) if combined_parts else _SYSTEM_FALLBACK_PATH
    for key, val in spec.extra_env:
        env[key] = val
    return env
```

Update `build_seatbelt_profile` (around lines 376-393):

```python
    ro_subpaths: list[Path] = [run_root]
    omp_natives = (omp_root / "natives").resolve()
    if omp_natives.is_dir():
        ro_subpaths.append(omp_natives)

    broad_roots = (Path("/"), home, home.parent, volumes, volumes.resolve())
    resolved_deny = [d.resolve() for d in spec.deny_paths]
    for sub in spec.extra_ro_subpaths:
        sub_res = sub.resolve()
        if any(_is_within_or_equal(root, sub_res) for root in broad_roots):
            raise ValueError(f"Sandbox extra_ro_subpath is too broad and forbidden: {sub_res}")
        if _paths_overlap(sub_res, sb_parent):
            raise ValueError(f"Sandbox extra_ro_subpath overlaps sandbox parent: {sub_res}")
        for denied in resolved_deny:
            if _paths_overlap(sub_res, denied):
                raise ValueError(
                    f"Sandbox extra_ro_subpath {sub_res} overlaps protected path {denied}"
                )
        if sub_res not in ro_subpaths:
            ro_subpaths.append(sub_res)

    extra_ro_resolved = [p.resolve() for p in (*spec.extra_read_paths, *spec.extra_write_paths)]
    ancestors = _collect_ancestors([*ro_files, *ro_subpaths, *extra_ro_resolved])
```

- [ ] **Step 4: Run tests and ruff check**

Run:
```bash
uv run pytest tests/test_sandbox.py -v && uv run ruff check src tests
```
Expected: All sandbox tests pass (including Seatbelt real probe) and `ruff` passes cleanly.

- [ ] **Step 5: Commit**

```bash
git add src/fair_eval/sandbox.py tests/test_sandbox.py
git commit -m "feat: support controlled read-only subpaths and tool env in Seatbelt sandbox"
```

---

### Task 3: Unified `EvalAdapter` Protocol, Registry & `OmpHtmlAdapter`

**Files:**
- Create: `src/fair_eval/adapters/__init__.py`
- Create: `src/fair_eval/adapters/base.py`
- Create: `src/fair_eval/adapters/registry.py`
- Create: `src/fair_eval/adapters/omp_html.py`
- Modify: `tests/test_adapters_and_config.py`

**Interfaces:**
- Consumes: `BenchmarkConfig`, `EvalConfig`, `ModelSpec`, `SandboxConfig` (`fair_eval.config`); `SandboxBackend` (`fair_eval.sandbox`); `prepare_all` (`fair_eval.prepare`); `RunResult`, `run_matrix` (`fair_eval.omp_runner`); `VerifyResult`, `verify_matrix` (`fair_eval.verifier`); `JudgeResult`, `judge_matrix` (`fair_eval.judge`).
- Produces:
  - `TaskFilter(frozen=True)`: `subset: str | None = None`, `tasks: tuple[str, ...] | None = None`, `sectors: tuple[str, ...] | None = None`, `@property is_empty -> bool`
  - `PrepareSummary(BaseModel)`: `eval_slug: str`, `item_count: int`, `item_label: str = "reference(s)"`, `warnings: list[str] = Field(default_factory=list)`, `details: dict[str, Any] = Field(default_factory=dict)`
  - `AdapterContext(frozen=True)`: `config`, `output_dir`, `references_root`, `evals_dir=None`, `trial_id=None`, `omp_bin="omp"`, `concurrency=None`, `force=False`, `sandbox=None`, `sandbox_cfg=None`, `deny_paths=()`, `task_filter=TaskFilter()`
  - `EvalAdapter(Protocol)` with `kind: str`, `validate`, `prepare`, `run_matrix`, `verify_matrix`, `judge_matrix`
  - `register_adapter(adapter: EvalAdapter) -> None`, `get_adapter(kind: str) -> EvalAdapter`, `list_adapters() -> list[str]`
  - `OmpHtmlAdapter` and `check_playwright_chromium()`

- [ ] **Step 1: Append failing tests to `tests/test_adapters_and_config.py`**

Append to `tests/test_adapters_and_config.py`:

```python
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

    verify_res = await adapter.verify_matrix([cfg.models[0]], [ev], ctx)
    assert verify_res == []
    assert called["verify"] == (["m1"], ["demo"], tmp_path / "output", True)
```

- [ ] **Step 2: Run test to verify it fails**

Run:
```bash
uv run pytest tests/test_adapters_and_config.py -v
```
Expected: FAIL (`ModuleNotFoundError: No module named 'fair_eval.adapters'`).

- [ ] **Step 3: Create `src/fair_eval/adapters/base.py`, `omp_html.py`, `registry.py`, and `__init__.py`**

Create `src/fair_eval/adapters/base.py`:

```python
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field

from fair_eval.config import BenchmarkConfig, EvalConfig, ModelSpec, SandboxConfig
from fair_eval.judge import JudgeResult
from fair_eval.omp_runner import RunResult
from fair_eval.sandbox import SandboxBackend
from fair_eval.verifier import VerifyResult


@dataclass(frozen=True)
class TaskFilter:
    subset: str | None = None
    tasks: tuple[str, ...] | None = None
    sectors: tuple[str, ...] | None = None

    @property
    def is_empty(self) -> bool:
        return self.subset is None and not self.tasks and not self.sectors


class PrepareSummary(BaseModel):
    eval_slug: str
    item_count: int
    item_label: str = "reference(s)"
    warnings: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


@dataclass(frozen=True)
class AdapterContext:
    config: BenchmarkConfig
    output_dir: Path
    references_root: Path
    evals_dir: Path | None = None
    trial_id: str | None = None
    omp_bin: str = "omp"
    concurrency: int | None = None
    force: bool = False
    sandbox: SandboxBackend | None = None
    sandbox_cfg: SandboxConfig | None = None
    deny_paths: tuple[Path, ...] = ()
    task_filter: TaskFilter = field(default_factory=TaskFilter)


class EvalAdapter(Protocol):
    kind: str

    def validate(self, eval_cfg: EvalConfig, ctx: AdapterContext) -> list[str]: ...

    async def prepare(self, eval_cfg: EvalConfig, ctx: AdapterContext) -> PrepareSummary: ...

    async def run_matrix(
        self,
        eval_cfg_list: list[EvalConfig],
        models: list[ModelSpec],
        ctx: AdapterContext,
    ) -> list[tuple[RunResult, bool]]: ...

    async def verify_matrix(
        self,
        eval_cfg_list: list[EvalConfig],
        models: list[ModelSpec],
        ctx: AdapterContext,
    ) -> list[tuple[str, str, VerifyResult, bool]]: ...

    async def judge_matrix(
        self,
        eval_cfg_list: list[EvalConfig],
        models: list[ModelSpec],
        ctx: AdapterContext,
    ) -> list[tuple[str, str, JudgeResult, bool]]: ...
```

Create `src/fair_eval/adapters/omp_html.py`:

```python
from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from playwright.sync_api import sync_playwright

from fair_eval.adapters.base import AdapterContext, PrepareSummary
from fair_eval.config import EvalConfig, ModelSpec
from fair_eval.judge import JudgeResult, judge_matrix
from fair_eval.omp_runner import RunResult, run_matrix
from fair_eval.prepare import prepare_all
from fair_eval.verifier import VerifyResult, verify_matrix

_Fn = TypeVar("_Fn", bound=Callable[..., object])


def check_playwright_chromium() -> None:
    """Verify that Playwright's Chromium binary is installed on disk."""
    with sync_playwright() as pw:
        raw_path = pw.chromium.executable_path
        if not raw_path or not Path(raw_path).exists():
            raise RuntimeError(
                "Playwright Chromium binary not found. Run: uv run playwright install chromium"
            )


def _resolve_cli_hook(attr_name: str, default_fn: _Fn) -> _Fn:
    """Honor monkeypatches applied to fair_eval.cli.<attr_name> in existing tests."""
    cli_mod = sys.modules.get("fair_eval.cli")
    if cli_mod is not None and hasattr(cli_mod, attr_name):
        return getattr(cli_mod, attr_name)
    return default_fn


class OmpHtmlAdapter:
    """Adapter for single-task HTML evaluations using Playwright verification."""

    kind: str = "omp_html"

    def validate(self, eval_cfg: EvalConfig, ctx: AdapterContext) -> list[str]:
        hook = _resolve_cli_hook("check_playwright_chromium", check_playwright_chromium)
        hook()
        return []

    async def prepare(self, eval_cfg: EvalConfig, ctx: AdapterContext) -> PrepareSummary:
        hook = _resolve_cli_hook("prepare_all", prepare_all)
        res = await hook([eval_cfg], ctx.references_root, force=ctx.force)
        metas = res.get(eval_cfg.slug, [])
        warnings = [m.warning for m in metas if m.warning]
        return PrepareSummary(
            eval_slug=eval_cfg.slug,
            item_count=len(metas),
            item_label="reference(s)",
            warnings=warnings,
        )

    async def run_matrix(
        self,
        eval_cfg_list: list[EvalConfig],
        models: list[ModelSpec],
        ctx: AdapterContext,
    ) -> list[tuple[RunResult, bool]]:
        return await run_matrix(
            config=ctx.config,
            models=models,
            evals=eval_cfg_list,
            output_dir=ctx.output_dir,
            concurrency=ctx.concurrency,
            omp_bin=ctx.omp_bin,
            force=ctx.force,
            trial_id=ctx.trial_id,
            sandbox=ctx.sandbox,
            sandbox_cfg=ctx.sandbox_cfg,
            deny_paths=ctx.deny_paths,
        )

    async def verify_matrix(
        self,
        eval_cfg_list: list[EvalConfig],
        models: list[ModelSpec],
        ctx: AdapterContext,
    ) -> list[tuple[str, str, VerifyResult, bool]]:
        hook = _resolve_cli_hook("verify_matrix", verify_matrix)
        return await hook(models, eval_cfg_list, ctx.output_dir, force=ctx.force)

    async def judge_matrix(
        self,
        eval_cfg_list: list[EvalConfig],
        models: list[ModelSpec],
        ctx: AdapterContext,
    ) -> list[tuple[str, str, JudgeResult, bool]]:
        return await judge_matrix(
            config=ctx.config,
            models=models,
            evals=eval_cfg_list,
            output_dir=ctx.output_dir,
            omp_bin=ctx.omp_bin,
            force=ctx.force,
            references_root=ctx.references_root,
            concurrency=ctx.concurrency,
            sandbox=ctx.sandbox,
            sandbox_cfg=ctx.sandbox_cfg,
            deny_paths=ctx.deny_paths,
        )
```

Create `src/fair_eval/adapters/registry.py`:

```python
from __future__ import annotations

from fair_eval.adapters.base import EvalAdapter
from fair_eval.adapters.omp_html import OmpHtmlAdapter

_ADAPTERS: dict[str, EvalAdapter] = {}


def register_adapter(adapter: EvalAdapter) -> None:
    """Register an EvalAdapter instance by its `kind` identifier."""
    _ADAPTERS[adapter.kind] = adapter


def get_adapter(kind: str) -> EvalAdapter:
    """Return the registered EvalAdapter for `kind` or raise ValueError."""
    if kind not in _ADAPTERS:
        available = ", ".join(sorted(_ADAPTERS)) or "(none)"
        raise ValueError(f"Unknown eval adapter kind {kind!r}; available: {available}")
    return _ADAPTERS[kind]


def list_adapters() -> list[str]:
    """Return sorted registered adapter kinds."""
    return sorted(_ADAPTERS)


register_adapter(OmpHtmlAdapter())
```

Create `src/fair_eval/adapters/__init__.py`:

```python
from fair_eval.adapters.base import (
    AdapterContext,
    EvalAdapter,
    PrepareSummary,
    TaskFilter,
)
from fair_eval.adapters.registry import get_adapter, list_adapters, register_adapter

__all__ = [
    "AdapterContext",
    "EvalAdapter",
    "PrepareSummary",
    "TaskFilter",
    "get_adapter",
    "list_adapters",
    "register_adapter",
]
```

- [ ] **Step 4: Run tests and ruff check**

Run:
```bash
uv run pytest tests/test_adapters_and_config.py -v && uv run ruff check src tests
```
Expected: All tests pass and `ruff` reports zero issues.

- [ ] **Step 5: Commit**

```bash
git add src/fair_eval/adapters/__init__.py src/fair_eval/adapters/base.py src/fair_eval/adapters/omp_html.py src/fair_eval/adapters/registry.py tests/test_adapters_and_config.py
git commit -m "feat: add EvalAdapter protocol, registry, and OmpHtmlAdapter"
```

---

### Task 4: Multi-Format Document Inspector & Visual Renderer (`src/fair_eval/doc_inspect.py`)

**Files:**
- Create: `src/fair_eval/doc_inspect.py`
- Create: `tests/test_doc_inspect.py`

**Interfaces:**
- Consumes: `atomic_write_text`, `ensure_within_dir`, `iter_safe_pair_files` (`fair_eval.io_utils`); `start_isolated_http_server` (`fair_eval.verifier`).
- Produces:
  - Constants: `MAX_EXTRACTED_CHARS = 40_000`, `EXCEL_ERROR_TOKENS`, `OFFICE_RENDER_EXTS`, `TEXT_EXTS`, `IMAGE_EXTS`, `SOFFICE_TIMEOUT_SEC = 60.0`
  - Models: `RenderImageMeta`, `FileInspectResult`, `TaskVerifyResult`
  - Functions: `find_soffice_bin()`, `select_page_indices()`, `discover_deliverables()`, `convert_office_to_pdf()`, `recalculate_xlsx_cached_values()`, `render_pdf_to_pngs()`, `inspect_file()`, `inspect_directory()`

- [ ] **Step 1: Write the failing tests in `tests/test_doc_inspect.py`**

Create `tests/test_doc_inspect.py`:

```python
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
    buf = io.BytesIO(b"%PDF-1.4\n")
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
```

- [ ] **Step 2: Run test to verify it fails**

Run:
```bash
uv run pytest tests/test_doc_inspect.py -v
```
Expected: FAIL (`ModuleNotFoundError: No module named 'fair_eval.doc_inspect'`).

- [ ] **Step 3: Implement `src/fair_eval/doc_inspect.py`**

Create `src/fair_eval/doc_inspect.py`:

```python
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
                    out_png = renders_dir / png_name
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
        title_txt = ""
        if slide.shapes.title and slide.shapes.title.has_text_frame:
            title_txt = slide.shapes.title.text_frame.text.strip()
        lines.append(f"## Slide {idx}" + (f": {title_txt}" if title_txt else ""))
        for shape in slide.shapes:
            if shape == slide.shapes.title:
                continue
            if getattr(shape, "has_text_frame", False) and shape.has_text_frame:
                txt = shape.text_frame.text.strip()
                if txt:
                    lines.append(txt)
            if getattr(shape, "has_table", False) and shape.has_table:
                for row in shape.table.rows:
                    cells = [_format_cell(c.text) for c in row.cells]
                    lines.append("| " + " | ".join(cells) + " |")
        if slide.has_notes_slide:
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
                        out_png = renders_dir / png_name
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
                    out_png = renders_dir / png_name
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
            extracted_text = f"# Text File: `{rel_posix}` ({line_count} lines)\n\n```\n{raw_txt}\n```"
        else:
            extracted_text = f"# Binary / Other File: `{rel_posix}` ({size_bytes} bytes, ext={ext or 'none'})"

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
    except Exception as exc:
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
```

- [ ] **Step 4: Run tests and ruff check**

Run:
```bash
uv run pytest tests/test_doc_inspect.py -v && uv run ruff check src tests
```
Expected: All `test_doc_inspect.py` tests pass and `ruff` reports zero issues.

- [ ] **Step 5: Commit**

```bash
git add src/fair_eval/doc_inspect.py tests/test_doc_inspect.py
git commit -m "feat: add multi-format document inspector and soffice/pypdfium2 renderer"
```

---

### Task 5: Schema Extensions (`RunResult`, `VerifyResult`, `JudgeResult`) & `GdpvalAdapter` Part 1 (Manifest, Task Selection, `prepare`, `run_matrix`)

**Files:**
- Modify: `src/fair_eval/omp_runner.py:58-77`
- Modify: `src/fair_eval/verifier.py:39-51`
- Modify: `src/fair_eval/judge.py:49-100,352-396`
- Create: `src/fair_eval/adapters/gdpval.py`
- Create: `tests/test_gdpval_adapter.py`

**Interfaces:**
- Consumes: `EvalConfig`, `GdpvalConfig`, `ModelSpec`, `BenchmarkConfig`, `_validate_slug`, `effective_max_time`, `effective_max_cost`, `effective_thinking` (`fair_eval.config`); `AdapterContext`, `PrepareSummary`, `TaskFilter` (`fair_eval.adapters.base`); `SandboxSpec`, `resolve_sandbox_backend`, `resolve_venv_ro_subpaths`, `sandbox_workspace`, `validate_extra_paths`, `format_eperm_hint` (`fair_eval.sandbox`); `inspect_directory`, `inspect_file`, `find_soffice_bin` (`fair_eval.doc_inspect`); `RunResult`, `RunUsage`, `get_omp_version`, `parse_omp_events`, `_terminate_process_group`, `_signal_process_group` (`fair_eval.omp_runner`).
- Produces:
  - `RunResult.task_id: str | None = None`, `RunResult.suite_run: dict[str, Any] | None = None`
  - `VerifyResult.suite_verify: dict[str, Any] | None = None`
  - `GdpvalCriterionVerdict(BaseModel)`, `SingleJudgeResult.{criteria, rubric_hash, include_gold_deliverables}`, `JudgeResult.suite_summary`, `_find_candidate_dict(..., list_key="scores")`, `extract_judge_payload(..., list_key="scores")`
  - `GdpvalRubricItem`, `GdpvalTask`, `GdpvalManifest`, `CANDIDATE_VENV_PACKAGES`
  - `parse_rubric_json(raw: str | list[dict[str, Any]]) -> tuple[list[GdpvalRubricItem], str]`
  - `load_or_build_manifest(eval_cfg: EvalConfig, references_root: Path, *, force: bool = False, download_fn: Callable[..., str] | None = None) -> GdpvalManifest`
  - `resolve_selected_tasks(manifest: GdpvalManifest, eval_cfg: EvalConfig, task_filter: TaskFilter, *, evals_dir: Path | None = None) -> tuple[str, list[GdpvalTask]]`
  - `ensure_candidate_venv(venv_dir: Path, *, force: bool = False) -> Path`
  - `stage_gdpval_reference_files(task: GdpvalTask, snapshot_root: Path, work_dir: Path) -> tuple[list[str], dict[str, str]]`
  - `build_gdpval_candidate_prompt(task: GdpvalTask, staged_ref_names: list[str], *, soffice_bin: str | None = None) -> str`
  - `aggregate_suite_run(...) -> RunResult`
  - `GdpvalAdapter` (`kind = "gdpval"`, `validate`, `prepare`, `run_matrix`)

- [ ] **Step 1: Extend result schemas in `omp_runner.py`, `verifier.py`, and `judge.py`**

In `src/fair_eval/omp_runner.py`, add two optional fields at the end of `RunResult`:

```python
    error: str | None = None
    sandbox_backend: str | None = None
    task_id: str | None = None
    suite_run: dict[str, Any] | None = None
```

In `src/fair_eval/verifier.py`, add one optional field at the end of `VerifyResult`:

```python
    summary_errors: list[str]
    pages: list[PageVerifyResult]
    suite_verify: dict[str, Any] | None = None
```

In `src/fair_eval/judge.py`, add `GdpvalCriterionVerdict` and extend `SingleJudgeResult`, `JudgeResult`, `_find_candidate_dict`, and `extract_judge_payload`:

```python
class GdpvalCriterionVerdict(BaseModel):
    item_id: str
    score_weight: float
    met: bool
    evidence: str


class SingleJudgeResult(BaseModel):
    schema_version: int = 1
    judge_slug: str
    judge_model: str
    judge_thinking: str | None = None
    candidate_id: str
    judged_at: str
    judge_cost_usd: float | None = None
    scores: list[CriterionScore]
    criteria: list[GdpvalCriterionVerdict] | None = None
    weighted_total: float | None = None
    strengths: list[str]
    weaknesses: list[str]
    overall_comment: str
    error: str | None = None
    sandbox_backend: str | None = None
    rubric_hash: str | None = None
    include_gold_deliverables: bool | None = None
```

And on `JudgeResult`:

```python
    error: str | None = None
    sandbox_backend: str | None = None
    suite_summary: dict[str, Any] | None = None
```

And update `_find_candidate_dict` + `extract_judge_payload`:

```python
def _find_candidate_dict(node: Any, list_key: str = "scores") -> dict[str, Any] | None:
    if isinstance(node, dict):
        if list_key in node and isinstance(node[list_key], list) and "candidate_id" in node:
            return node
        for v in node.values():
            found = _find_candidate_dict(v, list_key=list_key)
            if found is not None:
                return found
    elif isinstance(node, list):
        for item in node:
            found = _find_candidate_dict(item, list_key=list_key)
            if found is not None:
                return found
    elif isinstance(node, str) and list_key in node and "candidate_id" in node:
        candidate_text = _strip_json_fence(node)
        if candidate_text.startswith("{"):
            try:
                parsed = json.loads(candidate_text)
            except json.JSONDecodeError:
                return None
            return _find_candidate_dict(parsed, list_key=list_key)
    return None


def extract_judge_payload(
    events_text: str, raw_stdout: str, *, list_key: str = "scores"
) -> dict[str, Any]:
    """Extract structured judge JSON from omp JSONL events (yield tool or assistant JSON)."""
    for raw_line in reversed(events_text.splitlines()):
        line = raw_line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        found = _find_candidate_dict(ev, list_key=list_key)
        if found is not None:
            return found
    stripped = _strip_json_fence(raw_stdout)
    if stripped.startswith("{"):
        parsed = json.loads(stripped)
        found = _find_candidate_dict(parsed, list_key=list_key)
        if found is not None:
            return found
    raise ValueError("Unable to extract structured judge JSON payload from omp output")
```

- [ ] **Step 2: Write the failing tests in `tests/test_gdpval_adapter.py` (Part 1)**

Create `tests/test_gdpval_adapter.py`:

```python
from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import openpyxl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fair_eval.adapters.base import AdapterContext, TaskFilter
from fair_eval.config import BenchmarkConfig, EvalConfig, GdpvalConfig, JudgeConfig, ModelSpec


def _create_mock_hf_snapshot(snapshot_dir: Path) -> Path:
    data_dir = snapshot_dir / "data"
    ref_dir = snapshot_dir / "reference_files" / "t1"
    ref_dup_dir = snapshot_dir / "reference_files" / "t1_extra"
    gold_dir = snapshot_dir / "deliverable_files"
    for d in (data_dir, ref_dir, ref_dup_dir, gold_dir):
        d.mkdir(parents=True, exist_ok=True)

    wb_ref = openpyxl.Workbook()
    ws_ref = wb_ref.active
    ws_ref["A1"] = "Quarter"
    ws_ref["B1"] = "Revenue"
    ws_ref["A2"] = "Q1"
    ws_ref["B2"] = 1200
    wb_ref.save(ref_dir / "input.xlsx")

    (ref_dup_dir / "input.xlsx").write_text("secondary input copy", encoding="utf-8")

    wb_gold = openpyxl.Workbook()
    ws_gold = wb_gold.active
    ws_gold["A1"] = "Total"
    ws_gold["A2"] = 1200
    wb_gold.save(gold_dir / "gold_t1.xlsx")

    (gold_dir / "gold_t2.txt").write_text("Gold summary for task 2", encoding="utf-8")

    rows = [
        {
            "task_id": "task-fin-001",
            "sector": "Finance and Insurance",
            "occupation": "Financial Analysts",
            "prompt": "Analyze Q1 revenue from the attached spreadsheet and save deliverables/report.xlsx.",
            "reference_files": [
                "reference_files/t1/input.xlsx",
                "reference_files/t1_extra/input.xlsx",
            ],
            "deliverable_files": ["deliverable_files/gold_t1.xlsx"],
            "rubric_pretty": "[+2] Contains Q1 revenue\n[-1] Uses wrong currency",
            "rubric_json": json.dumps(
                [
                    {
                        "rubric_item_id": "r-fin-1",
                        "score": 2,
                        "criterion": "Contains Q1 revenue 1200",
                    },
                    {
                        "rubric_item_id": "r-fin-2",
                        "score": -1,
                        "criterion": "Uses wrong currency",
                    },
                ]
            ),
        },
        {
            "task_id": "task-mfg-002",
            "sector": "Manufacturing",
            "occupation": "Operations Managers",
            "prompt": "Write an executive memo into deliverables/memo.txt.",
            "reference_files": [],
            "deliverable_files": ["deliverable_files/gold_t2.txt"],
            "rubric_pretty": "[+3] Clear memo",
            "rubric_json": json.dumps(
                [
                    {
                        "rubric_item_id": "r-mfg-1",
                        "score": 3,
                        "criterion": "Clear executive memo",
                    }
                ]
            ),
        },
    ]
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, data_dir / "train-00000-of-00001.parquet")
    return snapshot_dir


def test_parse_rubric_json_and_validation():
    from fair_eval.adapters.gdpval import parse_rubric_json

    items, r_hash = parse_rubric_json(
        json.dumps(
            [
                {"rubric_item_id": "a", "score": 3, "criterion": "Good"},
                {"score": -1, "criterion": "Bad"},
            ]
        )
    )
    assert [i.item_id for i in items] == ["a", "item-02"]
    assert [i.score for i in items] == [3.0, -1.0]
    assert len(r_hash) == 64

    with pytest.raises(ValueError, match="max_positive_points"):
        parse_rubric_json(json.dumps([{"rubric_item_id": "neg", "score": -2, "criterion": "Only neg"}]))

    with pytest.raises(ValueError, match="Duplicate"):
        parse_rubric_json(
            json.dumps(
                [
                    {"rubric_item_id": "dup", "score": 1, "criterion": "1"},
                    {"rubric_item_id": "dup", "score": 2, "criterion": "2"},
                ]
            )
        )


def test_manifest_build_cache_and_task_selection_priority(tmp_path: Path):
    from fair_eval.adapters.gdpval import load_or_build_manifest, resolve_selected_tasks

    snap_dir = _create_mock_hf_snapshot(tmp_path / "hf-snap")
    evals_dir = tmp_path / "evals" / "gdpval"
    (evals_dir / "subsets").mkdir(parents=True)
    (evals_dir / "subsets" / "smoke-1.yaml").write_text(
        """
name: "smoke-1"
dataset_repo: "openai/gdpval"
task_ids:
  - "task-mfg-002"
""",
        encoding="utf-8",
    )
    eval_cfg = EvalConfig(
        kind="gdpval",
        slug="gdpval",
        title="GDPval",
        tools=["read", "write", "bash"],
        gdpval=GdpvalConfig(default_subset="smoke-1"),
        eval_dir=evals_dir,
    )
    ref_root = tmp_path / "output"
    calls = 0

    def _mock_download(**kwargs):
        nonlocal calls
        calls += 1
        return str(snap_dir)

    m1 = load_or_build_manifest(eval_cfg, ref_root, download_fn=_mock_download)
    assert calls == 1
    assert len(m1.tasks) == 2
    assert (ref_root / "_datasets" / "gdpval" / "manifest.json").exists()

    # Cache hit skips download_fn
    m2 = load_or_build_manifest(eval_cfg, ref_root, download_fn=_mock_download)
    assert calls == 1
    assert m2.tasks[0].task_id == m1.tasks[0].task_id

    # Force rebuild calls download_fn again
    load_or_build_manifest(eval_cfg, ref_root, force=True, download_fn=_mock_download)
    assert calls == 2

    # Priority: default_subset < --subset < --sectors < --tasks
    lbl, sel = resolve_selected_tasks(m1, eval_cfg, TaskFilter(), evals_dir=evals_dir)
    assert lbl == "smoke-1"
    assert [t.task_id for t in sel] == ["task-mfg-002"]

    lbl, sel = resolve_selected_tasks(m1, eval_cfg, TaskFilter(subset="full"), evals_dir=evals_dir)
    assert lbl == "full"
    assert [t.task_id for t in sel] == ["task-fin-001", "task-mfg-002"]

    lbl, sel = resolve_selected_tasks(
        m1,
        eval_cfg,
        TaskFilter(subset="smoke-1", sectors=("finance and insurance",)),
        evals_dir=evals_dir,
    )
    assert [t.task_id for t in sel] == ["task-fin-001"]

    lbl, sel = resolve_selected_tasks(
        m1,
        eval_cfg,
        TaskFilter(subset="full", sectors=("Manufacturing",), tasks=("task-fin-001",)),
        evals_dir=evals_dir,
    )
    assert [t.task_id for t in sel] == ["task-fin-001"]

    with pytest.raises(ValueError, match="Unknown task_id"):
        resolve_selected_tasks(m1, eval_cfg, TaskFilter(tasks=("missing-id",)), evals_dir=evals_dir)

    with pytest.raises(ValueError, match="Finance and Insurance"):
        resolve_selected_tasks(m1, eval_cfg, TaskFilter(sectors=("Aerospace",)), evals_dir=evals_dir)


def test_stage_reference_files_physical_copy_and_collision_prefix(tmp_path: Path):
    from fair_eval.adapters.gdpval import (
        load_or_build_manifest,
        stage_gdpval_reference_files,
    )

    snap_dir = _create_mock_hf_snapshot(tmp_path / "hf-snap")
    eval_cfg = EvalConfig(kind="gdpval", slug="gdpval", title="GDPval", tools=["read"])
    manifest = load_or_build_manifest(
        eval_cfg, tmp_path / "out", download_fn=lambda **_: str(snap_dir)
    )
    fin_task = next(t for t in manifest.tasks if t.task_id == "task-fin-001")

    work_dir = tmp_path / "work"
    work_dir.mkdir()
    staged_names, hashes = stage_gdpval_reference_files(fin_task, snap_dir, work_dir)
    assert staged_names == ["01_input.xlsx", "02_input.xlsx"]
    assert (work_dir / "deliverables").is_dir()
    for name in staged_names:
        p = work_dir / "reference_files" / name
        assert p.is_file() and not p.is_symlink()
        assert f"reference_files/{name}" in hashes


async def test_gdpval_run_matrix_excludes_unmodified_refs_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from fair_eval.adapters.gdpval import GdpvalAdapter

    snap_dir = _create_mock_hf_snapshot(tmp_path / "hf-snap")
    evals_dir = tmp_path / "evals" / "gdpval"
    evals_dir.mkdir(parents=True)
    eval_cfg = EvalConfig(
        kind="gdpval",
        slug="gdpval",
        title="GDPval",
        tools=["read", "write", "bash"],
        gdpval=GdpvalConfig(
            default_subset="full",
            include_gold_deliverables=True,
            candidate_venv_dir=str(tmp_path / "cand-venv"),
        ),
        eval_dir=evals_dir,
    )
    cfg = BenchmarkConfig(
        judge=JudgeConfig(model="mock/judge"),
        models=[ModelSpec(slug="m1", model="mock/m1")],
    )

    # Create a minimal fake candidate-venv so prepare skips real uv pip downloads
    venv_dir = tmp_path / "cand-venv"
    (venv_dir / "bin").mkdir(parents=True)
    (venv_dir / "bin" / "python3").write_text("#!/bin/sh\n", encoding="utf-8")
    (venv_dir / ".fair-eval-venv.json").write_text(
        json.dumps(
            {
                "packages": [
                    "openpyxl",
                    "python-docx",
                    "python-pptx",
                    "pypdf",
                    "reportlab",
                    "pandas",
                    "matplotlib",
                    "pillow",
                ]
            }
        ),
        encoding="utf-8",
    )

    # Mock omp executable: fails task-mfg-002 on first call, succeeds on second call
    state_file = tmp_path / "omp_state.txt"
    mock_omp = tmp_path / "omp"
    mock_omp.write_text(
        f"""#!/usr/bin/env python3
import json, pathlib, sys
args = sys.argv[1:]
if args[:1] == ["--version"]:
    print("omp/test-1.0")
    sys.exit(0)
cwd = pathlib.Path(next(a.split("=", 1)[1] for a in args if a.startswith("--cwd=")))
sess = pathlib.Path(next(a.split("=", 1)[1] for a in args if a.startswith("--session-dir=")))
sess.mkdir(parents=True, exist_ok=True)
(sess / "s.jsonl").write_text("{{}}\\n", encoding="utf-8")
prompt = args[-1]
if "task-fin-001" in prompt:
    # Verify reference files are physical and readable
    ref = cwd / "reference_files" / "01_input.xlsx"
    assert ref.exists() and not ref.is_symlink()
    (cwd / "deliverables" / "report.txt").write_text("Q1 revenue 1200", encoding="utf-8")
    print(json.dumps({{"type": "result", "cost_usd": 0.12, "usage": {{"total_tokens": 100}}}}))
    sys.exit(0)
state = pathlib.Path({str(state_file)!r})
if not state.exists():
    state.write_text("ran_once", encoding="utf-8")
    print("boom on task 2", file=sys.stderr)
    sys.exit(1)
(cwd / "deliverables" / "memo.txt").write_text("Executive memo", encoding="utf-8")
print(json.dumps({{"type": "result", "cost_usd": 0.08, "usage": {{"total_tokens": 80}}}}))
sys.exit(0)
""",
        encoding="utf-8",
    )
    mock_omp.chmod(mock_omp.stat().st_mode | stat.S_IEXEC)

    monkeypatch.setattr(
        "fair_eval.adapters.gdpval._snapshot_download",
        lambda **kwargs: str(snap_dir),
    )

    adapter = GdpvalAdapter()
    ref_root = tmp_path / "output"
    trial_dir = ref_root / "001"
    trial_dir.mkdir(parents=True)

    prep_ctx = AdapterContext(
        config=cfg,
        output_dir=ref_root,
        references_root=ref_root,
        evals_dir=tmp_path / "evals",
    )
    prep = await adapter.prepare(eval_cfg, prep_ctx)
    assert prep.item_count == 2
    assert (ref_root / "_references" / "gdpval" / "task-fin-001" / "gold" / "meta.json").exists()
    assert (
        ref_root / "_references" / "gdpval" / "task-fin-001" / "inputs"
    ).is_dir()

    from fair_eval.sandbox import NoopSandbox

    run_ctx = AdapterContext(
        config=cfg,
        output_dir=trial_dir,
        references_root=ref_root,
        evals_dir=tmp_path / "evals",
        trial_id="001",
        omp_bin=str(mock_omp),
        concurrency=2,
        sandbox=NoopSandbox(),
    )
    res1 = await adapter.run_matrix([eval_cfg], cfg.models, run_ctx)
    assert len(res1) == 1
    suite_run_1, skipped_1 = res1[0]
    assert skipped_1 is False
    assert suite_run_1.status == "error"
    assert suite_run_1.suite_run["ok_count"] == 1
    assert suite_run_1.suite_run["error_count"] == 1

    # Unmodified reference_files must NOT be copied to tasks/task-fin-001/
    t1_dir = trial_dir / "m1" / "gdpval" / "tasks" / "task-fin-001"
    assert (t1_dir / "deliverables" / "report.txt").exists()
    assert not (t1_dir / "reference_files").exists()

    # Re-run resumes task-fin-001 (cached ok) and fixes task-mfg-002
    res2 = await adapter.run_matrix([eval_cfg], cfg.models, run_ctx)
    suite_run_2, _ = res2[0]
    assert suite_run_2.status == "ok"
    assert suite_run_2.suite_run["ok_count"] == 2
    assert suite_run_2.suite_run["error_count"] == 0
    assert suite_run_2.cost_usd == pytest.approx(0.20)
    assert os.path.exists(trial_dir / "m1" / "gdpval" / ".fair-eval" / "run.json")
```

- [ ] **Step 3: Run test to verify it fails**

Run:
```bash
uv run pytest tests/test_gdpval_adapter.py -v
```
Expected: FAIL (`ModuleNotFoundError: No module named 'fair_eval.adapters.gdpval'`).

- [ ] **Step 4: Implement Part 1 of `src/fair_eval/adapters/gdpval.py`**

Create `src/fair_eval/adapters/gdpval.py`:

```python
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import shutil
import signal
import subprocess
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pyarrow.parquet as pq
import yaml
from huggingface_hub import snapshot_download
from pydantic import BaseModel, Field, ValidationError

from fair_eval.adapters.base import AdapterContext, PrepareSummary, TaskFilter
from fair_eval.config import (
    BenchmarkConfig,
    EvalConfig,
    GdpvalConfig,
    ModelSpec,
    _validate_slug,
    effective_max_cost,
    effective_max_time,
    effective_thinking,
)
from fair_eval.doc_inspect import (
    TaskVerifyResult,
    find_soffice_bin,
    inspect_directory,
    inspect_file,
)
from fair_eval.io_utils import (
    atomic_write_json,
    atomic_write_text,
    ensure_within_dir,
    iter_safe_pair_files,
    parse_duration_seconds,
)
from fair_eval.judge import JudgeResult
from fair_eval.omp_runner import (
    RunResult,
    RunUsage,
    _signal_process_group,
    _terminate_process_group,
    get_omp_version,
    parse_omp_events,
    validate_omp_models,
)
from fair_eval.sandbox import (
    SandboxSpec,
    format_eperm_hint,
    resolve_sandbox_backend,
    resolve_venv_ro_subpaths,
    sandbox_workspace,
    validate_extra_paths,
)
from fair_eval.verifier import VerifyResult

logger = logging.getLogger(__name__)

CANDIDATE_VENV_PACKAGES: tuple[str, ...] = (
    "openpyxl",
    "python-docx",
    "python-pptx",
    "pypdf",
    "reportlab",
    "pandas",
    "matplotlib",
    "pillow",
)


class GdpvalRubricItem(BaseModel):
    item_id: str
    score: float
    criterion: str


class GdpvalTask(BaseModel):
    task_id: str
    sector: str
    occupation: str
    prompt: str
    reference_files: list[str] = Field(default_factory=list)
    deliverable_files: list[str] = Field(default_factory=list)
    rubric_items: list[GdpvalRubricItem]
    rubric_pretty: str = ""
    rubric_hash: str


class GdpvalManifest(BaseModel):
    schema_version: int = 1
    dataset_repo: str
    revision: str
    commit_sha: str
    snapshot_dir: str
    tasks: list[GdpvalTask]


class GoldRefMeta(BaseModel):
    task_id: str
    commit_sha: str
    max_rendered_pages_per_file: int
    extracted_files: list[str] = Field(default_factory=list)
    render_files: list[str] = Field(default_factory=list)


def _now_iso() -> str:
    return datetime.now(UTC).astimezone().isoformat()


def _snapshot_download(**kwargs: Any) -> str:
    return snapshot_download(**kwargs)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_rubric_json(raw: str | list[dict[str, Any]]) -> tuple[list[GdpvalRubricItem], str]:
    """Parse `rubric_json` into normalized GdpvalRubricItem entries and a deterministic hash."""
    parsed = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(parsed, list) or not parsed:
        raise ValueError("rubric_json must be a non-empty list")

    items: list[GdpvalRubricItem] = []
    seen: set[str] = set()
    for idx, entry in enumerate(parsed, start=1):
        if not isinstance(entry, dict):
            raise ValueError(f"Rubric item #{idx} is not an object")
        raw_id = str(entry.get("rubric_item_id") or "").strip()
        item_id = raw_id if raw_id else f"item-{idx:02d}"
        if item_id in seen:
            raise ValueError(f"Duplicate rubric_item_id: {item_id!r}")
        seen.add(item_id)
        score = float(entry["score"])
        criterion = str(entry.get("criterion") or "").strip()
        if not criterion:
            raise ValueError(f"Empty criterion text for rubric item {item_id!r}")
        items.append(GdpvalRubricItem(item_id=item_id, score=score, criterion=criterion))

    max_positive_points = sum(item.score for item in items if item.score > 0)
    if max_positive_points <= 0:
        raise ValueError(f"rubric max_positive_points must be > 0, got {max_positive_points}")

    canonical = json.dumps(
        [item.model_dump() for item in items],
        ensure_ascii=False,
        sort_keys=True,
    )
    rubric_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return items, rubric_hash


def _extract_commit_sha(snapshot_root: Path) -> str:
    resolved = snapshot_root.resolve()
    if resolved.parent.name == "snapshots" and resolved.name:
        return resolved.name
    return hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:16]


def load_or_build_manifest(
    eval_cfg: EvalConfig,
    references_root: Path,
    *,
    force: bool = False,
    download_fn: Callable[..., str] | None = None,
) -> GdpvalManifest:
    """Load cached GDPval manifest or build it from Hugging Face parquet snapshot."""
    gdp_cfg = eval_cfg.gdpval or GdpvalConfig()
    dataset_dir = ensure_within_dir(references_root / "_datasets" / eval_cfg.slug, references_root)
    manifest_path = dataset_dir / "manifest.json"

    if not force and manifest_path.exists():
        try:
            cached = GdpvalManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
            if (
                cached.dataset_repo == gdp_cfg.dataset_repo
                and cached.revision == gdp_cfg.revision
                and Path(cached.snapshot_dir).is_dir()
            ):
                return cached
        except (OSError, UnicodeDecodeError, ValidationError) as exc:
            logger.warning("Ignoring invalid cached manifest %s: %s", manifest_path, exc)

    dl = download_fn if download_fn is not None else _snapshot_download
    snap_str = dl(
        repo_id=gdp_cfg.dataset_repo,
        repo_type="dataset",
        revision=gdp_cfg.revision,
    )
    snapshot_root = Path(snap_str).resolve()
    parquet_files = sorted(snapshot_root.rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found under HF snapshot {snapshot_root}")

    tasks: list[GdpvalTask] = []
    seen_ids: set[str] = set()
    for pq_path in parquet_files:
        table = pq.read_table(pq_path)
        for row in table.to_pylist():
            tid = str(row["task_id"]).strip()
            if tid in seen_ids:
                raise ValueError(f"Duplicate task_id in dataset parquet: {tid!r}")
            seen_ids.add(tid)
            items, rubric_hash = parse_rubric_json(row["rubric_json"])
            tasks.append(
                GdpvalTask(
                    task_id=tid,
                    sector=str(row["sector"]).strip(),
                    occupation=str(row["occupation"]).strip(),
                    prompt=str(row["prompt"]),
                    reference_files=[str(x) for x in (row.get("reference_files") or [])],
                    deliverable_files=[str(x) for x in (row.get("deliverable_files") or [])],
                    rubric_items=items,
                    rubric_pretty=str(row.get("rubric_pretty") or ""),
                    rubric_hash=rubric_hash,
                )
            )

    tasks.sort(key=lambda t: t.task_id)
    manifest = GdpvalManifest(
        dataset_repo=gdp_cfg.dataset_repo,
        revision=gdp_cfg.revision,
        commit_sha=_extract_commit_sha(snapshot_root),
        snapshot_dir=str(snapshot_root),
        tasks=tasks,
    )
    atomic_write_json(manifest_path, manifest.model_dump())
    return manifest


def _load_manifest_for_runtime(eval_cfg: EvalConfig, references_root: Path) -> GdpvalManifest:
    manifest_path = ensure_within_dir(
        references_root / "_datasets" / eval_cfg.slug / "manifest.json", references_root
    )
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing GDPval manifest at {manifest_path}. Run `fair-eval prepare --evals {eval_cfg.slug}` first."
        )
    return GdpvalManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))


def resolve_selected_tasks(
    manifest: GdpvalManifest,
    eval_cfg: EvalConfig,
    task_filter: TaskFilter,
    *,
    evals_dir: Path | None = None,
) -> tuple[str, list[GdpvalTask]]:
    """Select GDPval tasks according to precedence: --tasks > --sectors > --subset > default_subset."""
    by_id = {t.task_id: t for t in manifest.tasks}

    if task_filter.tasks:
        missing = [tid for tid in task_filter.tasks if tid not in by_id]
        if missing:
            raise ValueError(f"Unknown task_id(s) for {eval_cfg.slug}: {missing}")
        ordered_unique = list(dict.fromkeys(task_filter.tasks))
        return "custom-tasks", [by_id[tid] for tid in ordered_unique]

    if task_filter.sectors:
        valid_sectors = sorted({t.sector for t in manifest.tasks})
        by_lower = {s.lower(): s for s in valid_sectors}
        resolved_sectors: list[str] = []
        invalid: list[str] = []
        for raw_sec in task_filter.sectors:
            matched = by_lower.get(raw_sec.strip().lower())
            if matched is None:
                invalid.append(raw_sec)
            else:
                resolved_sectors.append(matched)
        if invalid:
            raise ValueError(
                f"Unknown sector(s) {invalid}. Valid sectors: {valid_sectors}"
            )
        wanted = set(resolved_sectors)
        selected = sorted((t for t in manifest.tasks if t.sector in wanted), key=lambda t: t.task_id)
        label = "sectors:" + ",".join(sorted(wanted))
        return label, selected

    gdp_cfg = eval_cfg.gdpval or GdpvalConfig()
    subset_name = task_filter.subset or gdp_cfg.default_subset
    _validate_slug(subset_name)

    if subset_name == "full":
        return "full", sorted(manifest.tasks, key=lambda t: t.task_id)

    base_eval_dir = eval_cfg.eval_dir
    if base_eval_dir is None and evals_dir is not None:
        base_eval_dir = evals_dir / eval_cfg.slug
    if base_eval_dir is None:
        raise FileNotFoundError(
            f"Cannot locate eval directory for subset {subset_name!r} of {eval_cfg.slug}"
        )

    subset_path = ensure_within_dir(
        base_eval_dir / "subsets" / f"{subset_name}.yaml", base_eval_dir
    )
    if not subset_path.exists():
        raise FileNotFoundError(f"Subset definition not found: {subset_path}")
    raw_subset = yaml.safe_load(subset_path.read_text(encoding="utf-8")) or {}
    task_ids = [str(tid).strip() for tid in (raw_subset.get("task_ids") or [])]
    if not task_ids:
        raise ValueError(f"Subset {subset_name!r} defines no task_ids")
    missing = [tid for tid in task_ids if tid not in by_id]
    if missing:
        raise ValueError(f"Subset {subset_name!r} references unknown task_id(s): {missing}")
    return subset_name, [by_id[tid] for tid in dict.fromkeys(task_ids)]


def ensure_candidate_venv(venv_dir: Path, *, force: bool = False) -> Path:
    """Create or verify the isolated read-only Python toolchain for GDPval candidates."""
    resolved = Path(os.path.expanduser(str(venv_dir))).resolve()
    marker_path = resolved / ".fair-eval-venv.json"
    py_bin = resolved / "bin" / "python3"
    expected_pkgs = list(CANDIDATE_VENV_PACKAGES)

    if not force and marker_path.exists() and py_bin.exists():
        try:
            meta = json.loads(marker_path.read_text(encoding="utf-8"))
            if meta.get("packages") == expected_pkgs:
                return resolved
        except (OSError, json.JSONDecodeError):
            pass

    resolved.parent.mkdir(parents=True, exist_ok=True)
    if force and resolved.exists():
        shutil.rmtree(resolved)

    if not py_bin.exists():
        proc_venv = subprocess.run(
            ["uv", "venv", "--python-preference", "only-managed", str(resolved)],
            check=False,
            capture_output=True,
            text=True,
        )
        if proc_venv.returncode != 0:
            raise RuntimeError(
                f"Failed to create candidate venv at {resolved}: {proc_venv.stderr.strip()}"
            )

    proc_pip = subprocess.run(
        ["uv", "pip", "install", "--python", str(py_bin), *CANDIDATE_VENV_PACKAGES],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc_pip.returncode != 0:
        raise RuntimeError(
            f"Failed installing candidate packages into {resolved}: {proc_pip.stderr.strip()}"
        )

    atomic_write_json(
        marker_path,
        {
            "created_at": _now_iso(),
            "packages": expected_pkgs,
        },
    )
    return resolved


def stage_gdpval_reference_files(
    task: GdpvalTask,
    snapshot_root: Path,
    work_dir: Path,
) -> tuple[list[str], dict[str, str]]:
    """Physically copy task reference files into `work_dir/reference_files/` and record SHA-256."""
    ref_dir = work_dir / "reference_files"
    deliv_dir = work_dir / "deliverables"
    ref_dir.mkdir(parents=True, exist_ok=True)
    deliv_dir.mkdir(parents=True, exist_ok=True)

    raw_names = [Path(rel).name for rel in task.reference_files]
    name_counts: dict[str, int] = {}
    for name in raw_names:
        name_counts[name] = name_counts.get(name, 0) + 1

    staged_names: list[str] = []
    pre_hashes: dict[str, str] = {}
    used_names: set[str] = set()

    for idx, rel in enumerate(task.reference_files, start=1):
        src = ensure_within_dir(snapshot_root / rel, snapshot_root)
        if not src.is_file():
            raise FileNotFoundError(f"Missing reference file in snapshot: {src}")
        safe_base = Path(rel).name
        if not safe_base or safe_base in {".", ".."}:
            raise ValueError(f"Unsafe reference filename: {rel!r}")
        if name_counts[safe_base] > 1 or safe_base in used_names:
            target_name = f"{idx:02d}_{safe_base}"
        else:
            target_name = safe_base
        used_names.add(target_name)
        dst = ensure_within_dir(ref_dir / target_name, ref_dir)
        shutil.copy2(src, dst)
        staged_names.append(target_name)
        pre_hashes[f"reference_files/{target_name}"] = _sha256_file(dst)

    return staged_names, pre_hashes


def build_gdpval_candidate_prompt(
    task: GdpvalTask,
    staged_ref_names: list[str],
    *,
    soffice_bin: str | None = None,
) -> str:
    """Wrap the task prompt with uniform workspace, tool, and deliverable instructions."""
    if staged_ref_names:
        ref_block = "\n".join(f"- `reference_files/{name}`" for name in staged_ref_names)
    else:
        ref_block = "- (No input reference files attached for this task.)"

    soffice_note = (
        f"Headless LibreOffice is available at `{soffice_bin}` (if converting/inspecting files, pass "
        "`-env:UserInstallation=file://$TMPDIR/lo-profile`)."
        if soffice_bin
        else "LibreOffice `soffice` is not available; generate Office/PDF files directly with Python."
    )

    return (
        f"Task ID: {task.task_id}\n"
        f"Sector: {task.sector} | Occupation: {task.occupation}\n\n"
        f"## Workspace & Deliverable Instructions\n"
        f"- Attached input files in `./reference_files/`:\n{ref_block}\n"
        f"- Save your final deliverable file(s) inside `./deliverables/` using clean filenames "
        f"matching the prompt's requested format.\n"
        f"- `python3` is preinstalled with: {', '.join(CANDIDATE_VENV_PACKAGES)}. "
        f"Do not assume internet package installation.\n"
        f"- {soffice_note}\n\n"
        f"## Task Prompt\n\n"
        f"{task.prompt}"
    )


def _build_gdpval_omp_cmd(
    omp_bin: str,
    model_spec: ModelSpec,
    eval_cfg: EvalConfig,
    defaults: Any,
    work_dir: Path,
    session_dir: Path,
    prompt_text: str,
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
            f"--cwd={work_dir}",
            f"--session-dir={session_dir}",
            "--",
            prompt_text,
        ]
    )
    return cmd


def _should_skip_copied_artifact(rel: Path) -> bool:
    name_low = rel.name.lower()
    if name_low in {".ds_store", "thumbs.db"} or rel.name.startswith("~$"):
        return True
    if any(part == "__pycache__" or part == ".git" for part in rel.parts):
        return True
    return False


def aggregate_suite_run(
    model_spec: ModelSpec,
    eval_cfg: EvalConfig,
    defaults: Any,
    selection_label: str,
    selected_task_ids: list[str],
    task_results: dict[str, RunResult],
    *,
    trial_id: str | None = None,
    omp_version: str | None = None,
) -> RunResult:
    """Aggregate per-task RunResult objects into a suite-level RunResult."""
    ordered = [task_results[tid] for tid in selected_task_ids]
    ok_count = sum(1 for r in ordered if r.status == "ok")
    error_count = len(ordered) - ok_count
    statuses = {r.status for r in ordered}

    suite_status: Literal["ok", "max_cost", "timeout", "error"]
    if error_count == 0 and len(ordered) == len(selected_task_ids) and len(ordered) > 0:
        suite_status = "ok"
        suite_error = None
    else:
        if "error" in statuses:
            suite_status = "error"
        elif "timeout" in statuses:
            suite_status = "timeout"
        elif "max_cost" in statuses:
            suite_status = "max_cost"
        else:
            suite_status = "error"
        failing = [f"{r.task_id}:{r.status}" for r in ordered if r.status != "ok"]
        suite_error = f"{error_count}/{len(ordered)} tasks non-ok ({', '.join(failing[:5])})"

    costs = [r.cost_usd for r in ordered if r.cost_usd is not None]
    total_cost = round(sum(costs), 6) if costs else None
    total_dur = round(sum(r.duration_sec for r in ordered), 3)

    def _sum_usage(attr: str) -> int | None:
        vals = [getattr(r.usage, attr) for r in ordered if getattr(r.usage, attr) is not None]
        return sum(vals) if vals else None

    started_at = min((r.started_at for r in ordered), default=_now_iso())
    finished_at = max((r.finished_at for r in ordered), default=_now_iso())
    files_created = [
        f"tasks/{r.task_id}/{rel}"
        for r in ordered
        for rel in r.files_created
    ]
    sandbox_backend = next((r.sandbox_backend for r in ordered if r.sandbox_backend), None)

    return RunResult(
        trial_id=trial_id,
        model_slug=model_spec.slug,
        model_id=model_spec.model,
        thinking=effective_thinking(model_spec, defaults),
        eval_slug=eval_cfg.slug,
        status=suite_status,
        exit_code=0 if suite_status == "ok" else 1,
        started_at=started_at,
        finished_at=finished_at,
        duration_sec=total_dur,
        usage=RunUsage(
            input_tokens=_sum_usage("input_tokens"),
            output_tokens=_sum_usage("output_tokens"),
            cache_read_tokens=_sum_usage("cache_read_tokens"),
            cache_write_tokens=_sum_usage("cache_write_tokens"),
            total_tokens=_sum_usage("total_tokens"),
        ),
        cost_usd=total_cost,
        files_created=files_created,
        omp_version=omp_version,
        command_args=[],
        error=suite_error,
        sandbox_backend=sandbox_backend,
        suite_run={
            "subset": selection_label,
            "selected_task_ids": sorted(selected_task_ids),
            "task_count": len(selected_task_ids),
            "ok_count": ok_count,
            "error_count": error_count,
        },
    )


class GdpvalAdapter:
    """Adapter for openai/gdpval multi-task knowledge-work suite."""

    kind: str = "gdpval"

    def validate(self, eval_cfg: EvalConfig, ctx: AdapterContext) -> list[str]:
        warnings: list[str] = []
        if not os.environ.get("HF_HOME"):
            warnings.append(
                "HF_HOME is not set; recommend setting HF_HOME=/Volumes/Samsung980/hf-home/ "
                "before running `fair-eval prepare`."
            )
        if find_soffice_bin() is None:
            warnings.append(
                "LibreOffice `soffice` not found; Office files will fall back to text extraction "
                "without visual PNG rendering."
            )
        manifest_path = ctx.references_root / "_datasets" / eval_cfg.slug / "manifest.json"
        if not manifest_path.exists():
            warnings.append(
                f"GDPval manifest not prepared yet at {manifest_path}; run `fair-eval prepare`."
            )
        return warnings

    async def prepare(self, eval_cfg: EvalConfig, ctx: AdapterContext) -> PrepareSummary:
        warnings: list[str] = []
        if not os.environ.get("HF_HOME"):
            warnings.append(
                "HF_HOME is not set; downloading using default Hugging Face cache location "
                "(recommend HF_HOME=/Volumes/Samsung980/hf-home/)."
            )

        manifest = load_or_build_manifest(eval_cfg, ctx.references_root, force=ctx.force)
        _, selected_tasks = resolve_selected_tasks(
            manifest, eval_cfg, ctx.task_filter, evals_dir=ctx.evals_dir
        )

        gdp_cfg = eval_cfg.gdpval or GdpvalConfig()
        snapshot_root = Path(manifest.snapshot_dir).resolve()
        soffice_bin = find_soffice_bin()
        soffice_sem = asyncio.Semaphore(2)
        if soffice_bin is None:
            warnings.append("LibreOffice `soffice` not found; skipping Office PDF/PNG gold renders.")

        refs_eval_dir = ensure_within_dir(
            ctx.references_root / "_references" / eval_cfg.slug, ctx.references_root
        )
        refs_eval_dir.mkdir(parents=True, exist_ok=True)

        for task in selected_tasks:
            task_ref_dir = ensure_within_dir(refs_eval_dir / task.task_id, refs_eval_dir)
            inputs_dir = task_ref_dir / "inputs"
            gold_dir = task_ref_dir / "gold"
            gold_extracted_dir = gold_dir / "extracted"
            gold_renders_dir = gold_dir / "renders"
            meta_path = gold_dir / "meta.json"

            # Input reference text index for Judge on-demand read
            if ctx.force or not inputs_dir.exists():
                if inputs_dir.exists():
                    shutil.rmtree(inputs_dir)
                inputs_dir.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(prefix="fair-eval-gdp-in-") as tmp_in:
                    in_renders_tmp = Path(tmp_in) / "renders"
                    for rel_str in task.reference_files:
                        src = ensure_within_dir(snapshot_root / rel_str, snapshot_root)
                        if src.is_file():
                            await inspect_file(
                                src,
                                Path(rel_str),
                                True,
                                inputs_dir,
                                in_renders_tmp,
                                extracted_rel_prefix="inputs",
                                renders_rel_prefix="renders",
                                max_rendered_pages=gdp_cfg.max_rendered_pages_per_file,
                                render_visuals=False,
                                soffice_bin=soffice_bin,
                                soffice_semaphore=soffice_sem,
                            )

            if not gdp_cfg.include_gold_deliverables:
                continue

            cache_valid = False
            if not ctx.force and meta_path.exists():
                try:
                    cached_meta = GoldRefMeta.model_validate_json(
                        meta_path.read_text(encoding="utf-8")
                    )
                    if (
                        cached_meta.commit_sha == manifest.commit_sha
                        and cached_meta.max_rendered_pages_per_file
                        == gdp_cfg.max_rendered_pages_per_file
                        and all((gold_dir / p).exists() for p in cached_meta.extracted_files)
                        and all((gold_dir / p).exists() for p in cached_meta.render_files)
                    ):
                        cache_valid = True
                except (OSError, UnicodeDecodeError, ValidationError):
                    cache_valid = False

            if cache_valid:
                continue

            if gold_dir.exists():
                shutil.rmtree(gold_dir)
            gold_extracted_dir.mkdir(parents=True, exist_ok=True)
            gold_renders_dir.mkdir(parents=True, exist_ok=True)

            extracted_rel_list: list[str] = []
            render_rel_list: list[str] = []
            for rel_str in task.deliverable_files:
                src = ensure_within_dir(snapshot_root / rel_str, snapshot_root)
                if not src.is_file():
                    warnings.append(f"{task.task_id}: missing gold deliverable {rel_str}")
                    continue
                f_res, f_renders = await inspect_file(
                    src,
                    Path(rel_str),
                    True,
                    gold_extracted_dir,
                    gold_renders_dir,
                    extracted_rel_prefix="extracted",
                    renders_rel_prefix="renders",
                    max_rendered_pages=gdp_cfg.max_rendered_pages_per_file,
                    render_visuals=True,
                    soffice_bin=soffice_bin,
                    soffice_semaphore=soffice_sem,
                )
                if f_res.extracted_rel_path:
                    extracted_rel_list.append(f_res.extracted_rel_path)
                render_rel_list.extend(r.rel_path for r in f_renders)

            meta = GoldRefMeta(
                task_id=task.task_id,
                commit_sha=manifest.commit_sha,
                max_rendered_pages_per_file=gdp_cfg.max_rendered_pages_per_file,
                extracted_files=extracted_rel_list,
                render_files=render_rel_list,
            )
            atomic_write_json(meta_path, meta.model_dump())

        ensure_candidate_venv(Path(gdp_cfg.candidate_venv_dir), force=ctx.force)
        return PrepareSummary(
            eval_slug=eval_cfg.slug,
            item_count=len(selected_tasks),
            item_label="task(s)",
            warnings=warnings,
            details={"commit_sha": manifest.commit_sha},
        )

    async def _run_single_task(
        self,
        model_spec: ModelSpec,
        eval_cfg: EvalConfig,
        task: GdpvalTask,
        snapshot_root: Path,
        venv_dir: Path,
        venv_ro_subpaths: tuple[Path, ...],
        soffice_bin: str | None,
        ctx: AdapterContext,
        backend: Any,
        omp_version: str | None,
        semaphore: asyncio.Semaphore,
    ) -> tuple[RunResult, bool]:
        suite_dir = ensure_within_dir(
            ctx.output_dir / model_spec.slug / eval_cfg.slug, ctx.output_dir
        )
        task_dir = ensure_within_dir(suite_dir / "tasks" / task.task_id, suite_dir)
        meta_dir = task_dir / ".fair-eval"
        run_json_path = meta_dir / "run.json"

        if not ctx.force and run_json_path.exists():
            try:
                existing = RunResult.model_validate_json(run_json_path.read_text(encoding="utf-8"))
                if existing.status == "ok":
                    return existing, True
            except (OSError, ValidationError) as exc:
                logger.debug("Ignoring invalid cached %s: %s", run_json_path, exc)

        cfg = ctx.sandbox_cfg if ctx.sandbox_cfg is not None else ctx.config.sandbox
        effective_deny: tuple[Path, ...] = tuple(
            dict.fromkeys(
                [
                    *(Path(p) for p in ctx.deny_paths),
                    ctx.output_dir.resolve(),
                    ctx.references_root.resolve(),
                    snapshot_root.resolve(),
                ]
            )
        )
        max_time_sec = parse_duration_seconds(effective_max_time(eval_cfg, ctx.config.defaults))
        hard_timeout = max_time_sec + 60.0

        async with semaphore:
            started_dt = datetime.now(UTC).astimezone()
            t0 = time.monotonic()

            with sandbox_workspace("run") as ws:
                staged_refs, pre_hashes = stage_gdpval_reference_files(
                    task, snapshot_root, ws.work_dir
                )
                prompt_text = build_gdpval_candidate_prompt(
                    task, staged_refs, soffice_bin=soffice_bin
                )
                extra_r = validate_extra_paths(
                    cfg.extra_read_paths,
                    deny_paths=effective_deny,
                    sandbox_parent=ws.sandbox_parent,
                )
                extra_w = validate_extra_paths(
                    cfg.extra_write_paths,
                    deny_paths=effective_deny,
                    sandbox_parent=ws.sandbox_parent,
                )
                cmd = _build_gdpval_omp_cmd(
                    omp_bin=ctx.omp_bin,
                    model_spec=model_spec,
                    eval_cfg=eval_cfg,
                    defaults=ctx.config.defaults,
                    work_dir=ws.work_dir,
                    session_dir=ws.session_dir,
                    prompt_text=prompt_text,
                )
                extra_env = (
                    ("MPLCONFIGDIR", str(ws.tmp_dir.resolve() / "mpl")),
                    ("XDG_CONFIG_HOME", str(ws.tmp_dir.resolve() / "xdg-config")),
                    ("XDG_CACHE_HOME", str(ws.tmp_dir.resolve() / "xdg-cache")),
                )
                spec = SandboxSpec(
                    stage="run",
                    sandbox_parent=ws.sandbox_parent,
                    run_root=ws.run_root,
                    work_dir=ws.work_dir,
                    work_writable=True,
                    session_dir=ws.session_dir,
                    tmp_dir=ws.tmp_dir,
                    omp_bin=ctx.omp_bin,
                    deny_paths=effective_deny,
                    extra_read_paths=extra_r,
                    extra_write_paths=extra_w,
                    extra_ro_subpaths=venv_ro_subpaths,
                    prepend_path_dirs=(venv_dir.resolve() / "bin",),
                    extra_env=extra_env,
                )
                sandboxed = backend.prepare_command(cmd, spec)
                timed_out = False
                spawn_kwargs: dict[str, Any] = (
                    {"start_new_session": True} if os.name == "posix" else {}
                )
                proc = await asyncio.create_subprocess_exec(
                    *sandboxed.argv,
                    cwd=str(sandboxed.cwd),
                    env=sandboxed.env,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    **spawn_kwargs,
                )
                try:
                    stdout_bytes, stderr_bytes = await asyncio.wait_for(
                        proc.communicate(), timeout=hard_timeout
                    )
                except TimeoutError:
                    timed_out = True
                    stdout_bytes, stderr_bytes = await _terminate_process_group(proc)
                except BaseException:
                    if proc.returncode is None:
                        try:
                            await _terminate_process_group(proc)
                        except BaseException:
                            _signal_process_group(proc, signal.SIGKILL)
                            raise
                    raise

                duration = round(time.monotonic() - t0, 3)
                finished_dt = datetime.now(UTC).astimezone()
                exit_code = proc.returncode if proc.returncode is not None else -1
                stdout_text = stdout_bytes.decode("utf-8", errors="replace")
                stderr_text = stderr_bytes.decode("utf-8", errors="replace")

                if task_dir.exists():
                    ensure_within_dir(task_dir, suite_dir)
                    shutil.rmtree(task_dir)
                task_dir.mkdir(parents=True, exist_ok=True)

                for src, rel in iter_safe_pair_files(ws.work_dir):
                    if _should_skip_copied_artifact(rel):
                        continue
                    rel_posix = rel.as_posix()
                    prev_sha = pre_hashes.get(rel_posix)
                    if prev_sha is not None and _sha256_file(src) == prev_sha:
                        # Skip unmodified reference_files to avoid duplicating inputs
                        continue
                    dst = ensure_within_dir(task_dir / rel, task_dir)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)

                meta_dir.mkdir(parents=True, exist_ok=True)
                atomic_write_text(meta_dir / "omp-events.jsonl", stdout_text)
                atomic_write_text(meta_dir / "stderr.log", stderr_text)
                for session_file in sorted(ws.session_dir.rglob("*.jsonl")):
                    if session_file.is_symlink() or not session_file.is_file():
                        continue
                    try:
                        safe_session = ensure_within_dir(session_file, ws.session_dir)
                    except (ValueError, OSError):
                        continue
                    shutil.copy2(safe_session, meta_dir / "session.jsonl")
                    break

            usage, cost_usd = parse_omp_events(stdout_text)
            files_created = [rel.as_posix() for _, rel in iter_safe_pair_files(task_dir)]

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
                hint = format_eperm_hint(stderr_text, backend.name)
                if hint:
                    err_msg = f"{err_msg}{hint}"

            result = RunResult(
                trial_id=ctx.trial_id,
                model_slug=model_spec.slug,
                model_id=model_spec.model,
                thinking=effective_thinking(model_spec, ctx.config.defaults),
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
                command_args=cmd[:-1] + ["<prompt>"],
                error=err_msg,
                sandbox_backend=backend.name,
                task_id=task.task_id,
            )
            atomic_write_json(run_json_path, result.model_dump())
            return result, False

    async def run_matrix(
        self,
        eval_cfg_list: list[EvalConfig],
        models: list[ModelSpec],
        ctx: AdapterContext,
    ) -> list[tuple[RunResult, bool]]:
        cfg = ctx.sandbox_cfg if ctx.sandbox_cfg is not None else ctx.config.sandbox
        backend = ctx.sandbox if ctx.sandbox is not None else resolve_sandbox_backend(cfg)
        backend.check_available()

        ctx.output_dir.mkdir(parents=True, exist_ok=True)
        limit = ctx.concurrency if ctx.concurrency is not None else ctx.config.defaults.concurrency
        if limit < 1:
            raise ValueError(f"concurrency must be >= 1, got {limit}")
        semaphore = asyncio.Semaphore(limit)
        omp_ver = get_omp_version(ctx.omp_bin)
        soffice_bin = find_soffice_bin()

        eval_plans: list[tuple[EvalConfig, GdpvalManifest, str, list[GdpvalTask], Path, tuple[Path, ...]]] = []
        coros: list[Any] = []
        meta_keys: list[tuple[str, str, str]] = []

        for eval_cfg in eval_cfg_list:
            manifest = _load_manifest_for_runtime(eval_cfg, ctx.references_root)
            sel_label, selected_tasks = resolve_selected_tasks(
                manifest, eval_cfg, ctx.task_filter, evals_dir=ctx.evals_dir
            )
            gdp_cfg = eval_cfg.gdpval or GdpvalConfig()
            venv_dir = ensure_candidate_venv(Path(gdp_cfg.candidate_venv_dir))
            venv_ro_subpaths = resolve_venv_ro_subpaths(venv_dir)
            snapshot_root = Path(manifest.snapshot_dir).resolve()
            eval_plans.append(
                (eval_cfg, manifest, sel_label, selected_tasks, venv_dir, venv_ro_subpaths)
            )
            for model_spec in models:
                for task in selected_tasks:
                    meta_keys.append((model_spec.slug, eval_cfg.slug, task.task_id))
                    coros.append(
                        self._run_single_task(
                            model_spec=model_spec,
                            eval_cfg=eval_cfg,
                            task=task,
                            snapshot_root=snapshot_root,
                            venv_dir=venv_dir,
                            venv_ro_subpaths=venv_ro_subpaths,
                            soffice_bin=soffice_bin,
                            ctx=ctx,
                            backend=backend,
                            omp_version=omp_ver,
                            semaphore=semaphore,
                        )
                    )

        raw_results = await asyncio.gather(*coros)
        by_pair_task: dict[tuple[str, str], dict[str, tuple[RunResult, bool]]] = {}
        for (m_slug, e_slug, tid), item in zip(meta_keys, raw_results, strict=True):
            by_pair_task.setdefault((m_slug, e_slug), {})[tid] = item

        suite_outputs: list[tuple[RunResult, bool]] = []
        for model_spec in models:
            for eval_cfg, _, sel_label, selected_tasks, _, _ in eval_plans:
                pair_map = by_pair_task.get((model_spec.slug, eval_cfg.slug), {})
                selected_ids = [t.task_id for t in selected_tasks]
                task_res_map = {tid: pair_map[tid][0] for tid in selected_ids}
                all_skipped = all(pair_map[tid][1] for tid in selected_ids) if selected_ids else True
                suite_res = aggregate_suite_run(
                    model_spec=model_spec,
                    eval_cfg=eval_cfg,
                    defaults=ctx.config.defaults,
                    selection_label=sel_label,
                    selected_task_ids=selected_ids,
                    task_results=task_res_map,
                    trial_id=ctx.trial_id,
                    omp_version=omp_ver,
                )
                suite_meta_dir = ensure_within_dir(
                    ctx.output_dir / model_spec.slug / eval_cfg.slug / ".fair-eval",
                    ctx.output_dir,
                )
                atomic_write_json(suite_meta_dir / "run.json", suite_res.model_dump())
                suite_outputs.append((suite_res, all_skipped))
        return suite_outputs

    async def verify_matrix(
        self,
        eval_cfg_list: list[EvalConfig],
        models: list[ModelSpec],
        ctx: AdapterContext,
    ) -> list[tuple[str, str, VerifyResult, bool]]:
        raise NotImplementedError("verify_matrix is implemented in Task 6")

    async def judge_matrix(
        self,
        eval_cfg_list: list[EvalConfig],
        models: list[ModelSpec],
        ctx: AdapterContext,
    ) -> list[tuple[str, str, JudgeResult, bool]]:
        raise NotImplementedError("judge_matrix is implemented in Task 6")
```

- [ ] **Step 5: Run tests and ruff check**

Run:
```bash
uv run pytest tests/test_gdpval_adapter.py tests/test_omp_runner.py tests/test_verifier.py tests/test_judge.py -v && uv run ruff check src tests
```
Expected: All tests pass and `ruff` reports zero issues.

- [ ] **Step 6: Commit**

```bash
git add src/fair_eval/omp_runner.py src/fair_eval/verifier.py src/fair_eval/judge.py src/fair_eval/adapters/gdpval.py tests/test_gdpval_adapter.py
git commit -m "feat: add gdpval manifest, task selection, prepare, and run_matrix"
```

---

### Task 6: `GdpvalAdapter` Part 2 (`verify_matrix`, `judge_matrix`, Rubric Scoring, Cache & Suite Aggregation) & Registry Registration

**Files:**
- Modify: `src/fair_eval/adapters/gdpval.py`
- Modify: `src/fair_eval/adapters/registry.py`
- Modify: `tests/test_gdpval_adapter.py`

**Interfaces:**
- Consumes: `GdpvalManifest`, `GdpvalTask`, `GdpvalRubricItem`, `resolve_selected_tasks`, `_load_manifest_for_runtime` (`adapters/gdpval.py`); `inspect_directory`, `TaskVerifyResult`, `find_soffice_bin` (`doc_inspect.py`); `GdpvalCriterionVerdict`, `SingleJudgeResult`, `JudgeResult`, `build_judge_command`, `extract_judge_payload`, `_sanitize_error_strings`, `_kill_process_group` (`judge.py`).
- Produces:
  - `build_gdpval_judge_schema(rubric_items: Sequence[GdpvalRubricItem]) -> dict[str, Any]`
  - `compute_gdpval_score(verdicts: Sequence[GdpvalCriterionVerdict], rubric_items: Sequence[GdpvalRubricItem]) -> float`
  - `stage_gdpval_blind_bundle(task: GdpvalTask, task_dir: Path, verify_res: TaskVerifyResult, references_task_dir: Path, staging_dir: Path, candidate_id: str, gdpval_cfg: GdpvalConfig, *, model_slug: str) -> tuple[list[str], str]`
  - `aggregate_suite_verify(selected_task_ids: list[str], task_verifies: dict[str, TaskVerifyResult]) -> VerifyResult`
  - `aggregate_gdpval_task_judge(single_results: Sequence[SingleJudgeResult], *, judged_at: str | None = None, sandbox_backend: str | None = None) -> JudgeResult`
  - `aggregate_suite_judge(...) -> JudgeResult`
  - Registered `GdpvalAdapter()` under `"gdpval"` in `registry.py`

- [ ] **Step 1: Append failing tests to `tests/test_gdpval_adapter.py`**

Append to `tests/test_gdpval_adapter.py`:

```python
def test_compute_gdpval_score_positive_negative_clamping_and_validation():
    from fair_eval.adapters.gdpval import GdpvalRubricItem, compute_gdpval_score
    from fair_eval.judge import GdpvalCriterionVerdict

    rubric = [
        GdpvalRubricItem(item_id="pos1", score=3.0, criterion="Accuracy"),
        GdpvalRubricItem(item_id="pos2", score=2.0, criterion="Completeness"),
        GdpvalRubricItem(item_id="neg1", score=-4.0, criterion="Hallucination penalty"),
    ]
    # pos1 met (+3), pos2 not met (+0), neg1 not triggered (False) => 3/5 = 60.0
    score_1 = compute_gdpval_score(
        [
            GdpvalCriterionVerdict(item_id="pos1", score_weight=3.0, met=True, evidence="ok"),
            GdpvalCriterionVerdict(item_id="pos2", score_weight=2.0, met=False, evidence="miss"),
            GdpvalCriterionVerdict(item_id="neg1", score_weight=-4.0, met=False, evidence="clean"),
        ],
        rubric,
    )
    assert score_1 == 60.0

    # pos1 not met (0), pos2 met (+2), neg1 triggered (-4) => earned -2 clamped to 0.0
    score_floor = compute_gdpval_score(
        [
            GdpvalCriterionVerdict(item_id="pos1", score_weight=3.0, met=False, evidence="no"),
            GdpvalCriterionVerdict(item_id="pos2", score_weight=2.0, met=True, evidence="ok"),
            GdpvalCriterionVerdict(item_id="neg1", score_weight=-4.0, met=True, evidence="bad"),
        ],
        rubric,
    )
    assert score_floor == 0.0

    with pytest.raises(ValueError, match="Missing"):
        compute_gdpval_score(
            [GdpvalCriterionVerdict(item_id="pos1", score_weight=3.0, met=True, evidence="ok")],
            rubric,
        )

    with pytest.raises(ValueError, match="Unknown"):
        compute_gdpval_score(
            [
                GdpvalCriterionVerdict(item_id="pos1", score_weight=3.0, met=True, evidence="ok"),
                GdpvalCriterionVerdict(item_id="pos2", score_weight=2.0, met=True, evidence="ok"),
                GdpvalCriterionVerdict(item_id="neg1", score_weight=-4.0, met=False, evidence="ok"),
                GdpvalCriterionVerdict(item_id="extra", score_weight=1.0, met=True, evidence="bad"),
            ],
            rubric,
        )


def test_stage_gdpval_blind_bundle_redacts_model_and_caps_images(tmp_path: Path):
    from fair_eval.adapters.gdpval import (
        GdpvalRubricItem,
        GdpvalTask,
        stage_gdpval_blind_bundle,
    )
    from fair_eval.doc_inspect import FileInspectResult, RenderImageMeta, TaskVerifyResult

    task_dir = tmp_path / "output" / "001" / "secret-model-x" / "gdpval" / "tasks" / "t1"
    deliv_dir = task_dir / "deliverables"
    ext_dir = task_dir / ".fair-eval" / "extracted"
    ren_dir = task_dir / ".fair-eval" / "renders"
    for d in (deliv_dir, ext_dir, ren_dir):
        d.mkdir(parents=True)

    (deliv_dir / "out.xlsx").write_bytes(b"xlsx")
    (ext_dir / "out.extracted.md").write_text("# Sheet\n1200", encoding="utf-8")
    cand_renders: list[RenderImageMeta] = []
    for idx in range(1, 11):
        rel = f".fair-eval/renders/p{idx:02d}.png"
        (task_dir / rel).write_bytes(b"PNG")
        cand_renders.append(
            RenderImageMeta(
                source_rel_path="deliverables/out.xlsx",
                rel_path=rel,
                page_number=idx,
                total_pages=10,
            )
        )

    refs_task_dir = tmp_path / "output" / "_references" / "gdpval" / "t1"
    (refs_task_dir / "inputs").mkdir(parents=True)
    (refs_task_dir / "gold" / "extracted").mkdir(parents=True)
    (refs_task_dir / "gold" / "renders").mkdir(parents=True)
    (refs_task_dir / "inputs" / "in.extracted.md").write_text("Input ref", encoding="utf-8")
    (refs_task_dir / "gold" / "extracted" / "g.extracted.md").write_text("Gold txt", encoding="utf-8")
    for idx in range(1, 7):
        (refs_task_dir / "gold" / "renders" / f"g-p{idx:02d}.png").write_bytes(b"PNG")

    task = GdpvalTask(
        task_id="t1",
        sector="Finance",
        occupation="Analysts",
        prompt="Build out.xlsx",
        rubric_items=[GdpvalRubricItem(item_id="i1", score=2.0, criterion="Has 1200")],
        rubric_hash="abc123",
    )
    verify_res = TaskVerifyResult(
        verified_at="2026-12-16T10:00:00+08:00",
        found_deliverable_count=1,
        passed=True,
        summary_errors=[f"Checked {task_dir}/deliverables/out.xlsx for secret-model-x"],
        files=[
            FileInspectResult(
                rel_path="deliverables/out.xlsx",
                extension=".xlsx",
                size_bytes=4,
                is_primary=True,
                extracted_rel_path=".fair-eval/extracted/out.extracted.md",
                render_paths=[r.rel_path for r in cand_renders],
            )
        ],
        renders=cand_renders,
    )

    staging = tmp_path / "staging"
    staging.mkdir()
    attached, prompt = stage_gdpval_blind_bundle(
        task=task,
        task_dir=task_dir,
        verify_res=verify_res,
        references_task_dir=refs_task_dir,
        staging_dir=staging,
        candidate_id="Candidate-deadbeef",
        gdpval_cfg=GdpvalConfig(candidate_image_cap=8, gold_image_cap=4),
        model_slug="secret-model-x",
    )

    cand_attached = [p for p in attached if p.startswith("renders/cand-")]
    gold_attached = [p for p in attached if p.startswith("references/gold/renders/gold-")]
    assert len(cand_attached) == 8
    assert len(gold_attached) == 4
    assert len(attached) == 12
    assert "secret-model-x" not in prompt
    assert "rubric_json" in prompt or "criterion" in prompt.lower()
    summary_txt = (staging / "verify_summary.json").read_text(encoding="utf-8")
    assert "secret-model-x" not in summary_txt
    assert str(task_dir) not in summary_txt


async def test_gdpval_verify_judge_short_circuit_cache_and_all_or_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from fair_eval.adapters import get_adapter
    from fair_eval.adapters.gdpval import GdpvalAdapter
    from fair_eval.sandbox import NoopSandbox

    adapter = get_adapter("gdpval")
    assert isinstance(adapter, GdpvalAdapter)

    snap_dir = _create_mock_hf_snapshot(tmp_path / "hf-snap")
    evals_dir = tmp_path / "evals" / "gdpval"
    evals_dir.mkdir(parents=True)
    eval_cfg = EvalConfig(
        kind="gdpval",
        slug="gdpval",
        title="GDPval",
        tools=["read", "write"],
        gdpval=GdpvalConfig(
            default_subset="full",
            include_gold_deliverables=True,
            candidate_venv_dir=str(tmp_path / "cand-venv"),
        ),
        eval_dir=evals_dir,
    )
    cfg = BenchmarkConfig(
        judges=[
            JudgeConfig(slug="j1", model="mock/judge-1", thinking="high"),
            JudgeConfig(slug="j2", model="mock/judge-2", thinking="high"),
        ],
        models=[ModelSpec(slug="m1", model="mock/m1")],
    )

    venv_dir = tmp_path / "cand-venv"
    (venv_dir / "bin").mkdir(parents=True)
    (venv_dir / "bin" / "python3").write_text("#!/bin/sh\n", encoding="utf-8")
    (venv_dir / ".fair-eval-venv.json").write_text(
        json.dumps(
            {
                "packages": [
                    "openpyxl",
                    "python-docx",
                    "python-pptx",
                    "pypdf",
                    "reportlab",
                    "pandas",
                    "matplotlib",
                    "pillow",
                ]
            }
        ),
        encoding="utf-8",
    )

    # Seed run outputs directly for task-fin-001 (has deliverable) and task-mfg-002 (no deliverable)
    ref_root = tmp_path / "output"
    trial_dir = ref_root / "001"
    monkeypatch.setattr(
        "fair_eval.adapters.gdpval._snapshot_download",
        lambda **kwargs: str(snap_dir),
    )
    await adapter.prepare(
        eval_cfg,
        AdapterContext(
            config=cfg,
            output_dir=ref_root,
            references_root=ref_root,
            evals_dir=tmp_path / "evals",
        ),
    )

    for tid in ("task-fin-001", "task-mfg-002"):
        t_meta = trial_dir / "m1" / "gdpval" / "tasks" / tid / ".fair-eval"
        t_meta.mkdir(parents=True)
        (t_meta / "run.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "model_slug": "m1",
                    "model_id": "mock/m1",
                    "eval_slug": "gdpval",
                    "task_id": tid,
                    "status": "ok",
                    "exit_code": 0,
                    "started_at": "2026-12-16T10:00:00+08:00",
                    "finished_at": "2026-12-16T10:01:00+08:00",
                    "duration_sec": 10.0,
                    "usage": {},
                    "files_created": ["deliverables/report.txt"] if tid == "task-fin-001" else [],
                    "command_args": [],
                }
            ),
            encoding="utf-8",
        )
    deliv = trial_dir / "m1" / "gdpval" / "tasks" / "task-fin-001" / "deliverables"
    deliv.mkdir(parents=True)
    (deliv / "report.txt").write_text("Q1 revenue 1200", encoding="utf-8")

    ver_ctx = AdapterContext(
        config=cfg,
        output_dir=trial_dir,
        references_root=ref_root,
        evals_dir=tmp_path / "evals",
    )
    ver_res = await adapter.verify_matrix([eval_cfg], cfg.models, ver_ctx)
    assert len(ver_res) == 1
    _, _, suite_ver, _ = ver_res[0]
    assert suite_ver.passed is False  # task-mfg-002 has 0 deliverables
    assert suite_ver.suite_verify["passed_tasks"] == 1
    assert suite_ver.suite_verify["task_count"] == 2

    # Mock omp judge: j2 fails on first invocation so suite weighted_total must be None;
    # on second invocation j2 succeeds so task-fin-001 gets 100.0 and task-mfg-002 gets 0.0 -> suite=50.0.
    j2_state = tmp_path / "j2_once.txt"
    judge_calls: list[str] = []
    mock_omp = tmp_path / "omp_judge"
    mock_omp.write_text(
        f"""#!/usr/bin/env python3
import json, pathlib, sys
args = sys.argv[1:]
model = next(a.split("=", 1)[1] for a in args if a.startswith("--model="))
sess = pathlib.Path(next(a.split("=", 1)[1] for a in args if a.startswith("--session-dir=")))
sess.mkdir(parents=True, exist_ok=True)
(sess / "s.jsonl").write_text("{{}}\\n", encoding="utf-8")
calls_log = pathlib.Path({str(tmp_path / 'judge_calls.log')!r})
with open(calls_log, "a", encoding="utf-8") as fh:
    fh.write(model + "\\n")
prompt = args[-1]
cid = "Candidate-" + prompt.split("Candidate-")[1].split()[0].strip(".,:")
if model == "mock/judge-2":
    st = pathlib.Path({str(j2_state)!r})
    if not st.exists():
        st.write_text("fail", encoding="utf-8")
        print("judge-2 transient error", file=sys.stderr)
        sys.exit(1)
out = {{
    "candidate_id": cid,
    "criteria": [
        {{"item_id": "r-fin-1", "met": True, "evidence": "Found 1200"}},
        {{"item_id": "r-fin-2", "met": False, "evidence": "Currency ok"}},
    ],
    "strengths": ["accurate"],
    "weaknesses": [],
    "overall_comment": "solid",
}}
print(json.dumps({{"type": "yield", "data": out, "cost_usd": 0.02}}))
sys.exit(0)
""",
        encoding="utf-8",
    )
    mock_omp.chmod(mock_omp.stat().st_mode | stat.S_IEXEC)

    # First run: j2 fails twice (initial + 1 retry) -> suite weighted_total MUST be None
    j_ctx = AdapterContext(
        config=cfg,
        output_dir=trial_dir,
        references_root=ref_root,
        evals_dir=tmp_path / "evals",
        omp_bin=str(mock_omp),
        concurrency=2,
        sandbox=NoopSandbox(),
    )
    # Fail permanently on first invoke by writing marker after 2 failures
    mock_omp.write_text(
        mock_omp.read_text(encoding="utf-8").replace(
            'st.write_text("fail", encoding="utf-8")',
            'cnt = int(st.read_text()) + 1 if st.exists() else 1\n'
            '    st.write_text(str(cnt), encoding="utf-8")\n'
            '    if cnt <= 2:\n'
            '        print("judge-2 transient error", file=sys.stderr)\n'
            '        sys.exit(1)\n'
            '    if False:',
        ),
        encoding="utf-8",
    )

    res_j1 = await adapter.judge_matrix([eval_cfg], cfg.models, j_ctx)
    _, _, suite_j1, _ = res_j1[0]
    assert suite_j1.weighted_total is None
    assert "failed judge" in (suite_j1.error or "")

    # task-mfg-002 short-circuited without calling omp (0.0 score)
    t2_judge = json.loads(
        (
            trial_dir / "m1" / "gdpval" / "tasks" / "task-mfg-002" / ".fair-eval" / "judge.json"
        ).read_text(encoding="utf-8")
    )
    assert t2_judge["weighted_total"] == 0.0
    assert t2_judge["skip_reason"] == "no_deliverable"

    # Second run: j1 is cached, only j2 re-runs!
    calls_before = (tmp_path / "judge_calls.log").read_text(encoding="utf-8").splitlines()
    judge_calls.extend(calls_before)
    res_j2 = await adapter.judge_matrix([eval_cfg], cfg.models, j_ctx)
    _, _, suite_j2, _ = res_j2[0]
    assert suite_j2.weighted_total == 50.0  # (100.0 + 0.0) / 2
    assert suite_j2.error is None
    assert suite_j2.suite_summary["zero_deliverable_tasks"] == 1
    assert suite_j2.suite_summary["by_sector"]["Finance and Insurance"]["mean_score"] == 100.0
    assert suite_j2.suite_summary["by_sector"]["Manufacturing"]["mean_score"] == 0.0

    calls_after = (tmp_path / "judge_calls.log").read_text(encoding="utf-8").splitlines()
    new_calls = calls_after[len(calls_before) :]
    assert new_calls == ["mock/judge-2"]

    # Toggling include_gold_deliverables invalidates per-judge cache
    eval_cfg_no_gold = eval_cfg.model_copy(
        update={"gdpval": eval_cfg.gdpval.model_copy(update={"include_gold_deliverables": False})}
    )
    await adapter.judge_matrix([eval_cfg_no_gold], cfg.models, j_ctx)
    calls_after_toggle = (tmp_path / "judge_calls.log").read_text(encoding="utf-8").splitlines()
    assert len(calls_after_toggle) > len(calls_after)
```

- [ ] **Step 2: Run test to verify it fails**

Run:
```bash
uv run pytest tests/test_gdpval_adapter.py -v
```
Expected: FAIL (`ImportError` / `NotImplementedError`).

- [ ] **Step 3: Implement Part 2 of `src/fair_eval/adapters/gdpval.py` and register `GdpvalAdapter` in `src/fair_eval/adapters/registry.py`**

Add imports to top of `src/fair_eval/adapters/gdpval.py`:

```python
import statistics
import uuid
import contextlib
```

And update the `fair_eval.judge` import in `src/fair_eval/adapters/gdpval.py`:

```python
from fair_eval.judge import (
    GdpvalCriterionVerdict,
    JudgeResult,
    SingleJudgeResult,
    _kill_process_group,
    _sanitize_error_strings,
    build_judge_command,
    extract_judge_payload,
)
from fair_eval.config import (
    BenchmarkConfig,
    EvalConfig,
    GdpvalConfig,
    JudgeConfig,
    ModelSpec,
    _validate_slug,
    effective_judge_concurrency,
    effective_max_cost,
    effective_max_time,
    effective_thinking,
    resolve_judge_configs,
)
```

Add the scoring, blind staging, suite verify/judge aggregation helpers, and replace `verify_matrix` & `judge_matrix` in `src/fair_eval/adapters/gdpval.py`:

```python
def build_gdpval_judge_schema(rubric_items: Sequence[GdpvalRubricItem]) -> dict[str, Any]:
    """Build a strict JSON Schema matching a GDPval task's `rubric_json` items."""
    item_ids = [item.item_id for item in rubric_items]
    return {
        "type": "object",
        "required": [
            "candidate_id",
            "criteria",
            "strengths",
            "weaknesses",
            "overall_comment",
        ],
        "properties": {
            "candidate_id": {"type": "string"},
            "criteria": {
                "type": "array",
                "minItems": len(item_ids),
                "maxItems": len(item_ids),
                "items": {
                    "type": "object",
                    "required": ["item_id", "met", "evidence"],
                    "properties": {
                        "item_id": {"type": "string", "enum": item_ids},
                        "met": {"type": "boolean"},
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


def compute_gdpval_score(
    verdicts: Sequence[GdpvalCriterionVerdict],
    rubric_items: Sequence[GdpvalRubricItem],
) -> float:
    """Compute clamped 0.0-100.0 GDPval score from per-criterion boolean verdicts."""
    rubric_map = {item.item_id: item for item in rubric_items}
    by_id: dict[str, GdpvalCriterionVerdict] = {}
    for v in verdicts:
        if v.item_id not in rubric_map:
            raise ValueError(f"Unknown rubric item_id in judge response: {v.item_id!r}")
        if v.item_id in by_id:
            raise ValueError(f"Duplicate rubric item_id in judge response: {v.item_id!r}")
        by_id[v.item_id] = v

    missing = [item.item_id for item in rubric_items if item.item_id not in by_id]
    if missing:
        raise ValueError(f"Missing rubric item_id(s) in judge response: {missing}")

    max_positive_points = sum(item.score for item in rubric_items if item.score > 0)
    if max_positive_points <= 0:
        raise ValueError(f"max_positive_points must be > 0, got {max_positive_points}")

    earned = sum(item.score for item in rubric_items if by_id[item.item_id].met)
    clamped = min(max(earned, 0.0), max_positive_points)
    return round((clamped / max_positive_points) * 100.0, 2)


def _redact_text(text: str, *, task_dir: Path, model_slug: str) -> str:
    redacted = text
    for needle, repl in (
        (str(task_dir.resolve()), "[REDACTED_PATH]"),
        (str(task_dir), "[REDACTED_PATH]"),
        (model_slug, "[REDACTED_MODEL]"),
    ):
        if needle:
            redacted = redacted.replace(needle, repl)
    return redacted


def stage_gdpval_blind_bundle(
    task: GdpvalTask,
    task_dir: Path,
    verify_res: TaskVerifyResult,
    references_task_dir: Path,
    staging_dir: Path,
    candidate_id: str,
    gdpval_cfg: GdpvalConfig,
    *,
    model_slug: str,
) -> tuple[list[str], str]:
    """Create anonymized staging directory and blind prompt for a single GDPval task."""
    artifacts_dst = staging_dir / "artifacts"
    extracted_dst = staging_dir / "extracted"
    renders_dst = staging_dir / "renders"
    refs_inputs_dst = staging_dir / "references" / "inputs"
    refs_gold_dst = staging_dir / "references" / "gold"
    for d in (artifacts_dst, extracted_dst, renders_dst, refs_inputs_dst):
        d.mkdir(parents=True, exist_ok=True)

    for src, rel in iter_safe_pair_files(task_dir):
        if _should_skip_copied_artifact(rel):
            continue
        ensure_within_dir(src, task_dir)
        dst = ensure_within_dir(artifacts_dst / rel, artifacts_dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    extracted_src_dir = task_dir / ".fair-eval" / "extracted"
    if extracted_src_dir.is_dir():
        for src in sorted(extracted_src_dir.iterdir()):
            if src.is_file() and not src.is_symlink():
                shutil.copy2(src, extracted_dst / src.name)

    attached_images: list[str] = []
    anon_render_map: dict[str, str] = {}
    for idx, render_meta in enumerate(verify_res.renders, start=1):
        src_png = ensure_within_dir(task_dir / render_meta.rel_path, task_dir)
        if src_png.is_file() and not src_png.is_symlink():
            anon_name = f"cand-{idx:02d}.png"
            shutil.copy2(src_png, renders_dst / anon_name)
            rel_anon = f"renders/{anon_name}"
            anon_render_map[render_meta.rel_path] = rel_anon
            if len(attached_images) < gdpval_cfg.candidate_image_cap:
                attached_images.append(rel_anon)

    sanitized_files: list[dict[str, Any]] = []
    for f_res in verify_res.files:
        sanitized_files.append(
            {
                "rel_path": f_res.rel_path,
                "extension": f_res.extension,
                "size_bytes": f_res.size_bytes,
                "is_primary": f_res.is_primary,
                "extracted_file": (
                    f"extracted/{Path(f_res.extracted_rel_path).name}"
                    if f_res.extracted_rel_path
                    else None
                ),
                "truncated": f_res.truncated,
                "page_count": f_res.page_count,
                "dimensions": f_res.dimensions,
                "formula_errors": f_res.formula_errors,
                "errors": [
                    _redact_text(e, task_dir=task_dir, model_slug=model_slug)
                    for e in _sanitize_error_strings(f_res.errors, task_dir)
                ],
                "fatal": f_res.fatal,
                "renders": [anon_render_map[p] for p in f_res.render_paths if p in anon_render_map],
            }
        )

    atomic_write_json(
        staging_dir / "verify_summary.json",
        {
            "task_id": task.task_id,
            "sector": task.sector,
            "occupation": task.occupation,
            "found_deliverable_count": verify_res.found_deliverable_count,
            "passed": verify_res.passed,
            "summary_errors": [
                _redact_text(e, task_dir=task_dir, model_slug=model_slug)
                for e in _sanitize_error_strings(verify_res.summary_errors, task_dir)
            ],
            "files": sanitized_files,
        },
    )

    inputs_src_dir = references_task_dir / "inputs"
    has_inputs = False
    if inputs_src_dir.is_dir():
        for src in sorted(inputs_src_dir.iterdir()):
            if src.is_file() and not src.is_symlink():
                has_inputs = True
                shutil.copy2(src, refs_inputs_dst / src.name)

    has_gold = False
    gold_src_dir = references_task_dir / "gold"
    if gdpval_cfg.include_gold_deliverables and gold_src_dir.is_dir():
        gold_ext_dst = refs_gold_dst / "extracted"
        gold_ren_dst = refs_gold_dst / "renders"
        gold_ext_dst.mkdir(parents=True, exist_ok=True)
        gold_ren_dst.mkdir(parents=True, exist_ok=True)
        if (gold_src_dir / "extracted").is_dir():
            for src in sorted((gold_src_dir / "extracted").iterdir()):
                if src.is_file() and not src.is_symlink():
                    has_gold = True
                    shutil.copy2(src, gold_ext_dst / src.name)
        if (gold_src_dir / "renders").is_dir():
            gold_pngs = sorted(
                p for p in (gold_src_dir / "renders").iterdir() if p.is_file() and not p.is_symlink()
            )
            for idx, src in enumerate(gold_pngs, start=1):
                has_gold = True
                anon_gold = f"gold-{idx:02d}.png"
                shutil.copy2(src, gold_ren_dst / anon_gold)
                if idx <= gdpval_cfg.gold_image_cap:
                    attached_images.append(f"references/gold/renders/{anon_gold}")

    rubric_lines = "\n".join(
        f"- `{item.item_id}` (score {item.score:+.2g}): {item.criterion}"
        for item in task.rubric_items
    )
    gold_instruction = (
        "\n- `references/gold/`: Expert reference deliverables for domain formatting and quality "
        "calibration ONLY. Grade strictly against each `rubric_json` item above based on observed "
        "evidence; do NOT penalize valid differences in wording or layout compared to the gold example."
        if has_gold
        else ""
    )
    input_instruction = (
        "\n- `references/inputs/`: Extracted text/tables from the original task input files "
        "(use `read` to verify source numbers when grading accuracy)."
        if has_inputs
        else ""
    )

    prompt_text = (
        f"You are an impartial blind evaluator grading {candidate_id} on GDPval task "
        f"`{task.task_id}` ({task.sector} / {task.occupation}).\n\n"
        f"Original Task Prompt given to candidate:\n```\n{task.prompt}\n```\n\n"
        f"Rubric Criteria (for EACH `item_id`, decide `met: true/false` with concrete `evidence`; "
        f"note that negative-score items mean `met: true` when the candidate committed that defect):\n"
        f"{rubric_lines}\n\n"
        f"Inspection Workspace (current working directory):\n"
        f"- `verify_summary.json`: deterministic file inspection summary and formula error checks\n"
        f"- `extracted/`: extracted Markdown/formulas/tables from candidate deliverables\n"
        f"- `renders/`: rendered candidate pages (`cand-01.png`, ...)\n"
        f"- `artifacts/`: raw candidate deliverable files"
        f"{input_instruction}"
        f"{gold_instruction}\n\n"
        f"Use `read` to inspect `verify_summary.json`, `extracted/`, and `references/` as needed, "
        f"then yield the structured JSON evaluation for {candidate_id}."
    )
    return attached_images, prompt_text


def aggregate_gdpval_task_judge(
    single_results: Sequence[SingleJudgeResult],
    *,
    judged_at: str | None = None,
    sandbox_backend: str | None = None,
) -> JudgeResult:
    """Aggregate M per-judge GDPval results into a single task-level JudgeResult."""
    results = list(single_results)
    if not results:
        raise ValueError("Cannot aggregate empty judge results")

    ts = judged_at or _now_iso()
    count = len(results)
    costs = [r.judge_cost_usd for r in results if r.judge_cost_usd is not None]
    total_cost = round(sum(costs), 6) if costs else None
    resolved_backend = sandbox_backend or next(
        (r.sandbox_backend for r in results if r.sandbox_backend is not None), None
    )

    failed = [r for r in results if r.error is not None or r.weighted_total is None]
    if failed:
        detail = "; ".join(f"{r.judge_slug}: {r.error or 'missing score'}" for r in failed)
        return JudgeResult(
            judged_at=ts,
            judge_count=count,
            judges=results,
            judge_cost_usd=total_cost,
            scores=[],
            weighted_total=None,
            score_std=None,
            score_spread=None,
            overall_comment=f"Judge panel incomplete ({count - len(failed)}/{count} succeeded).",
            error=f"{len(failed)}/{count} judge(s) failed: {detail}",
            sandbox_backend=resolved_backend,
        )

    totals = [float(r.weighted_total) for r in results if r.weighted_total is not None]
    weighted_total = round(statistics.fmean(totals), 2)
    score_std = round(statistics.pstdev(totals), 2) if count > 1 else 0.0
    score_spread = round(max(totals) - min(totals), 2) if count > 1 else 0.0

    return JudgeResult(
        judged_at=ts,
        judge_count=count,
        judges=results,
        judge_cost_usd=total_cost,
        scores=[],
        weighted_total=weighted_total,
        score_std=score_std,
        score_spread=score_spread,
        strengths=list(results[0].strengths) if count == 1 else [],
        weaknesses=list(results[0].weaknesses) if count == 1 else [],
        overall_comment=results[0].overall_comment if count == 1 else "",
        error=None,
        sandbox_backend=resolved_backend,
    )


def aggregate_suite_verify(
    selected_task_ids: list[str],
    task_verifies: dict[str, TaskVerifyResult],
) -> VerifyResult:
    """Aggregate per-task TaskVerifyResult objects into suite-level VerifyResult."""
    ordered = [task_verifies[tid] for tid in selected_task_ids]
    passed_tasks = sum(1 for r in ordered if r.passed)
    found_count = sum(r.found_deliverable_count for r in ordered)
    all_skipped = all(r.skipped for r in ordered) if ordered else True
    summary_errors: list[str] = []
    for tid in selected_task_ids:
        tv = task_verifies[tid]
        for err in tv.summary_errors:
            summary_errors.append(f"{tid}: {err}")

    return VerifyResult(
        schema_version=2,
        profile="gdpval_deliverables",
        verified_at=_now_iso(),
        expected_html_count=len(selected_task_ids),
        found_html_count=found_count,
        keyword_matches={},
        passed=(passed_tasks == len(selected_task_ids) and len(selected_task_ids) > 0),
        skipped=all_skipped,
        skip_reason="All tasks skipped" if all_skipped else None,
        summary_errors=summary_errors,
        pages=[],
        suite_verify={
            "task_count": len(selected_task_ids),
            "passed_tasks": passed_tasks,
            "selected_task_ids": sorted(selected_task_ids),
        },
    )


def _group_breakdown(
    task_entries: list[dict[str, Any]],
    key_field: str,
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for entry in task_entries:
        grouped.setdefault(str(entry[key_field]), []).append(entry)
    out: dict[str, dict[str, Any]] = {}
    for group_name in sorted(grouped):
        items = grouped[group_name]
        scores = [float(i["score"]) for i in items if i["score"] is not None]
        zero_deliv = sum(1 for i in items if i.get("skip_reason") == "no_deliverable")
        mean_score = round(statistics.fmean(scores), 2) if len(scores) == len(items) and scores else None
        std_score = (
            round(statistics.pstdev(scores), 2)
            if mean_score is not None and len(scores) > 1
            else (0.0 if mean_score is not None else None)
        )
        out[group_name] = {
            "mean_score": mean_score,
            "score_std": std_score,
            "task_count": len(items),
            "completed_tasks": len(scores),
            "zero_deliverable_tasks": zero_deliv,
        }
    return out


def aggregate_suite_judge(
    model_slug: str,
    eval_slug: str,
    selection_label: str,
    selected_tasks: list[GdpvalTask],
    suite_dir: Path,
    task_judges: dict[str, JudgeResult | None],
    judge_count: int,
) -> JudgeResult:
    """Aggregate per-task JudgeResult entries into suite-level JudgeResult with strict completeness."""
    task_entries: list[dict[str, Any]] = []
    failed_tasks = 0
    zero_deliverable_tasks = 0
    costs: list[float] = []
    task_totals: list[float] = []
    task_stds: list[float] = []

    for task in selected_tasks:
        tid = task.task_id
        t_dir = suite_dir / "tasks" / tid
        meta_dir = t_dir / ".fair-eval"
        run_status = "missing"
        if (meta_dir / "run.json").exists():
            try:
                run_status = json.loads((meta_dir / "run.json").read_text(encoding="utf-8")).get(
                    "status", "missing"
                )
            except (OSError, json.JSONDecodeError):
                pass
        verify_passed = False
        verify_data: dict[str, Any] = {}
        if (meta_dir / "verify.json").exists():
            try:
                verify_data = json.loads((meta_dir / "verify.json").read_text(encoding="utf-8"))
                verify_passed = bool(verify_data.get("passed"))
            except (OSError, json.JSONDecodeError):
                pass

        j_res = task_judges.get(tid)
        if j_res is not None and j_res.judge_cost_usd is not None:
            costs.append(j_res.judge_cost_usd)

        positive_items = [item for item in task.rubric_items if item.score > 0]
        rubric_total = len(positive_items)
        rubric_met = 0
        if j_res is None or j_res.weighted_total is None:
            failed_tasks += 1
        else:
            task_totals.append(float(j_res.weighted_total))
            if j_res.score_std is not None:
                task_stds.append(float(j_res.score_std))
            if j_res.skip_reason == "no_deliverable":
                zero_deliverable_tasks += 1
            elif j_res.judges:
                majority = len(j_res.judges) / 2.0
                for item in positive_items:
                    met_votes = sum(
                        1
                        for single in j_res.judges
                        for crit in (single.criteria or [])
                        if crit.item_id == item.item_id and crit.met
                    )
                    if met_votes > majority:
                        rubric_met += 1

        deliverable_links = [
            {
                "label": f["rel_path"],
                "href": f"../{model_slug}/{eval_slug}/tasks/{tid}/{f['rel_path']}",
            }
            for f in (verify_data.get("files") or [])
            if f.get("rel_path")
        ]
        render_links = [
            {
                "label": f"{Path(r['source_rel_path']).name} (p{r['page_number']})",
                "href": f"../{model_slug}/{eval_slug}/tasks/{tid}/{r['rel_path']}",
            }
            for r in (verify_data.get("renders") or [])
            if r.get("rel_path")
        ]

        task_entries.append(
            {
                "task_id": tid,
                "sector": task.sector,
                "occupation": task.occupation,
                "run_status": run_status,
                "verify_passed": verify_passed,
                "score": j_res.weighted_total if j_res is not None else None,
                "score_std": j_res.score_std if j_res is not None else None,
                "skip_reason": j_res.skip_reason if j_res is not None else None,
                "error": j_res.error if j_res is not None else "judge.json missing",
                "rubric_met": rubric_met,
                "rubric_total": rubric_total,
                "deliverable_links": deliverable_links,
                "render_links": render_links,
            }
        )

    total_cost = round(sum(costs), 6) if costs else None
    by_sector = _group_breakdown(task_entries, "sector")
    by_occupation = _group_breakdown(task_entries, "occupation")

    suite_summary = {
        "subset": selection_label,
        "selected_task_ids": sorted(t.task_id for t in selected_tasks),
        "task_count": len(selected_tasks),
        "completed_tasks": len(task_totals),
        "zero_deliverable_tasks": zero_deliverable_tasks,
        "by_sector": by_sector,
        "by_occupation": by_occupation,
        "tasks": task_entries,
    }

    if failed_tasks > 0 or not selected_tasks:
        suite_total = None
        suite_std = None
        suite_spread = None
        suite_error = (
            f"{failed_tasks}/{len(selected_tasks)} tasks failed judge"
            if selected_tasks
            else "No tasks selected"
        )
    else:
        suite_total = round(statistics.fmean(task_totals), 2)
        suite_std = round(statistics.fmean(task_stds), 2) if (judge_count > 1 and task_stds) else 0.0
        suite_spread = (
            round(max(task_totals) - min(task_totals), 2) if len(task_totals) > 1 else 0.0
        )
        suite_error = None

    return JudgeResult(
        judged_at=_now_iso(),
        judge_count=judge_count,
        judges=[],
        judge_cost_usd=total_cost,
        skipped=False,
        scores=[],
        weighted_total=suite_total,
        score_std=suite_std,
        score_spread=suite_spread,
        overall_comment="",
        error=suite_error,
        suite_summary=suite_summary,
    )


def _load_cached_gdpval_single_judge(
    path: Path,
    verify_mtime: float,
    judge_cfg: JudgeConfig,
    task: GdpvalTask,
    include_gold_deliverables: bool,
) -> SingleJudgeResult | None:
    if not path.exists() or path.stat().st_mtime < verify_mtime:
        return None
    try:
        cached = SingleJudgeResult.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValidationError):
        return None
    if (
        cached.error is not None
        or cached.weighted_total is None
        or cached.judge_model != judge_cfg.model
        or cached.judge_thinking != judge_cfg.thinking
        or cached.rubric_hash != task.rubric_hash
        or cached.include_gold_deliverables != include_gold_deliverables
    ):
        return None
    return cached
```

Now replace `verify_matrix` and `judge_matrix` (and add `_judge_single_task` / `_run_single_gdpval_judge`) inside `GdpvalAdapter`:

```python
    async def verify_matrix(
        self,
        eval_cfg_list: list[EvalConfig],
        models: list[ModelSpec],
        ctx: AdapterContext,
    ) -> list[tuple[str, str, VerifyResult, bool]]:
        soffice_bin = find_soffice_bin()
        soffice_sem = asyncio.Semaphore(2)
        outputs: list[tuple[str, str, VerifyResult, bool]] = []

        for eval_cfg in eval_cfg_list:
            manifest = _load_manifest_for_runtime(eval_cfg, ctx.references_root)
            _, selected_tasks = resolve_selected_tasks(
                manifest, eval_cfg, ctx.task_filter, evals_dir=ctx.evals_dir
            )
            gdp_cfg = eval_cfg.gdpval or GdpvalConfig()
            selected_ids = [t.task_id for t in selected_tasks]

            for model_spec in models:
                suite_dir = ensure_within_dir(
                    ctx.output_dir / model_spec.slug / eval_cfg.slug, ctx.output_dir
                )
                task_verifies: dict[str, TaskVerifyResult] = {}
                all_cached = True

                for task in selected_tasks:
                    task_dir = ensure_within_dir(suite_dir / "tasks" / task.task_id, suite_dir)
                    meta_dir = task_dir / ".fair-eval"
                    run_json_path = meta_dir / "run.json"
                    verify_json_path = meta_dir / "verify.json"

                    if not run_json_path.exists():
                        task_verifies[task.task_id] = TaskVerifyResult(
                            verified_at=_now_iso(),
                            found_deliverable_count=0,
                            passed=False,
                            skipped=True,
                            skip_reason="run.json does not exist",
                            summary_errors=["run.json missing"],
                        )
                        continue

                    run_data = json.loads(run_json_path.read_text(encoding="utf-8"))
                    run_status = str(run_data.get("status", "error"))

                    if (
                        not ctx.force
                        and verify_json_path.exists()
                        and verify_json_path.stat().st_mtime >= run_json_path.stat().st_mtime
                    ):
                        try:
                            cached_v = TaskVerifyResult.model_validate_json(
                                verify_json_path.read_text(encoding="utf-8")
                            )
                            task_verifies[task.task_id] = cached_v
                            continue
                        except (OSError, UnicodeDecodeError, ValidationError):
                            pass

                    all_cached = False
                    extracted_dir = meta_dir / "extracted"
                    renders_dir = meta_dir / "renders"
                    if extracted_dir.exists():
                        shutil.rmtree(extracted_dir)
                    if renders_dir.exists():
                        shutil.rmtree(renders_dir)

                    res_v = await inspect_directory(
                        task_dir,
                        extracted_dir,
                        renders_dir,
                        run_status=run_status,
                        max_rendered_pages=gdp_cfg.max_rendered_pages_per_file,
                        render_visuals=True,
                        soffice_bin=soffice_bin,
                        soffice_semaphore=soffice_sem,
                    )
                    atomic_write_json(verify_json_path, res_v.model_dump())
                    task_verifies[task.task_id] = res_v

                suite_verify = aggregate_suite_verify(selected_ids, task_verifies)
                suite_meta_dir = ensure_within_dir(suite_dir / ".fair-eval", suite_dir)
                suite_meta_dir.mkdir(parents=True, exist_ok=True)
                atomic_write_json(suite_meta_dir / "verify.json", suite_verify.model_dump())
                outputs.append((model_spec.slug, eval_cfg.slug, suite_verify, all_cached))

        return outputs

    async def _run_single_gdpval_judge(
        self,
        *,
        model_slug: str,
        task: GdpvalTask,
        task_dir: Path,
        verify_res: TaskVerifyResult,
        judge_cfg: JudgeConfig,
        references_task_dir: Path,
        gdpval_cfg: GdpvalConfig,
        omp_bin: str,
        backend: Any,
        sandbox_cfg: Any,
        effective_deny: tuple[Path, ...],
        schema_obj: dict[str, Any],
        single_json_path: Path,
        semaphore: asyncio.Semaphore,
    ) -> SingleJudgeResult:
        judge_slug = judge_cfg.slug or "judge"
        rubric_map = {item.item_id: item for item in task.rubric_items}

        async with semaphore:
            candidate_id = f"Candidate-{uuid.uuid4().hex[:8]}"
            hard_timeout = parse_duration_seconds(judge_cfg.max_time) + 60.0
            with sandbox_workspace("judge") as ws:
                staging_dir = ws.work_dir
                session_dir = ws.session_dir
                schema_path = ws.run_root / "schema.json"
                atomic_write_json(schema_path, schema_obj)

                extra_r = validate_extra_paths(
                    sandbox_cfg.extra_read_paths,
                    deny_paths=effective_deny,
                    sandbox_parent=ws.sandbox_parent,
                )
                extra_w = validate_extra_paths(
                    sandbox_cfg.extra_write_paths,
                    deny_paths=effective_deny,
                    sandbox_parent=ws.sandbox_parent,
                )
                spec = SandboxSpec(
                    stage="judge",
                    sandbox_parent=ws.sandbox_parent,
                    run_root=ws.run_root,
                    work_dir=staging_dir,
                    work_writable=False,
                    session_dir=session_dir,
                    tmp_dir=ws.tmp_dir,
                    omp_bin=omp_bin,
                    deny_paths=effective_deny,
                    extra_read_paths=extra_r,
                    extra_write_paths=extra_w,
                    extra_ro_files=(schema_path,),
                )
                attached_images, prompt_text = stage_gdpval_blind_bundle(
                    task=task,
                    task_dir=task_dir,
                    verify_res=verify_res,
                    references_task_dir=references_task_dir,
                    staging_dir=staging_dir,
                    candidate_id=candidate_id,
                    gdpval_cfg=gdpval_cfg,
                    model_slug=model_slug,
                )

                last_error: str | None = None
                total_judge_cost: float | None = None
                spawn_kwargs: dict[str, Any] = (
                    {"start_new_session": True} if os.name == "posix" else {}
                )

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
                    sandboxed = backend.prepare_command(cmd, spec)
                    proc = await asyncio.create_subprocess_exec(
                        *sandboxed.argv,
                        cwd=str(sandboxed.cwd),
                        env=sandboxed.env,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                        **spawn_kwargs,
                    )
                    try:
                        stdout_b, stderr_b = await asyncio.wait_for(
                            proc.communicate(), timeout=hard_timeout
                        )
                    except TimeoutError:
                        await _kill_process_group(proc)
                        last_error = f"Judge timed out after {hard_timeout}s"
                        continue
                    except BaseException:
                        await _kill_process_group(proc)
                        raise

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
                        hint = format_eperm_hint(stderr_text, backend.name)
                        if hint:
                            last_error = f"{last_error}{hint}"
                        continue

                    try:
                        payload = extract_judge_payload(
                            stdout_text, stdout_text, list_key="criteria"
                        )
                        verdicts = [
                            GdpvalCriterionVerdict(
                                item_id=str(c["item_id"]),
                                score_weight=rubric_map[str(c["item_id"])].score,
                                met=bool(c["met"]),
                                evidence=str(c["evidence"]),
                            )
                            for c in (payload.get("criteria") or [])
                        ]
                        weighted = compute_gdpval_score(verdicts, task.rubric_items)
                        result = SingleJudgeResult(
                            judge_slug=judge_slug,
                            judge_model=judge_cfg.model,
                            judge_thinking=judge_cfg.thinking,
                            candidate_id=candidate_id,
                            judged_at=_now_iso(),
                            judge_cost_usd=total_judge_cost,
                            scores=[],
                            criteria=verdicts,
                            weighted_total=weighted,
                            strengths=[str(x) for x in payload.get("strengths", [])],
                            weaknesses=[str(x) for x in payload.get("weaknesses", [])],
                            overall_comment=str(payload.get("overall_comment", "")),
                            error=None,
                            sandbox_backend=backend.name,
                            rubric_hash=task.rubric_hash,
                            include_gold_deliverables=gdpval_cfg.include_gold_deliverables,
                        )
                        atomic_write_json(single_json_path, result.model_dump())
                        return result
                    except (KeyError, TypeError, ValidationError, ValueError) as exc:
                        last_error = f"Judge payload parse/validation error: {exc}"

                failed_result = SingleJudgeResult(
                    judge_slug=judge_slug,
                    judge_model=judge_cfg.model,
                    judge_thinking=judge_cfg.thinking,
                    candidate_id=candidate_id,
                    judged_at=_now_iso(),
                    judge_cost_usd=total_judge_cost,
                    scores=[],
                    criteria=None,
                    weighted_total=None,
                    strengths=[],
                    weaknesses=[],
                    overall_comment="Judge evaluation failed after retry.",
                    error=last_error or "Unknown judge error",
                    sandbox_backend=backend.name,
                    rubric_hash=task.rubric_hash,
                    include_gold_deliverables=gdpval_cfg.include_gold_deliverables,
                )
                atomic_write_json(single_json_path, failed_result.model_dump())
                return failed_result

    async def judge_matrix(
        self,
        eval_cfg_list: list[EvalConfig],
        models: list[ModelSpec],
        ctx: AdapterContext,
    ) -> list[tuple[str, str, JudgeResult, bool]]:
        cfg = ctx.sandbox_cfg if ctx.sandbox_cfg is not None else ctx.config.sandbox
        backend = ctx.sandbox if ctx.sandbox is not None else resolve_sandbox_backend(cfg)
        backend.check_available()

        effective_conc = effective_judge_concurrency(ctx.config.defaults, ctx.concurrency)
        semaphore = asyncio.Semaphore(effective_conc)
        judge_cfgs = resolve_judge_configs(ctx.config.effective_judges)
        effective_deny: tuple[Path, ...] = tuple(
            dict.fromkeys(
                [
                    *(Path(p) for p in ctx.deny_paths),
                    ctx.output_dir.resolve(),
                    ctx.references_root.resolve(),
                ]
            )
        )

        # Prepare per-(model, eval, task) execution plan and reuse caches where valid
        eval_plans: list[tuple[EvalConfig, str, list[GdpvalTask]]] = []
        pending_coros: list[Any] = []
        pending_keys: list[tuple[str, str, str, str]] = []
        cached_single: dict[tuple[str, str, str, str], SingleJudgeResult] = {}
        task_short_circuits: dict[tuple[str, str, str], tuple[JudgeResult | None, bool]] = {}
        task_verify_mtimes: dict[tuple[str, str, str], float] = {}

        for eval_cfg in eval_cfg_list:
            manifest = _load_manifest_for_runtime(eval_cfg, ctx.references_root)
            sel_label, selected_tasks = resolve_selected_tasks(
                manifest, eval_cfg, ctx.task_filter, evals_dir=ctx.evals_dir
            )
            gdp_cfg = eval_cfg.gdpval or GdpvalConfig()
            eval_plans.append((eval_cfg, sel_label, selected_tasks))
            refs_eval_dir = ensure_within_dir(
                ctx.references_root / "_references" / eval_cfg.slug, ctx.references_root
            )

            for model_spec in models:
                suite_dir = ensure_within_dir(
                    ctx.output_dir / model_spec.slug / eval_cfg.slug, ctx.output_dir
                )
                for task in selected_tasks:
                    task_dir = ensure_within_dir(suite_dir / "tasks" / task.task_id, suite_dir)
                    meta_dir = task_dir / ".fair-eval"
                    verify_json_path = meta_dir / "verify.json"
                    judge_json_path = meta_dir / "judge.json"
                    judges_dir = meta_dir / "judges"

                    if not verify_json_path.exists():
                        task_short_circuits[(model_spec.slug, eval_cfg.slug, task.task_id)] = (
                            None,
                            True,
                        )
                        continue

                    verify_mtime = verify_json_path.stat().st_mtime
                    task_verify_mtimes[(model_spec.slug, eval_cfg.slug, task.task_id)] = verify_mtime
                    verify_res = TaskVerifyResult.model_validate_json(
                        verify_json_path.read_text(encoding="utf-8")
                    )

                    if verify_res.found_deliverable_count == 0:
                        no_deliv = JudgeResult(
                            judged_at=_now_iso(),
                            judge_count=len(judge_cfgs),
                            judges=[],
                            skipped=True,
                            skip_reason="no_deliverable",
                            scores=[],
                            weighted_total=0.0,
                            score_std=0.0,
                            score_spread=0.0,
                            weaknesses=["No deliverable artifacts produced"],
                            overall_comment="Candidate produced no verifiable deliverable output.",
                        )
                        atomic_write_json(judge_json_path, no_deliv.model_dump())
                        task_short_circuits[(model_spec.slug, eval_cfg.slug, task.task_id)] = (
                            no_deliv,
                            False,
                        )
                        continue

                    judges_dir.mkdir(parents=True, exist_ok=True)
                    schema_obj = build_gdpval_judge_schema(task.rubric_items)
                    refs_task_dir = ensure_within_dir(refs_eval_dir / task.task_id, refs_eval_dir)

                    for j_cfg in judge_cfgs:
                        j_slug = j_cfg.slug or "judge"
                        single_path = judges_dir / f"{j_slug}.json"
                        cached = (
                            None
                            if ctx.force
                            else _load_cached_gdpval_single_judge(
                                single_path,
                                verify_mtime,
                                j_cfg,
                                task,
                                gdp_cfg.include_gold_deliverables,
                            )
                        )
                        key = (model_spec.slug, eval_cfg.slug, task.task_id, j_slug)
                        if cached is not None:
                            cached_single[key] = cached
                        else:
                            pending_keys.append(key)
                            pending_coros.append(
                                self._run_single_gdpval_judge(
                                    model_slug=model_spec.slug,
                                    task=task,
                                    task_dir=task_dir,
                                    verify_res=verify_res,
                                    judge_cfg=j_cfg,
                                    references_task_dir=refs_task_dir,
                                    gdpval_cfg=gdp_cfg,
                                    omp_bin=ctx.omp_bin,
                                    backend=backend,
                                    sandbox_cfg=cfg,
                                    effective_deny=effective_deny,
                                    schema_obj=schema_obj,
                                    single_json_path=single_path,
                                    semaphore=semaphore,
                                )
                            )

        if pending_coros:
            fresh_results = await asyncio.gather(*pending_coros)
            for key, single_res in zip(pending_keys, fresh_results, strict=True):
                cached_single[key] = single_res

        pending_key_set = set(pending_keys)
        suite_outputs: list[tuple[str, str, JudgeResult, bool]] = []

        for eval_cfg, sel_label, selected_tasks in eval_plans:
            for model_spec in models:
                suite_dir = ensure_within_dir(
                    ctx.output_dir / model_spec.slug / eval_cfg.slug, ctx.output_dir
                )
                task_judges: dict[str, JudgeResult | None] = {}
                all_tasks_skipped = True

                for task in selected_tasks:
                    sc_key = (model_spec.slug, eval_cfg.slug, task.task_id)
                    if sc_key in task_short_circuits:
                        sc_res, sc_skipped = task_short_circuits[sc_key]
                        task_judges[task.task_id] = sc_res
                        if not sc_skipped:
                            all_tasks_skipped = False
                        continue

                    ordered = [
                        cached_single[(model_spec.slug, eval_cfg.slug, task.task_id, j.slug or "judge")]
                        for j in judge_cfgs
                    ]
                    any_ran = any(
                        (model_spec.slug, eval_cfg.slug, task.task_id, j.slug or "judge")
                        in pending_key_set
                        for j in judge_cfgs
                    )
                    judge_json_path = suite_dir / "tasks" / task.task_id / ".fair-eval" / "judge.json"
                    if not any_ran and not ctx.force and judge_json_path.exists():
                        try:
                            existing = JudgeResult.model_validate_json(
                                judge_json_path.read_text(encoding="utf-8")
                            )
                            if (
                                judge_json_path.stat().st_mtime >= task_verify_mtimes[sc_key]
                                and existing.error is None
                                and existing.judges == ordered
                            ):
                                task_judges[task.task_id] = existing
                                continue
                        except (OSError, UnicodeDecodeError, ValidationError):
                            pass

                    all_tasks_skipped = False
                    task_agg = aggregate_gdpval_task_judge(ordered)
                    atomic_write_json(judge_json_path, task_agg.model_dump())
                    task_judges[task.task_id] = task_agg

                suite_judge = aggregate_suite_judge(
                    model_slug=model_spec.slug,
                    eval_slug=eval_cfg.slug,
                    selection_label=sel_label,
                    selected_tasks=selected_tasks,
                    suite_dir=suite_dir,
                    task_judges=task_judges,
                    judge_count=len(judge_cfgs),
                )
                suite_meta_dir = ensure_within_dir(suite_dir / ".fair-eval", suite_dir)
                suite_meta_dir.mkdir(parents=True, exist_ok=True)
                atomic_write_json(suite_meta_dir / "judge.json", suite_judge.model_dump())
                suite_outputs.append(
                    (model_spec.slug, eval_cfg.slug, suite_judge, all_tasks_skipped)
                )

        return suite_outputs
```

Register `GdpvalAdapter` in `src/fair_eval/adapters/registry.py`:

```python
from fair_eval.adapters.base import EvalAdapter
from fair_eval.adapters.gdpval import GdpvalAdapter
from fair_eval.adapters.omp_html import OmpHtmlAdapter

...

register_adapter(OmpHtmlAdapter())
register_adapter(GdpvalAdapter())
```

- [ ] **Step 4: Run tests and ruff check**

Run:
```bash
uv run pytest tests/test_gdpval_adapter.py tests/test_adapters_and_config.py -v && uv run ruff check src tests
```
Expected: All tests pass and `ruff` reports zero issues.

- [ ] **Step 5: Commit**

```bash
git add src/fair_eval/adapters/gdpval.py src/fair_eval/adapters/registry.py tests/test_gdpval_adapter.py
git commit -m "feat: implement gdpval verify_matrix, blind rubric judge_matrix, and suite aggregation"
```

---

### Task 7: CLI Adapter Dispatch, Filter Options & `evals/gdpval/` Suite Assets

**Files:**
- Modify: `src/fair_eval/cli.py:1-472`
- Create: `evals/gdpval/eval.yaml`
- Create: `evals/gdpval/subsets/stratified-18.yaml`
- Modify: `tests/test_config.py:57-80`
- Modify: `tests/test_adapters_and_config.py`

**Interfaces:**
- Consumes: `AdapterContext`, `PrepareSummary`, `TaskFilter`, `get_adapter` (`fair_eval.adapters`); `check_playwright_chromium` (`fair_eval.adapters.omp_html`, re-exported in `cli.py`).
- Produces:
  - CLI options `--subset`, `--tasks`, `--sectors` on `prepare`, `run`, `verify`, `judge`, `report`, `all`
  - `_build_task_filter`, `_warn_unused_task_filter`, `_group_by_kind`
  - `evals/gdpval/eval.yaml` and `evals/gdpval/subsets/stratified-18.yaml` (18 real verified `openai/gdpval` task IDs)

- [ ] **Step 1: Write failing tests in `tests/test_adapters_and_config.py` and update `tests/test_config.py`**

Append to `tests/test_adapters_and_config.py`:

```python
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


async def _async_return(val):
    return val
```

Update `tests/test_config.py` lines 63-79:

```python
    evals = load_all_evals(repo_root / "evals")
    slugs = {e.slug for e in evals}
    assert slugs == {"arcade-games", "gdpval", "opencode-go-chart"}

    arcade = next(e for e in evals if e.slug == "arcade-games")
    assert sum(r.weight for r in arcade.rubric) == 100
    assert "web_search" not in arcade.tools
    assert "write snake, 2048, flappy-bird" in arcade.prompt

    gdp = next(e for e in evals if e.slug == "gdpval")
    assert gdp.kind == "gdpval"
    assert gdp.gdpval is not None
    assert gdp.gdpval.default_subset == "stratified-18"
```

- [ ] **Step 2: Run tests to verify they fail**

Run:
```bash
uv run pytest tests/test_config.py tests/test_adapters_and_config.py -v
```
Expected: FAIL (`Missing eval.yaml in .../evals/gdpval` and CLI unrecognized option `--subset`).

- [ ] **Step 3: Create `evals/gdpval/eval.yaml` and `evals/gdpval/subsets/stratified-18.yaml`**

Create `evals/gdpval/eval.yaml`:

```yaml
kind: "gdpval"
slug: "gdpval"
title: "GDPval-AA Real-World Knowledge Work"
tools:
  - read
  - write
  - edit
  - bash
  - glob
  - grep
  - find
  - web_search
max_time: "20m"
max_cost: 3.0
gdpval:
  dataset_repo: "openai/gdpval"
  revision: "main"
  default_subset: "stratified-18"
  include_gold_deliverables: true
  max_rendered_pages_per_file: 6
  candidate_image_cap: 8
  gold_image_cap: 4
  candidate_venv_dir: "~/Library/Caches/fair-eval/candidate-venv"
```

Create `evals/gdpval/subsets/stratified-18.yaml`:

```yaml
name: "stratified-18"
description: "9大產業各精選 2 題（共 18 題），涵蓋試算表、文件、簡報與報告等多種交付型態"
dataset_repo: "openai/gdpval"
task_ids:
  - "0ed38524-a4ad-405f-9dee-7b2252659aad"  # Finance and Insurance | Customer Service Representatives | [.pdf]
  - "4520f882-715a-482d-8e87-1cb3cbdfe975"  # Finance and Insurance | Financial Managers | [.xlsx]
  - "01d7e53e-0513-4109-a242-8ccaf442cd21"  # Government | Recreation Workers | [.docx]
  - "a74ead3b-f67d-4b1c-9116-f6bb81b29d4f"  # Government | Child, Family, and School Social Workers | [.pptx]
  - "0353ee0c-18b5-4ad3-88e8-e001d223e1d7"  # Health Care and Social Assistance | First-Line Supervisors of Office and Administrative Support Workers | [.pdf]
  - "61b0946a-5c1c-4bf6-8607-84d7c7e0dfe0"  # Health Care and Social Assistance | Medical and Health Services Managers | [.docx]
  - "a079d38f-c529-436a-beca-3e291f9e62a3"  # Information | Producers and Directors | [.xlsx]
  - "3a4c347c-4aec-43c7-9a54-eb1f816ab1f9"  # Information | Editors | [.docx]
  - "552b7dd0-96f4-437c-a749-0691e0e4b381"  # Manufacturing | Shipping, Receiving, and Inventory Clerks | [.pptx]
  - "1752cb53-5983-46b6-92ee-58ac85a11283"  # Manufacturing | First-Line Supervisors of Production and Operating Workers | [.xlsx]
  - "2ea2e5b5-257f-42e6-a7dc-93763f28b19d"  # Professional, Scientific, and Technical Services | Computer and Information Systems Managers | [.pptx]
  - "43dc9778-450b-4b46-b77e-b6d82b202035"  # Professional, Scientific, and Technical Services | Accountants and Auditors | [.pdf]
  - "0419f1c3-d669-45d0-81cd-f4d5923b06a5"  # Real Estate and Rental and Leasing | Property, Real Estate, and Community Association Managers | [.docx]
  - "11593a50-734d-4449-b5b4-f8986a133fd8"  # Real Estate and Rental and Leasing | Real Estate Sales Agents | [.pdf]
  - "f2986c1f-2bbf-4b83-bc93-624a9d617f45"  # Retail Trade | Pharmacists | [.xlsx]
  - "4d61a19a-8438-4d4c-9fc2-cf167e36dcd6"  # Retail Trade | General and Operations Managers | [.pptx, .xlsx]
  - "105f8ad0-8dd2-422f-9e88-2be5fbd2b215"  # Wholesale Trade | Sales Representatives, Wholesale and Manufacturing, Except Technical and Scientific Products | [.xlsx]
  - "1137e2bb-bdf9-4876-b572-f29b7de5e595"  # Wholesale Trade | Order Clerks | [.docx, .xlsx]
```

- [ ] **Step 4: Update `src/fair_eval/cli.py` for adapter dispatch and task filters**

Update `src/fair_eval/cli.py`:

```python
from __future__ import annotations

import asyncio
import contextlib
import os
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated

import typer
import yaml
from playwright.async_api import Error as AsyncPlaywrightError
from playwright.sync_api import Error as SyncPlaywrightError
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from fair_eval.adapters import AdapterContext, PrepareSummary, TaskFilter, get_adapter
from fair_eval.adapters.omp_html import check_playwright_chromium
from fair_eval.config import (
    BenchmarkConfig,
    EvalConfig,
    ModelSpec,
    filter_matrix,
    load_all_evals,
    load_benchmark_config,
)
from fair_eval.io_utils import resolve_trial_dir, validate_trial_selector
from fair_eval.judge import JudgeResult
from fair_eval.omp_runner import RunResult, validate_omp_models
from fair_eval.prepare import prepare_all  # noqa: F401 - preserved for monkeypatch hooks
from fair_eval.reporter import generate_reports
from fair_eval.sandbox import SandboxBackend, resolve_sandbox_backend
from fair_eval.verifier import VerifyResult, verify_matrix  # noqa: F401 - preserved for hooks

app = typer.Typer(name="fair-eval", help="Isolated omp-based LLM evaluation benchmark suite.")
console = Console()

ConfigOption = Annotated[Path, typer.Option("--config", help="Path to models.yaml")]
EvalsDirOption = Annotated[Path, typer.Option("--evals-dir", help="Path to evals directory")]
OutputDirOption = Annotated[Path, typer.Option("--output-dir", help="Output root directory")]
ModelsOption = Annotated[str | None, typer.Option("--models", help="Comma-separated model slugs")]
EvalsOption = Annotated[str | None, typer.Option("--evals", help="Comma-separated eval slugs")]
SubsetOption = Annotated[
    str | None,
    typer.Option("--subset", help="Suite subset name (e.g. 'stratified-18', 'full')"),
]
TasksOption = Annotated[
    str | None,
    typer.Option("--tasks", help="Comma-separated suite task_id list"),
]
SectorsOption = Annotated[
    str | None,
    typer.Option("--sectors", help="Comma-separated suite sector names"),
]
ConcurrencyOption = Annotated[
    int | None, typer.Option("--concurrency", help="Override defaults.concurrency")
]
OmpBinOption = Annotated[str, typer.Option("--omp-bin", help="omp executable path")]
NoSandboxOption = Annotated[
    bool,
    typer.Option("--no-sandbox", help="Disable OS-level sandbox (unsafe; for debugging or non-macOS)"),
]
TrialOption = Annotated[
    str | None,
    typer.Option(
        "--trial",
        help=(
            "Trial ID (e.g. '001' or '1') or 'latest'. "
            "`run`/`all` allocate next trial if omitted; `verify`/`judge`/`report` default to latest."
        ),
    ),
]


@contextlib.contextmanager
def _cli_error_guard() -> Iterator[None]:
    """Print expected configuration/runtime errors cleanly and exit with status 1."""
    try:
        yield
    except (
        OSError,
        ValueError,
        RuntimeError,
        subprocess.SubprocessError,
        yaml.YAMLError,
        AsyncPlaywrightError,
        SyncPlaywrightError,
    ) as exc:
        console.print(f"[red]Error:[/red] {escape(str(exc))}", soft_wrap=True)
        raise typer.Exit(code=1) from exc


def _parse_csv(value: str | None) -> list[str] | None:
    if not value:
        return None
    parts = [p.strip() for p in value.split(",") if p.strip()]
    return parts or None


def _build_task_filter(
    subset: str | None,
    tasks: str | None,
    sectors: str | None,
) -> TaskFilter:
    parsed_tasks = _parse_csv(tasks)
    parsed_sectors = _parse_csv(sectors)
    return TaskFilter(
        subset=subset.strip() if subset and subset.strip() else None,
        tasks=tuple(parsed_tasks) if parsed_tasks else None,
        sectors=tuple(parsed_sectors) if parsed_sectors else None,
    )


def _warn_unused_task_filter(evals: list[EvalConfig], task_filter: TaskFilter) -> None:
    if not task_filter.is_empty and all(e.kind == "omp_html" for e in evals):
        console.print(
            "[yellow]Warning:[/yellow] --subset/--tasks/--sectors apply only to suite evals "
            "and have no effect on `omp_html` evaluations."
        )


def _group_by_kind(evals: list[EvalConfig]) -> dict[str, list[EvalConfig]]:
    grouped: dict[str, list[EvalConfig]] = {}
    for ev in evals:
        grouped.setdefault(ev.kind, []).append(ev)
    return grouped


def _load_selected(
    config_path: Path,
    evals_dir: Path,
    models_opt: str | None,
    evals_opt: str | None,
) -> tuple[BenchmarkConfig, list[ModelSpec], list[EvalConfig]]:
    cfg = load_benchmark_config(config_path)
    all_evals = load_all_evals(evals_dir)
    sel_models, sel_evals = filter_matrix(
        cfg, all_evals, _parse_csv(models_opt), _parse_csv(evals_opt)
    )
    return cfg, sel_models, sel_evals


def _build_deny_paths(
    config: Path, evals_dir: Path, output_dir: Path | None = None
) -> tuple[Path, ...]:
    raw_items: list[Path] = [evals_dir, config, Path.cwd()]
    if output_dir is not None:
        raw_items.append(output_dir)
    unique: list[Path] = []
    seen: set[Path] = set()
    for p in raw_items:
        for cand in (Path(os.path.abspath(p)), p.resolve()):
            if cand not in seen:
                seen.add(cand)
                unique.append(cand)
    return tuple(unique)


def _resolve_cli_sandbox(cfg: BenchmarkConfig, *, no_sandbox: bool) -> SandboxBackend:
    backend = resolve_sandbox_backend(cfg.sandbox, no_sandbox=no_sandbox)
    if backend.name == "off":
        console.print(
            "[yellow]Warning:[/yellow] OS-level sandbox is disabled; "
            "candidates/judge can access local files."
        )
    backend.check_available()
    return backend


def _run_validate(
    cfg: BenchmarkConfig,
    evals: list[EvalConfig],
    omp_bin: str,
    *,
    sandbox: SandboxBackend,
    deny_paths: tuple[Path, ...],
    evals_dir: Path,
    output_dir: Path,
) -> None:
    warnings = validate_omp_models(
        cfg,
        omp_bin=omp_bin,
        sandbox=sandbox,
        sandbox_cfg=cfg.sandbox,
        deny_paths=deny_paths,
    )
    ctx = AdapterContext(
        config=cfg,
        output_dir=output_dir,
        references_root=output_dir,
        evals_dir=evals_dir,
        omp_bin=omp_bin,
        sandbox=sandbox,
        sandbox_cfg=cfg.sandbox,
        deny_paths=deny_paths,
    )
    seen_kinds: set[str] = set()
    for ev in evals:
        if ev.kind not in seen_kinds:
            seen_kinds.add(ev.kind)
            warnings.extend(get_adapter(ev.kind).validate(ev, ctx))
    console.print("[green]Validation passed.[/green]")
    for w in warnings:
        console.print(f"[yellow]Warning:[/yellow] {escape(w)}")


def _print_prepare_summary(summaries: list[PrepareSummary]) -> None:
    non_empty = [s for s in summaries if s.item_count > 0 or s.warnings]
    if not non_empty:
        console.print("No external reference URLs or suite datasets configured for selected eval(s).")
        return
    for s in non_empty:
        console.print(f"Prepared [bold]{escape(s.eval_slug)}[/bold]: {s.item_count} {s.item_label}")
        for w in s.warnings:
            console.print(f"  [yellow]Warning:[/yellow] {escape(w)}")


def _print_run_summary(results: list[tuple[RunResult, bool]], trial_id: str | None = None) -> None:
    title = f"Run Summary (Trial {trial_id})" if trial_id else "Run Summary"
    table = Table(title=title)
    table.add_column("Model")
    table.add_column("Eval")
    table.add_column("Status")
    table.add_column("Time (s)")
    table.add_column("Cost ($)")
    for r, skipped in results:
        label = f"{r.status} (skipped)" if skipped else r.status
        if r.suite_run:
            label = f"{label} ({r.suite_run.get('ok_count', 0)}/{r.suite_run.get('task_count', 0)} tasks)"
        table.add_row(
            escape(r.model_slug),
            escape(r.eval_slug),
            escape(label),
            f"{r.duration_sec:.1f}",
            f"{r.cost_usd:.4f}" if r.cost_usd is not None else "N/A",
        )
    console.print(table)


def _print_verify_summary(results: list[tuple[str, str, VerifyResult, bool]]) -> None:
    for m_slug, e_slug, r, skipped in results:
        tag = "skipped" if skipped else ("PASS" if r.passed else "FAIL")
        if r.suite_verify:
            detail = (
                f"{r.suite_verify.get('passed_tasks', 0)}/"
                f"{r.suite_verify.get('task_count', 0)} tasks"
            )
        else:
            detail = f"{r.found_html_count} HTML"
        console.print(f"Verify {escape(m_slug)} / {escape(e_slug)}: {tag} ({detail})")


def _print_judge_summary(results: list[tuple[str, str, JudgeResult, bool]]) -> None:
    for m_slug, e_slug, r, skipped in results:
        if skipped:
            tag = "skipped"
        elif r.weighted_total is None:
            if r.error and r.suite_summary:
                tag = f"ERR ({r.error})"
            elif r.judge_count > 1:
                failed = sum(
                    1
                    for j in r.judges
                    if j.error is not None or j.weighted_total is None
                )
                tag = f"ERR ({failed}/{r.judge_count} failed)"
            else:
                tag = "ERR"
        elif r.judge_count > 1 and r.score_std is not None:
            tag = f"{r.weighted_total:.1f} (±{r.score_std:.1f}, {r.judge_count}/{r.judge_count})"
        else:
            tag = f"{r.weighted_total:.1f}"
        console.print(f"Judge {escape(m_slug)} / {escape(e_slug)}: {tag}")


async def _dispatch_prepare(
    evals: list[EvalConfig],
    ctx: AdapterContext,
) -> list[PrepareSummary]:
    summaries: list[PrepareSummary] = []
    for ev in evals:
        adapter = get_adapter(ev.kind)
        summaries.append(await adapter.prepare(ev, ctx))
    return summaries


async def _dispatch_run(
    evals: list[EvalConfig],
    models: list[ModelSpec],
    ctx: AdapterContext,
) -> list[tuple[RunResult, bool]]:
    results: list[tuple[RunResult, bool]] = []
    for kind, group in _group_by_kind(evals).items():
        results.extend(await get_adapter(kind).run_matrix(group, models, ctx))
    return results


async def _dispatch_verify(
    evals: list[EvalConfig],
    models: list[ModelSpec],
    ctx: AdapterContext,
) -> list[tuple[str, str, VerifyResult, bool]]:
    results: list[tuple[str, str, VerifyResult, bool]] = []
    for kind, group in _group_by_kind(evals).items():
        results.extend(await get_adapter(kind).verify_matrix(group, models, ctx))
    return results


async def _dispatch_judge(
    evals: list[EvalConfig],
    models: list[ModelSpec],
    ctx: AdapterContext,
) -> list[tuple[str, str, JudgeResult, bool]]:
    results: list[tuple[str, str, JudgeResult, bool]] = []
    for kind, group in _group_by_kind(evals).items():
        results.extend(await get_adapter(kind).judge_matrix(group, models, ctx))
    return results


@app.command()
def validate(
    config: ConfigOption = Path("config/models.yaml"),
    evals_dir: EvalsDirOption = Path("evals"),
    output_dir: OutputDirOption = Path("output"),
    omp_bin: OmpBinOption = "omp",
    no_sandbox: NoSandboxOption = False,
) -> None:
    """Validate configs, omp model catalog, and adapter prerequisites."""
    with _cli_error_guard():
        cfg = load_benchmark_config(config)
        evals = load_all_evals(evals_dir)
        backend = _resolve_cli_sandbox(cfg, no_sandbox=no_sandbox)
        deny_paths = _build_deny_paths(config, evals_dir, output_dir)
        _run_validate(
            cfg,
            evals,
            omp_bin,
            sandbox=backend,
            deny_paths=deny_paths,
            evals_dir=evals_dir,
            output_dir=output_dir,
        )
        console.print(f"Loaded {len(cfg.models)} model(s) and {len(evals)} eval(s).")


@app.command()
def prepare(
    config: ConfigOption = Path("config/models.yaml"),
    evals_dir: EvalsDirOption = Path("evals"),
    output_dir: OutputDirOption = Path("output"),
    evals: EvalsOption = None,
    subset: SubsetOption = None,
    tasks: TasksOption = None,
    sectors: SectorsOption = None,
    force: Annotated[bool, typer.Option("--force", help="Re-capture existing references")] = False,
) -> None:
    """Prepare shared datasets, references, and candidate toolchains into output/."""
    with _cli_error_guard():
        cfg, _, sel_evals = _load_selected(config, evals_dir, None, evals)
        task_filter = _build_task_filter(subset, tasks, sectors)
        _warn_unused_task_filter(sel_evals, task_filter)
        ctx = AdapterContext(
            config=cfg,
            output_dir=output_dir,
            references_root=output_dir,
            evals_dir=evals_dir,
            force=force,
            task_filter=task_filter,
        )
        summaries = asyncio.run(_dispatch_prepare(sel_evals, ctx))
        _print_prepare_summary(summaries)


@app.command()
def run(
    config: ConfigOption = Path("config/models.yaml"),
    evals_dir: EvalsDirOption = Path("evals"),
    output_dir: OutputDirOption = Path("output"),
    trial: TrialOption = None,
    models: ModelsOption = None,
    evals: EvalsOption = None,
    subset: SubsetOption = None,
    tasks: TasksOption = None,
    sectors: SectorsOption = None,
    concurrency: ConcurrencyOption = None,
    force: Annotated[bool, typer.Option("--force", help="Re-run completed candidates")] = False,
    omp_bin: OmpBinOption = "omp",
    no_sandbox: NoSandboxOption = False,
) -> None:
    """Execute model x evaluation matrix under sterile omp isolation."""
    with _cli_error_guard():
        cfg, sel_models, sel_evals = _load_selected(config, evals_dir, models, evals)
        task_filter = _build_task_filter(subset, tasks, sectors)
        _warn_unused_task_filter(sel_evals, task_filter)
        backend = _resolve_cli_sandbox(cfg, no_sandbox=no_sandbox)
        deny_paths = _build_deny_paths(config, evals_dir, output_dir)
        trial_id, trial_dir = resolve_trial_dir(output_dir, trial, create_new=True)
        console.print(f"Trial [bold]{escape(trial_id)}[/bold] ({escape(str(trial_dir))})")
        ctx = AdapterContext(
            config=cfg,
            output_dir=trial_dir,
            references_root=output_dir,
            evals_dir=evals_dir,
            trial_id=trial_id,
            omp_bin=omp_bin,
            concurrency=concurrency,
            force=force,
            sandbox=backend,
            sandbox_cfg=cfg.sandbox,
            deny_paths=deny_paths,
            task_filter=task_filter,
        )
        results = asyncio.run(_dispatch_run(sel_evals, sel_models, ctx))
        _print_run_summary(results, trial_id=trial_id)


@app.command()
def verify(
    config: ConfigOption = Path("config/models.yaml"),
    evals_dir: EvalsDirOption = Path("evals"),
    output_dir: OutputDirOption = Path("output"),
    trial: TrialOption = None,
    models: ModelsOption = None,
    evals: EvalsOption = None,
    subset: SubsetOption = None,
    tasks: TasksOption = None,
    sectors: SectorsOption = None,
    force: Annotated[bool, typer.Option("--force", help="Re-verify completed candidates")] = False,
) -> None:
    """Verify candidate artifacts and render visual previews."""
    with _cli_error_guard():
        cfg, sel_models, sel_evals = _load_selected(config, evals_dir, models, evals)
        task_filter = _build_task_filter(subset, tasks, sectors)
        _warn_unused_task_filter(sel_evals, task_filter)
        trial_id, trial_dir = resolve_trial_dir(output_dir, trial, create_new=False)
        console.print(f"Trial [bold]{escape(trial_id)}[/bold] ({escape(str(trial_dir))})")
        ctx = AdapterContext(
            config=cfg,
            output_dir=trial_dir,
            references_root=output_dir,
            evals_dir=evals_dir,
            trial_id=trial_id,
            force=force,
            task_filter=task_filter,
        )
        results = asyncio.run(_dispatch_verify(sel_evals, sel_models, ctx))
        _print_verify_summary(results)


@app.command()
def judge(
    config: ConfigOption = Path("config/models.yaml"),
    evals_dir: EvalsDirOption = Path("evals"),
    output_dir: OutputDirOption = Path("output"),
    trial: TrialOption = None,
    models: ModelsOption = None,
    evals: EvalsOption = None,
    subset: SubsetOption = None,
    tasks: TasksOption = None,
    sectors: SectorsOption = None,
    concurrency: ConcurrencyOption = None,
    force: Annotated[bool, typer.Option("--force", help="Re-judge verified candidates")] = False,
    omp_bin: OmpBinOption = "omp",
    no_sandbox: NoSandboxOption = False,
) -> None:
    """Run blind multimodal LLM-as-a-Judge scoring."""
    with _cli_error_guard():
        cfg, sel_models, sel_evals = _load_selected(config, evals_dir, models, evals)
        task_filter = _build_task_filter(subset, tasks, sectors)
        _warn_unused_task_filter(sel_evals, task_filter)
        backend = _resolve_cli_sandbox(cfg, no_sandbox=no_sandbox)
        deny_paths = _build_deny_paths(config, evals_dir, output_dir)
        trial_id, trial_dir = resolve_trial_dir(output_dir, trial, create_new=False)
        console.print(f"Trial [bold]{escape(trial_id)}[/bold] ({escape(str(trial_dir))})")
        ctx = AdapterContext(
            config=cfg,
            output_dir=trial_dir,
            references_root=output_dir,
            evals_dir=evals_dir,
            trial_id=trial_id,
            omp_bin=omp_bin,
            concurrency=concurrency,
            force=force,
            sandbox=backend,
            sandbox_cfg=cfg.sandbox,
            deny_paths=deny_paths,
            task_filter=task_filter,
        )
        results = asyncio.run(_dispatch_judge(sel_evals, sel_models, ctx))
        _print_judge_summary(results)


@app.command()
def report(
    config: ConfigOption = Path("config/models.yaml"),
    evals_dir: EvalsDirOption = Path("evals"),
    output_dir: OutputDirOption = Path("output"),
    trial: TrialOption = None,
    models: ModelsOption = None,
    evals: EvalsOption = None,
    subset: SubsetOption = None,
    tasks: TasksOption = None,
    sectors: SectorsOption = None,
) -> None:
    """Generate summary.json, leaderboard.md, and standalone report.html."""
    with _cli_error_guard():
        cfg, sel_models, sel_evals = _load_selected(config, evals_dir, models, evals)
        task_filter = _build_task_filter(subset, tasks, sectors)
        _warn_unused_task_filter(sel_evals, task_filter)
        trial_id, trial_dir = resolve_trial_dir(output_dir, trial, create_new=False)
        summary_p, md_p, html_p = generate_reports(
            cfg, sel_evals, trial_dir, models=sel_models, trial_id=trial_id
        )
        console.print(
            f"Reports written (Trial [bold]{escape(trial_id)}[/bold]):\n"
            f"- {escape(str(summary_p))}\n"
            f"- {escape(str(md_p))}\n"
            f"- {escape(str(html_p))}"
        )


async def _run_all_stages(
    cfg: BenchmarkConfig,
    sel_models: list[ModelSpec],
    sel_evals: list[EvalConfig],
    output_dir: Path,
    trial: str | None,
    concurrency: int | None,
    omp_bin: str,
    force: bool,
    *,
    sandbox: SandboxBackend,
    deny_paths: tuple[Path, ...],
    evals_dir: Path,
    task_filter: TaskFilter,
) -> tuple[str, Path]:
    prep_ctx = AdapterContext(
        config=cfg,
        output_dir=output_dir,
        references_root=output_dir,
        evals_dir=evals_dir,
        force=force,
        task_filter=task_filter,
    )
    prep_res = await _dispatch_prepare(sel_evals, prep_ctx)
    _print_prepare_summary(prep_res)

    trial_id, trial_dir = resolve_trial_dir(output_dir, trial, create_new=True)
    console.print(f"Trial [bold]{escape(trial_id)}[/bold] ({escape(str(trial_dir))})")
    trial_ctx = AdapterContext(
        config=cfg,
        output_dir=trial_dir,
        references_root=output_dir,
        evals_dir=evals_dir,
        trial_id=trial_id,
        omp_bin=omp_bin,
        concurrency=concurrency,
        force=force,
        sandbox=sandbox,
        sandbox_cfg=cfg.sandbox,
        deny_paths=deny_paths,
        task_filter=task_filter,
    )
    run_res = await _dispatch_run(sel_evals, sel_models, trial_ctx)
    _print_run_summary(run_res, trial_id=trial_id)
    verify_res = await _dispatch_verify(sel_evals, sel_models, trial_ctx)
    _print_verify_summary(verify_res)
    judge_res = await _dispatch_judge(sel_evals, sel_models, trial_ctx)
    _print_judge_summary(judge_res)
    return trial_id, trial_dir


@app.command("all")
def run_all(
    config: ConfigOption = Path("config/models.yaml"),
    evals_dir: EvalsDirOption = Path("evals"),
    output_dir: OutputDirOption = Path("output"),
    trial: TrialOption = None,
    models: ModelsOption = None,
    evals: EvalsOption = None,
    subset: SubsetOption = None,
    tasks: TasksOption = None,
    sectors: SectorsOption = None,
    concurrency: ConcurrencyOption = None,
    force: Annotated[bool, typer.Option("--force", help="Force re-run all stages")] = False,
    omp_bin: OmpBinOption = "omp",
    no_sandbox: NoSandboxOption = False,
) -> None:
    """Run validate -> prepare -> run -> verify -> judge -> report end-to-end."""
    with _cli_error_guard():
        cfg, sel_models, sel_evals = _load_selected(config, evals_dir, models, evals)
        task_filter = _build_task_filter(subset, tasks, sectors)
        _warn_unused_task_filter(sel_evals, task_filter)
        validate_trial_selector(output_dir, trial)
        backend = _resolve_cli_sandbox(cfg, no_sandbox=no_sandbox)
        deny_paths = _build_deny_paths(config, evals_dir, output_dir)
        _run_validate(
            cfg.model_copy(update={"models": sel_models}),
            sel_evals,
            omp_bin,
            sandbox=backend,
            deny_paths=deny_paths,
            evals_dir=evals_dir,
            output_dir=output_dir,
        )
        trial_id, trial_dir = asyncio.run(
            _run_all_stages(
                cfg=cfg,
                sel_models=sel_models,
                sel_evals=sel_evals,
                output_dir=output_dir,
                trial=trial,
                concurrency=concurrency,
                omp_bin=omp_bin,
                force=force,
                sandbox=backend,
                deny_paths=deny_paths,
                evals_dir=evals_dir,
                task_filter=task_filter,
            )
        )
        summary_p, md_p, html_p = generate_reports(
            cfg, sel_evals, trial_dir, models=sel_models, trial_id=trial_id
        )
        console.print(
            f"[green]All stages complete (Trial {escape(trial_id)}).[/green]\n"
            f"- {escape(str(summary_p))}\n"
            f"- {escape(str(md_p))}\n"
            f"- {escape(str(html_p))}"
        )


if __name__ == "__main__":
    app()
```

- [ ] **Step 5: Run tests and ruff check**

Run:
```bash
uv run pytest tests/test_config.py tests/test_adapters_and_config.py tests/test_e2e_pipeline.py -v && uv run ruff check src tests
```
Expected: All tests pass (including `tests/test_e2e_pipeline.py` monkeypatch tests) and `ruff` reports zero issues.

- [ ] **Step 6: Commit**

```bash
git add src/fair_eval/cli.py evals/gdpval/eval.yaml evals/gdpval/subsets/stratified-18.yaml tests/test_config.py tests/test_adapters_and_config.py
git commit -m "feat: wire EvalAdapter dispatch in CLI and add evals/gdpval stratified-18 suite"
```

---

### Task 8: Suite Reporting (`reporter.py`, `report.html.j2`), End-to-End Mock Pipeline Test & `README.md`

**Files:**
- Modify: `src/fair_eval/reporter.py:49-381`
- Modify: `src/fair_eval/templates/report.html.j2:120-210`
- Modify: `tests/test_gdpval_adapter.py`
- Modify: `README.md`

**Interfaces:**
- Consumes: `JudgeResult.suite_summary` in `.fair-eval/judge.json`; `EvalConfig`, `BenchmarkConfig`, `ModelSpec`.
- Produces:
  - `summary.json` with `suite_summary` under `by_eval[eval_slug][i]`
  - `leaderboard.md` with single column per suite eval + `## Suite Breakdown: <eval-slug>` sector table
  - `report.html` with Sector Score Matrix + Per-Task `<details>` accordion inside `#pane-<eval-slug>`

- [ ] **Step 1: Append failing reporter and E2E mock pipeline tests to `tests/test_gdpval_adapter.py`**

Append to `tests/test_gdpval_adapter.py`:

```python
def test_gdpval_suite_reporting_markdown_summary_and_html_drilldown(tmp_path: Path):
    from fair_eval.reporter import generate_reports

    trial_dir = tmp_path / "output" / "001"
    meta_dir = trial_dir / "m-alpha" / "gdpval" / ".fair-eval"
    meta_dir.mkdir(parents=True)
    (meta_dir / "run.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "model_slug": "m-alpha",
                "model_id": "prov/alpha",
                "eval_slug": "gdpval",
                "status": "ok",
                "exit_code": 0,
                "started_at": "2026-12-16T10:00:00+08:00",
                "finished_at": "2026-12-16T10:05:00+08:00",
                "duration_sec": 30.0,
                "usage": {"total_tokens": 500},
                "cost_usd": 0.25,
                "files_created": ["tasks/t1/deliverables/out.xlsx"],
                "command_args": [],
            }
        ),
        encoding="utf-8",
    )
    (meta_dir / "verify.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "profile": "gdpval_deliverables",
                "verified_at": "2026-12-16T10:06:00+08:00",
                "expected_html_count": 2,
                "found_html_count": 1,
                "keyword_matches": {},
                "passed": True,
                "summary_errors": [],
                "pages": [],
                "suite_verify": {"task_count": 2, "passed_tasks": 2, "selected_task_ids": ["t1", "t2"]},
            }
        ),
        encoding="utf-8",
    )
    (meta_dir / "judge.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "judged_at": "2026-12-16T10:07:00+08:00",
                "judge_count": 2,
                "judges": [],
                "scores": [],
                "weighted_total": 82.5,
                "score_std": 2.5,
                "score_spread": 5.0,
                "suite_summary": {
                    "subset": "stratified-18",
                    "selected_task_ids": ["t1", "t2"],
                    "task_count": 2,
                    "completed_tasks": 2,
                    "zero_deliverable_tasks": 0,
                    "by_sector": {
                        "Finance <script>alert(1)</script>": {
                            "mean_score": 90.0,
                            "score_std": 0.0,
                            "task_count": 1,
                            "completed_tasks": 1,
                            "zero_deliverable_tasks": 0,
                        },
                        "Manufacturing": {
                            "mean_score": 75.0,
                            "score_std": 0.0,
                            "task_count": 1,
                            "completed_tasks": 1,
                            "zero_deliverable_tasks": 0,
                        },
                    },
                    "by_occupation": {},
                    "tasks": [
                        {
                            "task_id": "t1",
                            "sector": "Finance <script>alert(1)</script>",
                            "occupation": "Analysts",
                            "run_status": "ok",
                            "verify_passed": True,
                            "score": 90.0,
                            "score_std": 2.0,
                            "rubric_met": 3,
                            "rubric_total": 4,
                            "deliverable_links": [
                                {
                                    "label": "deliverables/out.xlsx",
                                    "href": "../m-alpha/gdpval/tasks/t1/deliverables/out.xlsx",
                                }
                            ],
                            "render_links": [
                                {
                                    "label": "out.xlsx (p1)",
                                    "href": "../m-alpha/gdpval/tasks/t1/.fair-eval/renders/out-p01.png",
                                }
                            ],
                        },
                        {
                            "task_id": "t2",
                            "sector": "Manufacturing",
                            "occupation": "Managers",
                            "run_status": "ok",
                            "verify_passed": True,
                            "score": 75.0,
                            "score_std": 3.0,
                            "rubric_met": 2,
                            "rubric_total": 3,
                            "deliverable_links": [],
                            "render_links": [],
                        },
                    ],
                },
            }
        ),
        encoding="utf-8",
    )

    cfg = BenchmarkConfig(
        judges=[
            JudgeConfig(slug="j1", model="prov/j1"),
            JudgeConfig(slug="j2", model="prov/j2"),
        ],
        models=[ModelSpec(slug="m-alpha", model="prov/alpha", thinking="high")],
    )
    ev = EvalConfig(kind="gdpval", slug="gdpval", title="GDPval-AA", tools=["read"])

    summary_p, md_p, html_p = generate_reports(cfg, [ev], trial_dir, trial_id="001")
    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    assert summary["by_eval"]["gdpval"][0]["suite_summary"]["subset"] == "stratified-18"

    md_text = md_p.read_text(encoding="utf-8")
    assert "| Rank | Model | Thinking | Avg Score | gdpval | Verify |" in md_text
    assert "## Suite Breakdown: gdpval" in md_text
    assert "Manufacturing" in md_text
    assert md_text.index("## Suite Breakdown: gdpval") < md_text.index("## Failures & Anomalies")

    html_text = html_p.read_text(encoding="utf-8")
    assert "<script>alert(1)</script>" not in html_text
    assert "Task Breakdown (2/2 tasks)" in html_text
    assert "../m-alpha/gdpval/tasks/t1/deliverables/out.xlsx" in html_text
    assert "openModal(this.src)" in html_text


def test_gdpval_cli_end_to_end_mock_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from typer.testing import CliRunner

    from fair_eval.cli import app

    snap_dir = _create_mock_hf_snapshot(tmp_path / "hf-snap")
    evals_dir = tmp_path / "evals"
    gdp_dir = evals_dir / "gdpval"
    gdp_dir.mkdir(parents=True)
    (gdp_dir / "eval.yaml").write_text(
        f"""
kind: "gdpval"
slug: "gdpval"
title: "GDPval Mock"
tools: ["read", "write", "bash"]
gdpval:
  default_subset: "full"
  candidate_venv_dir: "{tmp_path / 'cand-venv'}"
""",
        encoding="utf-8",
    )

    venv_dir = tmp_path / "cand-venv"
    (venv_dir / "bin").mkdir(parents=True)
    (venv_dir / "bin" / "python3").write_text("#!/bin/sh\n", encoding="utf-8")
    (venv_dir / ".fair-eval-venv.json").write_text(
        json.dumps(
            {
                "packages": [
                    "openpyxl",
                    "python-docx",
                    "python-pptx",
                    "pypdf",
                    "reportlab",
                    "pandas",
                    "matplotlib",
                    "pillow",
                ]
            }
        ),
        encoding="utf-8",
    )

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
models:
  - slug: "model-ok"
    model: "mock/ok"
    thinking: "high"
""",
        encoding="utf-8",
    )

    mock_omp = tmp_path / "omp"
    mock_omp.write_text(
        """#!/usr/bin/env python3
import json, openpyxl, pathlib, sys
args = sys.argv[1:]
if args[:2] == ["models", "--json"]:
    print(json.dumps({"models": [
        {"selector": "mock/ok", "id": "ok", "thinking": ["high"]},
        {"selector": "mock/judge", "id": "judge", "thinking": ["high"]},
    ]}))
    sys.exit(0)
if args[:1] == ["--version"]:
    print("omp/mock-1.0")
    sys.exit(0)
model = next(a.split("=", 1)[1] for a in args if a.startswith("--model="))
cwd = pathlib.Path(next(a.split("=", 1)[1] for a in args if a.startswith("--cwd=")))
sess = pathlib.Path(next(a.split("=", 1)[1] for a in args if a.startswith("--session-dir=")))
sess.mkdir(parents=True, exist_ok=True)
(sess / "s.jsonl").write_text("{}\\n", encoding="utf-8")
prompt = args[-1]

if model == "mock/judge":
    assert "model-ok" not in prompt
    cid = "Candidate-" + prompt.split("Candidate-")[1].split()[0].strip(".,:")
    verify_sum = json.loads((cwd / "verify_summary.json").read_text(encoding="utf-8"))
    if verify_sum["task_id"] == "task-fin-001":
        criteria = [
            {"item_id": "r-fin-1", "met": True, "evidence": "Found 1200"},
            {"item_id": "r-fin-2", "met": False, "evidence": "Currency ok"},
        ]
    else:
        criteria = [{"item_id": "r-mfg-1", "met": True, "evidence": "Clear memo"}]
    print(json.dumps({
        "type": "yield",
        "data": {
            "candidate_id": cid,
            "criteria": criteria,
            "strengths": ["complete"],
            "weaknesses": [],
            "overall_comment": "good",
        },
        "cost_usd": 0.01,
    }))
    sys.exit(0)

if "task-fin-001" in prompt:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws["A1"] = "Q1 Revenue"
    ws["B1"] = 1200
    wb.save(cwd / "deliverables" / "report.xlsx")
else:
    (cwd / "deliverables" / "memo.txt").write_text("Executive memo", encoding="utf-8")
print(json.dumps({"type": "result", "cost_usd": 0.05, "usage": {"total_tokens": 120}}))
sys.exit(0)
""",
        encoding="utf-8",
    )
    mock_omp.chmod(mock_omp.stat().st_mode | stat.S_IEXEC)

    monkeypatch.setattr(
        "fair_eval.adapters.gdpval._snapshot_download",
        lambda **kwargs: str(snap_dir),
    )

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
    summary = json.loads((out_dir / "001" / "_reports" / "summary.json").read_text(encoding="utf-8"))
    assert summary["leaderboard"][0]["avg_score"] == 100.0
    assert (out_dir / "001" / "_reports" / "leaderboard.md").exists()
    assert (out_dir / "001" / "_reports" / "report.html").exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run:
```bash
uv run pytest tests/test_gdpval_adapter.py::test_gdpval_suite_reporting_markdown_summary_and_html_drilldown -v
```
Expected: FAIL (`Suite Breakdown: gdpval` and `Task Breakdown` missing).

- [ ] **Step 3: Implement suite breakdown reporting in `src/fair_eval/reporter.py` and `src/fair_eval/templates/report.html.j2`**

In `src/fair_eval/reporter.py`:
1. In `_collect_pair_artifacts`, read `suite_summary = judge_data.get("suite_summary") if judge_data else None` and include `"suite_summary": suite_summary` in `entry`.
2. In `_build_markdown`, right before `md_lines.extend(["", "## Failures & Anomalies", ""])`, add suite breakdown sections:

```python
    for ev in evals:
        items = by_eval.get(ev.slug, [])
        suite_entries = [it for it in items if isinstance(it.get("suite_summary"), dict)]
        if not suite_entries:
            continue
        sectors = sorted(
            {
                sec
                for it in suite_entries
                for sec in (it["suite_summary"].get("by_sector") or {}).keys()
            }
        )
        if not sectors:
            continue
        md_lines.extend(["", f"## Suite Breakdown: {ev.slug}", ""])
        s_headers = ["Model", *sectors, "Zero-Deliv"]
        md_lines.append("| " + " | ".join(s_headers) + " |")
        md_lines.append("| " + " | ".join(["---"] * len(s_headers)) + " |")
        for it in suite_entries:
            ss = it["suite_summary"]
            by_sec = ss.get("by_sector") or {}
            cells = [it["model_slug"]]
            for sec in sectors:
                sec_info = by_sec.get(sec) or {}
                m_sc = _as_float(sec_info.get("mean_score"))
                comp = sec_info.get("completed_tasks", 0)
                tot = sec_info.get("task_count", 0)
                cells.append(f"{m_sc:.1f} ({comp}/{tot})" if m_sc is not None else f"N/A ({comp}/{tot})")
            cells.append(str(ss.get("zero_deliverable_tasks", 0)))
            md_lines.append("| " + " | ".join(cells) + " |")
```

In `src/fair_eval/templates/report.html.j2`, inside `<div class="eval-pane ..." id="pane-{{ ev.slug }}">` right before `<div class="grid">`:

```jinja2
      {% set suite_items = by_eval[ev.slug] | selectattr('suite_summary') | list %}
      {% if suite_items %}
        {% set ns = namespace(sectors=[]) %}
        {% for sit in suite_items %}
          {% for sec_name in (sit.suite_summary.by_sector or {}).keys() %}
            {% if sec_name not in ns.sectors %}
              {% set ns.sectors = ns.sectors + [sec_name] %}
            {% endif %}
          {% endfor %}
        {% endfor %}
        {% set sorted_sectors = ns.sectors | sort %}
        {% if sorted_sectors %}
        <div style="margin-bottom: 18px; overflow-x: auto;">
          <h3 style="margin: 0 0 8px; font-size: 15px;">Sector Score Matrix</h3>
          <table>
            <thead>
              <tr>
                <th>Model</th>
                {% for sec in sorted_sectors %}<th>{{ sec }}</th>{% endfor %}
                <th>Zero-Deliv</th>
              </tr>
            </thead>
            <tbody>
              {% for sit in suite_items %}
              <tr>
                <td><strong>{{ sit.model_slug }}</strong></td>
                {% for sec in sorted_sectors %}
                  {% set sec_info = (sit.suite_summary.by_sector or {}).get(sec) %}
                  <td>
                    {% if sec_info and sec_info.mean_score is not none %}
                      <strong>{{ '%.1f'|format(sec_info.mean_score) }}</strong>
                      <small style="color:var(--muted)">({{ sec_info.completed_tasks }}/{{ sec_info.task_count }})</small>
                    {% elif sec_info %}
                      N/A <small style="color:var(--muted)">({{ sec_info.completed_tasks }}/{{ sec_info.task_count }})</small>
                    {% else %}
                      -
                    {% endif %}
                  </td>
                {% endfor %}
                <td>{{ sit.suite_summary.zero_deliverable_tasks or 0 }}</td>
              </tr>
              {% endfor %}
            </tbody>
          </table>
        </div>
        {% endif %}
      {% endif %}
```

And inside each `.card` in `report.html.j2` (right before `</details>` or as a dedicated `<details>` block when `item.suite_summary` is present):

```jinja2
          {% if item.suite_summary and item.suite_summary.tasks %}
          <details>
            <summary>Task Breakdown ({{ item.suite_summary.completed_tasks }}/{{ item.suite_summary.task_count }} tasks)</summary>
            {% for t in item.suite_summary.tasks %}
            <div style="border-top:1px solid var(--border); padding:8px 0; margin-top:6px;">
              <div style="display:flex; justify-content:space-between; gap:8px;">
                <div>
                  <code>{{ t.task_id }}</code>
                  <span style="color:var(--muted); font-size:12px;">· {{ t.sector }} / {{ t.occupation }}</span>
                </div>
                <div>
                  {% if t.score is not none %}
                    <strong>{{ '%.1f'|format(t.score) }}/100</strong>
                    {% if t.score_std is not none and item.judge_count > 1 %}
                      <small style="color:var(--muted)">(±{{ '%.1f'|format(t.score_std) }})</small>
                    {% endif %}
                  {% else %}
                    <strong>N/A</strong>
                  {% endif %}
                  <small style="color:var(--muted)">· rubric {{ t.rubric_met }}/{{ t.rubric_total }}</small>
                </div>
              </div>
              {% if t.deliverable_links %}
              <div class="links">
                {% for dlink in t.deliverable_links %}
                  <a href="{{ dlink.href }}" target="_blank" rel="noopener">{{ dlink.label }}</a>
                {% endfor %}
              </div>
              {% endif %}
              {% if t.render_links %}
              <div class="shots">
                {% for rlink in t.render_links %}
                <div class="shot">
                  <img src="{{ rlink.href }}" alt="{{ rlink.label }}" onclick="openModal(this.src)">
                  <span>{{ rlink.label }}</span>
                </div>
                {% endfor %}
              </div>
              {% endif %}
            </div>
            {% endfor %}
          </details>
          {% endif %}
```

- [ ] **Step 4: Update `README.md` with `EvalAdapter` and GDPval-AA documentation**

Append Section `## 8. EvalAdapter & GDPval-AA Suite` (and note `--subset`, `--tasks`, `--sectors` in Section 3) in `README.md`:

```markdown
---

## 8. EvalAdapter & GDPval-AA Suite

`fair-eval` dispatches evaluation stages (`validate`, `prepare`, `run`, `verify`, `judge`) through `EvalAdapter` keyed by `eval.yaml` `kind`:

- `kind: "omp_html"` (default): single-task HTML/Playwright evaluations (`arcade-games`, `opencode-go-chart`).
- `kind: "gdpval"`: multi-task knowledge-work suite (`evals/gdpval/`) backed by [`openai/gdpval`](https://huggingface.co/datasets/openai/gdpval).

### Prerequisites & Environment

- Set `HF_HOME` before running `prepare` so the Hugging Face dataset snapshot is cached off the system volume:
  ```bash
  export HF_HOME=/Volumes/Samsung980/hf-home/
  ```
- Install LibreOffice (`soffice`) for Office-to-PDF/PNG rendering and Excel formula recalculation:
  ```bash
  brew install --cask libreoffice
  ```
- `fair-eval prepare --evals gdpval` builds `output/_datasets/gdpval/manifest.json`, extracts/renders judge-only gold references under `output/_references/gdpval/<task_id>/`, and provisions an isolated read-only Python toolchain (`~/Library/Caches/fair-eval/candidate-venv`) mounted read-only inside the Seatbelt sandbox.

### Subset & Task Filtering

By default `evals/gdpval/eval.yaml` runs `stratified-18` (9 sectors × 2 tasks = 18 tasks). Override selection on `prepare`, `run`, `verify`, `judge`, `report`, or `all`:

```bash
# Default stratified-18 subset
uv run fair-eval all --evals gdpval

# Full 220-task benchmark or specific sectors/tasks
uv run fair-eval all --evals gdpval --subset full
uv run fair-eval all --evals gdpval --sectors "Finance and Insurance,Manufacturing"
uv run fair-eval run --evals gdpval --tasks 0ed38524-a4ad-405f-9dee-7b2252659aad
```
```

- [ ] **Step 5: Run full test suite and ruff lint**

Run:
```bash
uv run pytest && uv run ruff check src tests
```
Expected: All existing and new tests pass (0 failures) and `ruff check src tests` exits with code 0.

- [ ] **Step 6: Commit**

```bash
git add src/fair_eval/reporter.py src/fair_eval/templates/report.html.j2 tests/test_gdpval_adapter.py README.md
git commit -m "feat: add GDPval suite breakdown reporting, E2E mock test, and docs"
```
