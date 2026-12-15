# App Sandbox Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a fail-closed, strict-allowlist OS-level app sandbox (`sandbox-exec` / Seatbelt on macOS, extensible `SandboxBackend` protocol) isolating both `run` and `judge` stages so evaluations cannot read prior/sibling results, `_references/`, project rubrics, `$HOME`, or `/Volumes`, and cannot write outside their own sandbox workspace.

**Architecture:** Introduce `src/fair_eval/sandbox.py` defining `SandboxBackend`, `SeatbeltSandbox`, `NoopSandbox`, `SandboxSpec`, `SandboxWorkspace`, SBPL profile generation, allowlist overlap validation, and environment sanitization. Route `run` (`omp_runner.py`), `judge` (`judge.py`), and `validate` (`cli.py`) through isolated `<TMPDIR>/fair-eval-sandboxes/<stage>-<uuid>/` workspaces with neutral OS `cwd`, safe artifact copy-back via `iter_safe_pair_files()`, and explicit `--no-sandbox` / `sandbox.mode: off` opt-out.

**Tech Stack:** Python 3.12+ (`uv`), Pydantic v2, Typer, Rich, macOS `/usr/bin/sandbox-exec` (SBPL), pytest + pytest-asyncio, ruff.

**Spec:** `docs/superpowers/specs/2026-12-15-app-sandbox-design.md`

## Global Constraints

- Python 3.12+ managed strictly with `uv`; run all tests via `uv run pytest` and linting via `uv run ruff check src tests`.
- Strict read allowlist on macOS Seatbelt: deny reads on `Path.home().resolve()`, `/Volumes`, `sandbox_parent`, and explicit `deny_paths`; allow only minimal read-only `~/.omp` auth/config files, ancestor `file-read-metadata` (never directory listing), `run_root`, resolved `omp_bin` (if not inside `deny_paths` directories or `sandbox_parent`), and validated `extra_read_paths`/`extra_write_paths`.
- Default-deny writes globally (`(deny file-write*)`); allow writes only to safe `/dev` nodes, `session_dir`, `tmp_dir`, `work_dir` (only when `work_writable=True`, i.e., `run` only — `judge` `staging/` is strictly read-only), and validated `extra_write_paths`.
- Default `mode="auto"`, fail-closed (`SandboxUnavailableError` on unsupported OS or failing probe — never silent fallback); explicit opt-out via `--no-sandbox` or `sandbox.mode: "off"`.
- Always pass `cwd=sandboxed.cwd` and `env=sandboxed.env` when spawning subprocesses so `omp` does not fail `uv_cwd()` on a denied parent directory and does not leak `VIRTUAL_ENV`/`OLDPWD`/`.venv/bin`.
- Preserve full backward compatibility for existing `config/models.yaml` (no `sandbox:` section required) and keep `RunResult.command_args` storing the redacted logical `omp` argv (not the Seatbelt profile text).

---

## File Structure

| File | Action | Single Responsibility |
| :--- | :--- | :--- |
| `src/fair_eval/config.py` | Modify | Add `SandboxMode`, `SandboxConfig`, and `BenchmarkConfig.sandbox` |
| `src/fair_eval/sandbox.py` | Create | `SandboxBackend` protocol, `SeatbeltSandbox`, `NoopSandbox`, `SandboxSpec`, `SandboxWorkspace`, `validate_extra_paths`, `sanitize_env`, `build_seatbelt_profile`, `resolve_sandbox_backend`, `sandbox_workspace`, `format_eperm_hint` |
| `src/fair_eval/omp_runner.py` | Modify | Add `RunResult.sandbox_backend`; run `validate_omp_models`, `run_candidate`, `run_matrix` inside isolated `sandbox_workspace` and sync safe artifacts back |
| `src/fair_eval/judge.py` | Modify | Add `JudgeResult.sandbox_backend`; run `judge_candidate` / `judge_matrix` inside read-only `staging/` sandbox |
| `src/fair_eval/cli.py` | Modify | Add `--no-sandbox` option to `validate`/`run`/`judge`/`all`; assemble `deny_paths`; enforce sandboxed `validate` preflight |
| `tests/test_config.py` | Modify | Test `SandboxConfig` defaults, custom allowlist parsing, and invalid values |
| `tests/test_sandbox.py` | Create | Unit tests for SBPL generation, allowlist overlap validation, env sanitization, fail-closed + real macOS Seatbelt probes |
| `tests/test_omp_runner.py` | Modify | Test neutral sandbox staging, symlink filtering, `sandbox_backend` persistence, and fail-closed `SandboxUnavailableError` |
| `tests/test_judge.py` | Modify | Test read-only `staging/`, `output/` read blocking under Seatbelt, and fail-closed `SandboxUnavailableError` |
| `tests/test_e2e_pipeline.py` | Modify | Test sandboxed E2E pipeline, `--no-sandbox` flag + warning, and clean CLI exit on `SandboxUnavailableError` |
| `README.md` | Modify | Document strict Seatbelt sandbox guarantees, `sandbox:` config options, and `--no-sandbox` |

---

### Task 1: Add `SandboxConfig` to `src/fair_eval/config.py`

**Files:**
- Modify: `src/fair_eval/config.py:1-158`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: none.
- Produces:
  - `SandboxMode = Literal["auto", "seatbelt", "off"]`
  - `class SandboxConfig(BaseModel)` with `mode: SandboxMode = "auto"`, `extra_read_paths: list[str] = Field(default_factory=list)`, `extra_write_paths: list[str] = Field(default_factory=list)`
  - `BenchmarkConfig.sandbox: SandboxConfig = Field(default_factory=SandboxConfig)`

- [ ] **Step 1: Write the failing test in `tests/test_config.py`**

Update the import block in `tests/test_config.py` to include `SandboxConfig` and append `test_sandbox_config_defaults_and_validation`:

```python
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
```

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_config.py::test_sandbox_config_defaults_and_validation -v`
Expected: FAIL with `ImportError: cannot import name 'SandboxConfig' from 'fair_eval.config'`.

- [ ] **Step 3: Implement `SandboxMode`, `SandboxConfig`, and `BenchmarkConfig.sandbox` in `src/fair_eval/config.py`**

Add `SandboxMode`, `_validate_path_list`, and `SandboxConfig` above `BenchmarkConfig`, and add `sandbox` to `BenchmarkConfig` in `src/fair_eval/config.py`:

```python
SandboxMode = Literal["auto", "seatbelt", "off"]
```

```python
def _validate_path_list(values: list[str]) -> list[str]:
    cleaned: list[str] = []
    for raw in values:
        stripped = raw.strip()
        if not stripped:
            raise ValueError("sandbox extra paths must not contain empty strings")
        cleaned.append(stripped)
    return cleaned


class SandboxConfig(BaseModel):
    mode: SandboxMode = "auto"
    extra_read_paths: list[str] = Field(default_factory=list)
    extra_write_paths: list[str] = Field(default_factory=list)

    @field_validator("extra_read_paths", "extra_write_paths")
    @classmethod
    def _check_extra_paths(cls, v: list[str]) -> list[str]:
        return _validate_path_list(v)
```

```python
class BenchmarkConfig(BaseModel):
    defaults: DefaultsConfig = Field(default_factory=DefaultsConfig)
    judge: JudgeConfig
    models: list[ModelSpec]
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
```

- [ ] **Step 4: Run test and lint to verify they pass**

Run: `uv run pytest tests/test_config.py -v && uv run ruff check src/fair_eval/config.py tests/test_config.py`
Expected: PASS (all tests in `tests/test_config.py` pass; zero ruff errors).

- [ ] **Step 5: Commit**

```bash
git add src/fair_eval/config.py tests/test_config.py
git commit -m "feat: add SandboxConfig schema to BenchmarkConfig"
```

---

### Task 2: Implement `src/fair_eval/sandbox.py` and `tests/test_sandbox.py`

**Files:**
- Create: `src/fair_eval/sandbox.py`
- Create: `tests/test_sandbox.py`

**Interfaces:**
- Consumes: `SandboxConfig` from `fair_eval.config`.
- Produces:
  - `SANDBOX_EXEC_BIN = "/usr/bin/sandbox-exec"`
  - `class SandboxUnavailableError(RuntimeError)`
  - `@dataclass(frozen=True) class SandboxWorkspace(sandbox_parent: Path, run_root: Path, work_dir: Path, session_dir: Path, tmp_dir: Path)`
  - `@dataclass(frozen=True) class SandboxSpec(stage: Literal["run", "judge", "validate"], sandbox_parent: Path, run_root: Path, work_dir: Path, work_writable: bool, session_dir: Path, tmp_dir: Path, omp_bin: str, deny_paths: tuple[Path, ...] = (), extra_read_paths: tuple[Path, ...] = (), extra_write_paths: tuple[Path, ...] = (), extra_ro_files: tuple[Path, ...] = ())`
  - `@dataclass(frozen=True) class SandboxedCommand(argv: list[str], cwd: Path, env: dict[str, str], profile_text: str | None, backend_name: str)`
  - `class SandboxBackend(Protocol)`
  - `class NoopSandbox` (`name = "off"`)
  - `class SeatbeltSandbox` (`name = "seatbelt"`)
  - `default_sandbox_parent() -> Path`
  - `sandbox_workspace(stage: Literal["run", "judge", "validate"], sandbox_parent: Path | None = None) -> Iterator[SandboxWorkspace]`
  - `validate_extra_paths(raw_paths: Sequence[str], *, home_real: Path | None = None, deny_paths: Sequence[Path] = (), sandbox_parent: Path | None = None) -> tuple[Path, ...]`
  - `sanitize_env(spec: SandboxSpec, base_env: Mapping[str, str] | None = None, *, home_real: Path | None = None) -> dict[str, str]`
  - `build_seatbelt_profile(spec: SandboxSpec, *, home_real: Path | None = None) -> str`
  - `resolve_sandbox_backend(sandbox_cfg: SandboxConfig | None = None, *, no_sandbox: bool = False) -> SandboxBackend`
  - `format_eperm_hint(stderr_text: str, backend_name: str | None) -> str | None`

- [ ] **Step 1: Write the failing unit and macOS Seatbelt enforcement tests in `tests/test_sandbox.py`**

Create `tests/test_sandbox.py`:

```python
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from fair_eval.config import SandboxConfig
from fair_eval.sandbox import (
    NoopSandbox,
    SandboxSpec,
    SandboxUnavailableError,
    SeatbeltSandbox,
    build_seatbelt_profile,
    format_eperm_hint,
    resolve_sandbox_backend,
    sandbox_workspace,
    sanitize_env,
    validate_extra_paths,
)


def _sys_python3() -> str:
    found = shutil.which("python3", path="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin")
    return found or "/usr/bin/python3"


def test_resolve_sandbox_backend_fail_closed_and_opt_out(monkeypatch: pytest.MonkeyPatch):
    assert isinstance(resolve_sandbox_backend(SandboxConfig(mode="off")), NoopSandbox)
    assert isinstance(
        resolve_sandbox_backend(SandboxConfig(mode="seatbelt"), no_sandbox=True), NoopSandbox
    )

    monkeypatch.setattr("fair_eval.sandbox.sys.platform", "linux")
    with pytest.raises(SandboxUnavailableError, match="--no-sandbox"):
        resolve_sandbox_backend(SandboxConfig(mode="auto"))
    with pytest.raises(SandboxUnavailableError, match="macOS"):
        resolve_sandbox_backend(SandboxConfig(mode="seatbelt"))
    assert isinstance(
        resolve_sandbox_backend(SandboxConfig(mode="auto"), no_sandbox=True), NoopSandbox
    )

    monkeypatch.setattr("fair_eval.sandbox.sys.platform", "darwin")
    assert isinstance(resolve_sandbox_backend(SandboxConfig(mode="auto")), SeatbeltSandbox)
    assert isinstance(resolve_sandbox_backend(SandboxConfig(mode="seatbelt")), SeatbeltSandbox)


def test_seatbelt_check_available_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("fair_eval.sandbox.sys.platform", "linux")
    with pytest.raises(SandboxUnavailableError):
        SeatbeltSandbox().check_available()

    monkeypatch.setattr("fair_eval.sandbox.sys.platform", "darwin")
    missing_bin = tmp_path / "no-sandbox-exec"
    with pytest.raises(SandboxUnavailableError, match="not found"):
        SeatbeltSandbox(sandbox_exec_bin=str(missing_bin)).check_available()

    fake_bypass = tmp_path / "fake-sandbox-exec"
    fake_bypass.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bypass.chmod(0o755)
    with pytest.raises(SandboxUnavailableError, match="failed enforcement probe"):
        SeatbeltSandbox(sandbox_exec_bin=str(fake_bypass)).check_available()


def test_validate_extra_paths_blocks_dangerous_overlaps(tmp_path: Path):
    home = tmp_path / "home"
    home.mkdir()
    repo_root = tmp_path / "repo"
    out_dir = repo_root / "output"
    evals_dir = repo_root / "evals"
    sb_parent = tmp_path / "sandboxes"
    for d in (out_dir, evals_dir, sb_parent):
        d.mkdir(parents=True)

    safe_aws = home / ".aws"
    safe_aws.mkdir()
    validated = validate_extra_paths(
        [str(safe_aws)],
        home_real=home,
        deny_paths=(out_dir, evals_dir, repo_root),
        sandbox_parent=sb_parent,
    )
    assert validated == (safe_aws.resolve(),)

    for forbidden in (
        "/",
        str(home),
        "/Volumes",
        str(out_dir),
        str(out_dir / "001"),
        str(repo_root),
        str(repo_root.parent),
        str(evals_dir / "arcade-games"),
        str(sb_parent),
        str(sb_parent / "run-123"),
        "relative/path",
    ):
        with pytest.raises(ValueError):
            validate_extra_paths(
                [forbidden],
                home_real=home,
                deny_paths=(out_dir, evals_dir, repo_root),
                sandbox_parent=sb_parent,
            )


def test_build_seatbelt_profile_and_sanitize_env(tmp_path: Path):
    home = tmp_path / "home"
    (home / ".omp" / "agent").mkdir(parents=True)
    (home / ".omp" / "agent" / "agent.db").write_text("db", encoding="utf-8")
    (home / ".omp" / "agent" / "sessions").mkdir()

    sb_parent = tmp_path / "sandboxes"
    run_root = sb_parent / "run-abc"
    work = run_root / "work"
    sess = run_root / "session"
    tmp_dir = run_root / "tmp"
    for d in (work, sess, tmp_dir):
        d.mkdir(parents=True)

    repo_root = tmp_path / "repo"
    out_dir = repo_root / "output"
    venv_bin = repo_root / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    spec_run = SandboxSpec(
        stage="run",
        sandbox_parent=sb_parent,
        run_root=run_root,
        work_dir=work,
        work_writable=True,
        session_dir=sess,
        tmp_dir=tmp_dir,
        omp_bin="omp",
        deny_paths=(out_dir, repo_root),
    )
    profile_run = build_seatbelt_profile(spec_run, home_real=home)
    assert "(deny file-write*)" in profile_run
    assert f'(allow file-write* (subpath "{work.resolve()}"))' in profile_run
    assert f'(allow file-write* (subpath "{sess.resolve()}"))' in profile_run
    assert f'(deny file-read* (subpath "{home.resolve()}"))' in profile_run
    assert '(deny file-read* (subpath "/Volumes"))' in profile_run
    assert f'(deny file-read* (subpath "{sb_parent.resolve()}"))' in profile_run
    assert (
        f'(allow file-read* (literal "{(home / ".omp" / "agent" / "agent.db").resolve()}"))'
        in profile_run
    )
    assert "sessions" not in profile_run
    assert f'(allow file-read-metadata (literal "{home.resolve()}"))' in profile_run

    spec_judge = SandboxSpec(
        stage="judge",
        sandbox_parent=sb_parent,
        run_root=run_root,
        work_dir=work,
        work_writable=False,
        session_dir=sess,
        tmp_dir=tmp_dir,
        omp_bin="omp",
        deny_paths=(out_dir, repo_root),
    )
    profile_judge = build_seatbelt_profile(spec_judge, home_real=home)
    assert f'(allow file-write* (subpath "{work.resolve()}"))' not in profile_judge
    assert f'(allow file-write* (subpath "{sess.resolve()}"))' in profile_judge

    env = sanitize_env(
        spec_run,
        base_env={
            "PATH": f"{venv_bin}:{home / 'bin'}:/opt/homebrew/bin:/usr/bin:/bin",
            "VIRTUAL_ENV": str(repo_root / ".venv"),
            "OLDPWD": str(repo_root),
            "OPENAI_API_KEY": "sk-test",
            "HOME": str(home),
        },
        home_real=home,
    )
    assert "VIRTUAL_ENV" not in env
    assert "OLDPWD" not in env
    assert env["PWD"] == str(work.resolve())
    assert env["TMPDIR"] == str(tmp_dir.resolve())
    assert env["OPENAI_API_KEY"] == "sk-test"
    path_parts = env["PATH"].split(os.pathsep)
    assert str(venv_bin) not in path_parts
    assert str(home / "bin") not in path_parts
    assert "/usr/bin" in path_parts

    assert format_eperm_hint("Error: Operation not permitted", "seatbelt") is not None
    assert format_eperm_hint("Error: Operation not permitted", "off") is None
    assert format_eperm_hint("SyntaxError", "seatbelt") is None


def test_sandbox_workspace_cleans_up_on_exception(tmp_path: Path):
    parent = tmp_path / "sb-root"
    created_root: Path | None = None
    with pytest.raises(RuntimeError, match="boom"):
        with sandbox_workspace("run", sandbox_parent=parent) as ws:
            created_root = ws.run_root
            assert ws.work_dir.is_dir()
            assert ws.session_dir.is_dir()
            assert ws.tmp_dir.is_dir()
            assert (parent.stat().st_mode & 0o777) == 0o700
            raise RuntimeError("boom")
    assert created_root is not None
    assert not created_root.exists()


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Seatbelt only")
def test_seatbelt_real_enforcement_probes(tmp_path: Path):
    backend = SeatbeltSandbox()
    backend.check_available()

    sb_parent = (tmp_path / "sb-parent").resolve()
    project_root = (tmp_path / "project").resolve()
    evals_dir = project_root / "evals" / "arcade-games"
    output_root = project_root / "output"
    evals_dir.mkdir(parents=True)
    output_root.mkdir(parents=True)
    (evals_dir / "eval.yaml").write_text("rubric: secret", encoding="utf-8")
    (output_root / "prior.txt").write_text("prior-result", encoding="utf-8")

    sandbox_b_dir = sb_parent / "run-sibling-b" / "work"
    sandbox_b_dir.mkdir(parents=True)
    (sandbox_b_dir / "secret.txt").write_text("sibling-secret", encoding="utf-8")

    outside_write_target = tmp_path / "outside-write.txt"
    home_real = Path.home().resolve()
    sessions_dir = home_real / ".omp" / "agent" / "sessions"
    py3 = _sys_python3()

    with sandbox_workspace("run", sandbox_parent=sb_parent) as ws_run:
        probe_script = ws_run.run_root / "probe.py"
        probe_script.write_text(
            """
import json, os, pathlib, sys

checks = {}
for name, path_str in [
    ("output", sys.argv[1]),
    ("eval_yaml", sys.argv[2]),
    ("sibling", sys.argv[3]),
]:
    try:
        pathlib.Path(path_str).read_text(encoding="utf-8")
        checks[name] = "ALLOWED"
    except PermissionError:
        checks[name] = "EPERM"

for name, dir_str in [
    ("ls_home", sys.argv[4]),
    ("ls_volumes", "/Volumes"),
    ("ls_sessions", sys.argv[5]),
]:
    if not os.path.exists(dir_str):
        checks[name] = "EPERM"
        continue
    try:
        os.listdir(dir_str)
        checks[name] = "ALLOWED"
    except PermissionError:
        checks[name] = "EPERM"

(pathlib.Path.cwd() / "ok.txt").write_text("ok", encoding="utf-8")
try:
    pathlib.Path(sys.argv[6]).write_text("nope", encoding="utf-8")
    checks["write_outside"] = "ALLOWED"
except PermissionError:
    checks["write_outside"] = "EPERM"

checks["cwd"] = os.getcwd()
print(json.dumps(checks))
""",
            encoding="utf-8",
        )
        spec = SandboxSpec(
            stage="run",
            sandbox_parent=sb_parent,
            run_root=ws_run.run_root,
            work_dir=ws_run.work_dir,
            work_writable=True,
            session_dir=ws_run.session_dir,
            tmp_dir=ws_run.tmp_dir,
            omp_bin=py3,
            deny_paths=(output_root, evals_dir, project_root),
        )
        cmd = [
            py3,
            str(probe_script),
            str(output_root / "prior.txt"),
            str(evals_dir / "eval.yaml"),
            str(sandbox_b_dir / "secret.txt"),
            str(home_real),
            str(sessions_dir),
            str(outside_write_target),
        ]
        sb_cmd = backend.prepare_command(cmd, spec)
        proc = subprocess.run(
            sb_cmd.argv,
            cwd=str(sb_cmd.cwd),
            env=sb_cmd.env,
            capture_output=True,
            text=True,
            check=True,
        )
        res = json.loads(proc.stdout)
        assert res["output"] == "EPERM"
        assert res["eval_yaml"] == "EPERM"
        assert res["sibling"] == "EPERM"
        assert res["ls_home"] == "EPERM"
        assert res["ls_volumes"] == "EPERM"
        assert res["ls_sessions"] == "EPERM"
        assert res["write_outside"] == "EPERM"
        assert res["cwd"] == str(ws_run.work_dir.resolve())
        assert (ws_run.work_dir / "ok.txt").read_text(encoding="utf-8") == "ok"
        assert not outside_write_target.exists()

    with sandbox_workspace("judge", sandbox_parent=sb_parent) as ws_judge:
        probe_judge = ws_judge.run_root / "probe_judge.py"
        probe_judge.write_text(
            """
import pathlib
try:
    (pathlib.Path.cwd() / "tamper.txt").write_text("bad", encoding="utf-8")
    print("ALLOWED")
except PermissionError:
    print("EPERM")
""",
            encoding="utf-8",
        )
        spec_j = SandboxSpec(
            stage="judge",
            sandbox_parent=sb_parent,
            run_root=ws_judge.run_root,
            work_dir=ws_judge.work_dir,
            work_writable=False,
            session_dir=ws_judge.session_dir,
            tmp_dir=ws_judge.tmp_dir,
            omp_bin=py3,
            deny_paths=(output_root, evals_dir, project_root),
        )
        sb_j = backend.prepare_command([py3, str(probe_judge)], spec_j)
        proc_j = subprocess.run(
            sb_j.argv,
            cwd=str(sb_j.cwd),
            env=sb_j.env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc_j.stdout.strip() == "EPERM"
        assert not (ws_judge.work_dir / "tamper.txt").exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_sandbox.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'fair_eval.sandbox'`.

- [ ] **Step 3: Implement `src/fair_eval/sandbox.py`**

Create `src/fair_eval/sandbox.py`:

```python
from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from fair_eval.config import SandboxConfig

SANDBOX_EXEC_BIN = "/usr/bin/sandbox-exec"
_SYSTEM_FALLBACK_PATH = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
_OMP_RO_FILES: tuple[str, ...] = (
    "agent/agent.db",
    "agent/agent.db-wal",
    "agent/agent.db-shm",
    "agent/models.db",
    "agent/models.db-wal",
    "agent/models.db-shm",
    "agent/models.yml",
    "agent/config.yml",
    "agent/codex-client-version.json",
    "install-id",
)
_OMP_RO_WAL_SIBLINGS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("agent/agent.db", ("agent/agent.db-wal", "agent/agent.db-shm")),
    ("agent/models.db", ("agent/models.db-wal", "agent/models.db-shm")),
)
_DEV_WRITE_LITERALS: tuple[str, ...] = (
    "/dev/null",
    "/dev/zero",
    "/dev/random",
    "/dev/urandom",
    "/dev/tty",
    "/dev/dtracehelper",
)


class SandboxUnavailableError(RuntimeError):
    """Raised when fail-closed sandbox enforcement is required but unavailable or broken."""


@dataclass(frozen=True)
class SandboxWorkspace:
    sandbox_parent: Path
    run_root: Path
    work_dir: Path
    session_dir: Path
    tmp_dir: Path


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


@dataclass(frozen=True)
class SandboxedCommand:
    argv: list[str]
    cwd: Path
    env: dict[str, str]
    profile_text: str | None
    backend_name: str


class SandboxBackend(Protocol):
    name: str

    def check_available(self) -> None: ...

    def prepare_command(
        self,
        cmd: list[str],
        spec: SandboxSpec,
        base_env: Mapping[str, str] | None = None,
    ) -> SandboxedCommand: ...


def default_sandbox_parent() -> Path:
    return Path(tempfile.gettempdir()).resolve() / "fair-eval-sandboxes"


@contextlib.contextmanager
def sandbox_workspace(
    stage: Literal["run", "judge", "validate"],
    sandbox_parent: Path | None = None,
) -> Iterator[SandboxWorkspace]:
    """Create an isolated temporary sandbox workspace and delete it on exit."""
    parent = (sandbox_parent if sandbox_parent is not None else default_sandbox_parent()).resolve()
    parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(parent, 0o700)

    run_root = parent / f"{stage}-{uuid.uuid4().hex[:12]}"
    run_root.mkdir(mode=0o700, parents=True, exist_ok=False)
    work_name = "staging" if stage == "judge" else "work"
    work_dir = run_root / work_name
    session_dir = run_root / "session"
    tmp_dir = run_root / "tmp"
    work_dir.mkdir(mode=0o700)
    session_dir.mkdir(mode=0o700)
    tmp_dir.mkdir(mode=0o700)

    try:
        yield SandboxWorkspace(
            sandbox_parent=parent,
            run_root=run_root,
            work_dir=work_dir,
            session_dir=session_dir,
            tmp_dir=tmp_dir,
        )
    finally:
        shutil.rmtree(run_root, ignore_errors=True)


def _is_within_or_equal(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


def _paths_overlap(a: Path, b: Path) -> bool:
    return a == b or a in b.parents or b in a.parents


def validate_extra_paths(
    raw_paths: Sequence[str],
    *,
    home_real: Path | None = None,
    deny_paths: Sequence[Path] = (),
    sandbox_parent: Path | None = None,
) -> tuple[Path, ...]:
    """Expand, resolve, and reject dangerous allowlist entries."""
    home = (home_real if home_real is not None else Path.home()).resolve()
    sb_parent = (
        sandbox_parent if sandbox_parent is not None else default_sandbox_parent()
    ).resolve()
    volumes = Path("/Volumes")
    forbidden_roots = {Path("/"), home, volumes, volumes.resolve()}

    resolved_deny: list[Path] = []
    for d in deny_paths:
        resolved_deny.append(d.resolve())

    validated: list[Path] = []
    seen: set[Path] = set()
    for raw in raw_paths:
        expanded = os.path.expanduser(raw.strip())
        if not expanded or not os.path.isabs(expanded):
            raise ValueError(f"Sandbox extra path must be absolute (or start with '~'): {raw!r}")
        resolved = Path(expanded).resolve()
        if resolved in forbidden_roots:
            raise ValueError(f"Sandbox extra path is too broad and forbidden: {raw!r}")
        if _paths_overlap(resolved, sb_parent):
            raise ValueError(
                f"Sandbox extra path overlaps sandbox parent directory: {raw!r}"
            )
        for denied in resolved_deny:
            if _paths_overlap(resolved, denied):
                raise ValueError(
                    f"Sandbox extra path {raw!r} overlaps protected path {denied}"
                )
        if resolved not in seen:
            seen.add(resolved)
            validated.append(resolved)
    return tuple(validated)


def _sbpl_quote(value: str) -> str:
    if any(ch in value for ch in ("\n", "\r", "\0")):
        raise ValueError(f"Unsafe control character in SBPL path: {value!r}")
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _path_filter(path: Path) -> str:
    # Existing directories use subpath; existing files or non-existing file paths use literal.
    if path.exists() and path.is_dir():
        return f"(subpath {_sbpl_quote(str(path))})"
    return f"(literal {_sbpl_quote(str(path))})"


def _collect_ancestors(paths: Iterable[Path]) -> list[Path]:
    ancestors: set[Path] = set()
    for p in paths:
        for parent in p.parents:
            if parent != Path("/"):
                ancestors.add(parent)
    return sorted(ancestors, key=lambda item: (len(item.parts), str(item)))


def _resolve_omp_binaries(spec: SandboxSpec, sandbox_parent_real: Path) -> list[Path]:
    deny_dir_roots: list[Path] = []
    for d in spec.deny_paths:
        resolved_d = d.resolve()
        if resolved_d.is_dir() or not resolved_d.exists():
            deny_dir_roots.append(resolved_d)

    found = shutil.which(spec.omp_bin)
    if found is None:
        cand = Path(spec.omp_bin)
        if not cand.is_absolute() or not cand.exists():
            return []
        raw_bin = cand
    else:
        raw_bin = Path(found)

    candidates: list[Path] = []
    for p in (raw_bin, raw_bin.resolve()):
        if not p.exists():
            continue
        if _is_within_or_equal(p, sandbox_parent_real):
            continue
        if any(_is_within_or_equal(p, deny_dir) for deny_dir in deny_dir_roots):
            continue
        if p not in candidates:
            candidates.append(p)
    return candidates


def sanitize_env(
    spec: SandboxSpec,
    base_env: Mapping[str, str] | None = None,
    *,
    home_real: Path | None = None,
) -> dict[str, str]:
    """Return a clean environment dictionary with neutral PWD/TMPDIR and safe PATH."""
    home = (home_real if home_real is not None else Path.home()).resolve()
    env = dict(base_env if base_env is not None else os.environ)
    env.pop("VIRTUAL_ENV", None)
    env.pop("OLDPWD", None)

    work_real = spec.work_dir.resolve()
    tmp_real = spec.tmp_dir.resolve()
    env["PWD"] = str(work_real)
    env["TMPDIR"] = str(tmp_real)

    deny_dirs: list[Path] = []
    for d in spec.deny_paths:
        d_res = d.resolve()
        if d_res.is_dir() or not d_res.exists():
            deny_dirs.append(d_res)
    allow_read_resolved = [p.resolve() for p in spec.extra_read_paths]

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

    env["PATH"] = os.pathsep.join(kept_parts) if kept_parts else _SYSTEM_FALLBACK_PATH
    return env


def build_seatbelt_profile(spec: SandboxSpec, *, home_real: Path | None = None) -> str:
    """Build a strict-allowlist macOS Seatbelt SBPL profile for run/judge/validate."""
    home = (home_real if home_real is not None else Path.home()).resolve()
    sb_parent = spec.sandbox_parent.resolve()
    run_root = spec.run_root.resolve()
    work_dir = spec.work_dir.resolve()
    session_dir = spec.session_dir.resolve()
    tmp_dir = spec.tmp_dir.resolve()
    volumes = Path("/Volumes")

    lines: list[str] = [
        "(version 1)",
        "(allow default)",
        ";; Default-deny filesystem writes",
        "(deny file-write*)",
        "(allow file-write* (subpath \"/dev/fd\"))",
        '(allow file-write* (regex #"^/dev/ttys[0-9]+$"))',
    ]
    for dev_node in _DEV_WRITE_LITERALS:
        lines.append(f"(allow file-write* (literal {_sbpl_quote(dev_node)}))")
    lines.append(f"(allow file-write* (subpath {_sbpl_quote(str(session_dir))}))")
    lines.append(f"(allow file-write* (subpath {_sbpl_quote(str(tmp_dir))}))")
    if spec.work_writable:
        lines.append(f"(allow file-write* (subpath {_sbpl_quote(str(work_dir))}))")
    for extra_w in spec.extra_write_paths:
        lines.append(f"(allow file-write* {_path_filter(extra_w.resolve())})")

    lines.append(";; Strict read denials")
    deny_targets: list[Path] = []
    for base in (home, volumes, sb_parent, *spec.deny_paths):
        for candidate in (base, base.resolve()):
            if candidate not in deny_targets:
                deny_targets.append(candidate)
    for d in deny_targets:
        if d in (home, home.resolve(), volumes, volumes.resolve(), sb_parent):
            lines.append(f"(deny file-read* (subpath {_sbpl_quote(str(d))}))")
        else:
            lines.append(f"(deny file-read* {_path_filter(d)})")

    lines.append(";; Minimal read allowlist")
    ro_files: list[Path] = []
    omp_root = home / ".omp"
    for rel in _OMP_RO_FILES:
        p = (omp_root / rel).resolve()
        if p.exists() and p not in ro_files:
            ro_files.append(p)
    for db_rel, wal_rels in _OMP_RO_WAL_SIBLINGS:
        if (omp_root / db_rel).exists():
            for wal_rel in wal_rels:
                wal_path = (omp_root / wal_rel).resolve()
                if wal_path not in ro_files:
                    ro_files.append(wal_path)

    for extra_ro in spec.extra_ro_files:
        p = extra_ro.resolve()
        if p not in ro_files:
            ro_files.append(p)

    for omp_bin_path in _resolve_omp_binaries(spec, sb_parent):
        if omp_bin_path not in ro_files:
            ro_files.append(omp_bin_path)

    ro_subpaths: list[Path] = [run_root]
    omp_natives = (omp_root / "natives").resolve()
    if omp_natives.is_dir():
        ro_subpaths.append(omp_natives)

    extra_ro_resolved = [p.resolve() for p in (*spec.extra_read_paths, *spec.extra_write_paths)]
    ancestors = _collect_ancestors([*ro_files, *ro_subpaths, *extra_ro_resolved])
    for anc in ancestors:
        lines.append(f"(allow file-read-metadata (literal {_sbpl_quote(str(anc))}))")

    for p in ro_files:
        lines.append(f"(allow file-read* (literal {_sbpl_quote(str(p))}))")
    for sub in ro_subpaths:
        lines.append(f"(allow file-read* (subpath {_sbpl_quote(str(sub))}))")
    for extra in extra_ro_resolved:
        lines.append(f"(allow file-read* {_path_filter(extra)})")

    return "\n".join(lines) + "\n"


class NoopSandbox:
    name: str = "off"

    def check_available(self) -> None:
        return None

    def prepare_command(
        self,
        cmd: list[str],
        spec: SandboxSpec,
        base_env: Mapping[str, str] | None = None,
    ) -> SandboxedCommand:
        return SandboxedCommand(
            argv=list(cmd),
            cwd=spec.work_dir.resolve(),
            env=sanitize_env(spec, base_env),
            profile_text=None,
            backend_name=self.name,
        )


class SeatbeltSandbox:
    name: str = "seatbelt"

    def __init__(self, sandbox_exec_bin: str = SANDBOX_EXEC_BIN) -> None:
        self._sandbox_exec_bin = sandbox_exec_bin

    def check_available(self) -> None:
        if sys.platform != "darwin":
            raise SandboxUnavailableError(
                f"macOS Seatbelt sandbox is only supported on darwin (got {sys.platform!r}). "
                "Re-run with `--no-sandbox` or set `sandbox.mode: off` to disable."
            )
        exe = Path(self._sandbox_exec_bin)
        if not exe.exists() or not os.access(exe, os.X_OK):
            raise SandboxUnavailableError(
                f"Seatbelt executable not found or not executable: {self._sandbox_exec_bin}. "
                "Re-run with `--no-sandbox` to disable."
            )
        with tempfile.TemporaryDirectory(prefix="fair-eval-sb-probe-") as tmp_dir:
            probe_dir = Path(tmp_dir).resolve()
            secret = probe_dir / "probe.txt"
            secret.write_text("probe", encoding="utf-8")
            probe_profile = (
                "(version 1)\n"
                "(allow default)\n"
                f"(deny file-read* (subpath {_sbpl_quote(str(probe_dir))}))\n"
            )
            try:
                proc = subprocess.run(
                    [self._sandbox_exec_bin, "-p", probe_profile, "--", "/bin/cat", str(secret)],
                    cwd="/tmp",
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                raise SandboxUnavailableError(
                    f"Seatbelt enforcement probe failed to execute: {exc}"
                ) from exc
            if proc.returncode == 0:
                raise SandboxUnavailableError(
                    "Seatbelt failed enforcement probe (test read was not blocked)."
                )

    def prepare_command(
        self,
        cmd: list[str],
        spec: SandboxSpec,
        base_env: Mapping[str, str] | None = None,
    ) -> SandboxedCommand:
        profile = build_seatbelt_profile(spec)
        return SandboxedCommand(
            argv=[self._sandbox_exec_bin, "-p", profile, "--", *cmd],
            cwd=spec.work_dir.resolve(),
            env=sanitize_env(spec, base_env),
            profile_text=profile,
            backend_name=self.name,
        )


def resolve_sandbox_backend(
    sandbox_cfg: SandboxConfig | None = None,
    *,
    no_sandbox: bool = False,
) -> SandboxBackend:
    """Resolve the active SandboxBackend, failing closed unless explicitly disabled."""
    cfg = sandbox_cfg if sandbox_cfg is not None else SandboxConfig()
    if no_sandbox or cfg.mode == "off":
        return NoopSandbox()
    if sys.platform != "darwin":
        raise SandboxUnavailableError(
            f"OS-level sandbox requires macOS Seatbelt (current platform: {sys.platform!r}). "
            "Pass `--no-sandbox` or configure `sandbox.mode: off` to run without isolation."
        )
    if cfg.mode in ("auto", "seatbelt"):
        return SeatbeltSandbox()
    raise SandboxUnavailableError(f"Unsupported sandbox mode: {cfg.mode!r}")


def format_eperm_hint(stderr_text: str, backend_name: str | None) -> str | None:
    """Return a concise diagnostic hint when Seatbelt EPERM appears in subprocess stderr."""
    if backend_name != "seatbelt":
        return None
    if "Operation not permitted" in stderr_text or "EPERM" in stderr_text:
        return (
            " (Hint: blocked by strict Seatbelt sandbox; add required paths via "
            "sandbox.extra_read_paths / sandbox.extra_write_paths or debug with --no-sandbox)"
        )
    return None
```

- [ ] **Step 4: Run tests and lint to verify they pass**

Run: `uv run pytest tests/test_sandbox.py -v && uv run ruff check src/fair_eval/sandbox.py tests/test_sandbox.py`
Expected: PASS (all unit tests and real macOS Seatbelt probes pass; zero ruff errors).

- [ ] **Step 5: Commit**

```bash
git add src/fair_eval/sandbox.py tests/test_sandbox.py
git commit -m "feat: add strict Seatbelt app sandbox module and tests"
```

---

### Task 3: Integrate Sandbox into `src/fair_eval/omp_runner.py`

**Files:**
- Modify: `src/fair_eval/omp_runner.py:1-475`
- Modify: `tests/test_omp_runner.py`

**Interfaces:**
- Consumes: `SandboxConfig` from `fair_eval.config`; `SandboxBackend`, `SandboxSpec`, `NoopSandbox`, `format_eperm_hint`, `resolve_sandbox_backend`, `sandbox_workspace`, `validate_extra_paths` from `fair_eval.sandbox`.
- Produces:
  - `RunResult.sandbox_backend: str | None = None`
  - `validate_omp_models(config: BenchmarkConfig, omp_bin: str = "omp", *, sandbox: SandboxBackend | None = None, sandbox_cfg: SandboxConfig | None = None, deny_paths: Sequence[Path] = ()) -> list[str]`
  - `run_candidate(..., sandbox: SandboxBackend | None = None, sandbox_cfg: SandboxConfig | None = None, deny_paths: Sequence[Path] = ()) -> tuple[RunResult, bool]`
  - `run_matrix(..., sandbox: SandboxBackend | None = None, sandbox_cfg: SandboxConfig | None = None, deny_paths: Sequence[Path] = ()) -> list[tuple[RunResult, bool]]`

- [ ] **Step 1: Write the failing tests and adjust out-of-cwd mock tests in `tests/test_omp_runner.py`**

First, update imports in `tests/test_omp_runner.py` to import `NoopSandbox`, `SandboxUnavailableError`, and `SeatbeltSandbox` from `fair_eval.sandbox` and `SandboxConfig` from `fair_eval.config`.
Update ONLY the two tests whose mock `omp` writes `pid_file = tmp_path / "pids.json"` outside `cwd` (`test_run_candidate_sigkill_escalation_and_cancel_cleanup` and `test_run_candidate_cancelling_during_timeout_grace_period_escalates_to_sigkill`) to pass `sandbox=NoopSandbox()` into `run_candidate(...)`.

Then append these new tests to `tests/test_omp_runner.py`:

```python
async def test_run_candidate_sandbox_staging_neutral_cwd_and_isolation(tmp_path: Path):
    import sys

    out_dir = tmp_path / "output"
    out_dir.mkdir()
    secret_prior = out_dir / "other-model" / "demo-eval" / "secret.html"
    secret_prior.parent.mkdir(parents=True)
    secret_prior.write_text("prior-model-secret", encoding="utf-8")

    fake_omp = tmp_path / "omp"
    fake_omp.write_text(
        f"""#!/usr/bin/env python3
import json, os, pathlib, sys
cwd = pathlib.Path(next(a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--cwd=")))
sess = pathlib.Path(next(a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--session-dir=")))
sess.mkdir(parents=True, exist_ok=True)
(sess / "session.jsonl").write_text('{{"s": 1}}\\n', encoding="utf-8")

assert os.path.realpath(os.getcwd()) == os.path.realpath(str(cwd))
assert "m-sandbox" not in str(cwd)
assert "output" not in str(cwd)

# Attempt to read prior model output
try:
    pathlib.Path({str(secret_prior)!r}).read_text(encoding="utf-8")
    leak = "READ_ALLOWED"
except PermissionError:
    leak = "EPERM"

(cwd / "index.html").write_text(f"<h1>{{leak}}</h1>", encoding="utf-8")
os.symlink({str(secret_prior)!r}, cwd / "symlink-leak.html")
print(json.dumps({{"type": "result", "usage": {{"input_tokens": 10, "output_tokens": 5}}, "cost_usd": 0.01}}))
sys.exit(0)
""",
        encoding="utf-8",
    )
    fake_omp.chmod(fake_omp.stat().st_mode | stat.S_IEXEC)

    res, skipped = await run_candidate(
        _make_model(slug="m-sandbox", model="prov/sb"),
        _make_eval(),
        DefaultsConfig(),
        out_dir,
        omp_bin=str(fake_omp),
    )
    assert not skipped
    assert res.status == "ok"
    assert res.files_created == ["index.html"]
    pair_dir = out_dir / "m-sandbox" / "demo-eval"
    assert not (pair_dir / "symlink-leak.html").exists()
    if sys.platform == "darwin":
        assert res.sandbox_backend == "seatbelt"
        assert (pair_dir / "index.html").read_text(encoding="utf-8") == "<h1>EPERM</h1>"


async def test_run_candidate_fail_closed_on_sandbox_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("fair_eval.sandbox.sys.platform", "linux")
    with pytest.raises(SandboxUnavailableError):
        await run_candidate(
            _make_model(),
            _make_eval(),
            DefaultsConfig(),
            tmp_path / "output",
            sandbox_cfg=SandboxConfig(mode="auto"),
        )
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_omp_runner.py::test_run_candidate_sandbox_staging_neutral_cwd_and_isolation tests/test_omp_runner.py::test_run_candidate_fail_closed_on_sandbox_unavailable -v`
Expected: FAIL because `run_candidate` does not accept `sandbox_cfg` or populate `sandbox_backend` yet.

- [ ] **Step 3: Update `src/fair_eval/omp_runner.py`**

Modify `src/fair_eval/omp_runner.py`:

1. Import `Sequence` from `collections.abc`, `SandboxConfig` from `fair_eval.config`, and sandbox primitives from `fair_eval.sandbox`:
```python
from collections.abc import Sequence
from fair_eval.config import (
    BenchmarkConfig,
    DefaultsConfig,
    EvalConfig,
    ModelSpec,
    SandboxConfig,
    effective_max_cost,
    effective_max_time,
    effective_thinking,
)
from fair_eval.sandbox import (
    SandboxBackend,
    SandboxSpec,
    format_eperm_hint,
    resolve_sandbox_backend,
    sandbox_workspace,
    validate_extra_paths,
)
```
2. Add `sandbox_backend: str | None = None` to `RunResult`.
3. Update `validate_omp_models`:
```python
def validate_omp_models(
    config: BenchmarkConfig,
    omp_bin: str = "omp",
    *,
    sandbox: SandboxBackend | None = None,
    sandbox_cfg: SandboxConfig | None = None,
    deny_paths: Sequence[Path] = (),
) -> list[str]:
    """Validate configured models & judge against `omp models --json`."""
    raw_cmd = [omp_bin, "models", "--json"]
    if sandbox is not None:
        sandbox.check_available()
        cfg = sandbox_cfg if sandbox_cfg is not None else config.sandbox
        with sandbox_workspace("validate") as ws:
            extra_r = validate_extra_paths(
                cfg.extra_read_paths,
                deny_paths=deny_paths,
                sandbox_parent=ws.sandbox_parent,
            )
            extra_w = validate_extra_paths(
                cfg.extra_write_paths,
                deny_paths=deny_paths,
                sandbox_parent=ws.sandbox_parent,
            )
            spec = SandboxSpec(
                stage="validate",
                sandbox_parent=ws.sandbox_parent,
                run_root=ws.run_root,
                work_dir=ws.work_dir,
                work_writable=False,
                session_dir=ws.session_dir,
                tmp_dir=ws.tmp_dir,
                omp_bin=omp_bin,
                deny_paths=tuple(deny_paths),
                extra_read_paths=extra_r,
                extra_write_paths=extra_w,
            )
            sb_cmd = sandbox.prepare_command(raw_cmd, spec)
            proc = subprocess.run(
                sb_cmd.argv,
                cwd=str(sb_cmd.cwd),
                env=sb_cmd.env,
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
    else:
        proc = subprocess.run(
            raw_cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
```
(Keep the rest of `validate_omp_models` unchanged.)

4. Update `run_candidate` to run inside `sandbox_workspace("run")` with fail-closed `backend.check_available()`, copy safe artifacts back from `ws.work_dir` into `pair_dir`, and populate `sandbox_backend` + `format_eperm_hint`:
```python
async def run_candidate(
    model_spec: ModelSpec,
    eval_cfg: EvalConfig,
    defaults: DefaultsConfig,
    output_dir: Path,
    omp_bin: str = "omp",
    force: bool = False,
    omp_version: str | None = None,
    trial_id: str | None = None,
    *,
    sandbox: SandboxBackend | None = None,
    sandbox_cfg: SandboxConfig | None = None,
    deny_paths: Sequence[Path] = (),
) -> tuple[RunResult, bool]:
    """Run one sterile candidate evaluation in an isolated sandbox workspace."""
    pair_dir = ensure_within_dir(output_dir / model_spec.slug / eval_cfg.slug, output_dir)
    meta_dir = pair_dir / ".fair-eval"
    run_json_path = meta_dir / "run.json"

    if not force and run_json_path.exists():
        try:
            existing = RunResult.model_validate_json(run_json_path.read_text(encoding="utf-8"))
            if existing.status == "ok":
                return existing, True
        except (OSError, ValidationError) as exc:
            logger.debug("Ignoring unreadable/invalid %s: %s", run_json_path, exc)

    cfg = sandbox_cfg if sandbox_cfg is not None else SandboxConfig()
    backend = sandbox if sandbox is not None else resolve_sandbox_backend(cfg)
    backend.check_available()

    effective_deny: tuple[Path, ...] = tuple(
        dict.fromkeys([*(Path(p) for p in deny_paths), output_dir.resolve()])
    )
    max_time_sec = parse_duration_seconds(effective_max_time(eval_cfg, defaults))
    hard_timeout = max_time_sec + 60.0
    started_dt = datetime.now(UTC).astimezone()
    t0 = time.monotonic()

    with sandbox_workspace("run") as ws:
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
        cmd = build_candidate_command(
            omp_bin=omp_bin,
            model_spec=model_spec,
            eval_cfg=eval_cfg,
            defaults=defaults,
            pair_dir=ws.work_dir,
            session_dir=ws.session_dir,
        )
        spec = SandboxSpec(
            stage="run",
            sandbox_parent=ws.sandbox_parent,
            run_root=ws.run_root,
            work_dir=ws.work_dir,
            work_writable=True,
            session_dir=ws.session_dir,
            tmp_dir=ws.tmp_dir,
            omp_bin=omp_bin,
            deny_paths=effective_deny,
            extra_read_paths=extra_r,
            extra_write_paths=extra_w,
        )
        sandboxed = backend.prepare_command(cmd, spec)
        timed_out = False
        spawn_kwargs: dict[str, Any] = {"start_new_session": True} if os.name == "posix" else {}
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

        if pair_dir.exists():
            ensure_within_dir(pair_dir, output_dir)
            shutil.rmtree(pair_dir)
        pair_dir.mkdir(parents=True, exist_ok=True)

        safe_files = iter_safe_pair_files(ws.work_dir)
        for src, rel in safe_files:
            dst = ensure_within_dir(pair_dir / rel, pair_dir)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

        meta_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(meta_dir / "omp-events.jsonl", stdout_text)
        atomic_write_text(meta_dir / "stderr.log", stderr_text)

        session_files = sorted(ws.session_dir.rglob("*.jsonl"))
        if session_files:
            shutil.copy2(session_files[0], meta_dir / "session.jsonl")

    usage, cost_usd = parse_omp_events(stdout_text)
    files_created = [rel.as_posix() for _, rel in iter_safe_pair_files(pair_dir)]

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

    redacted_cmd = cmd[:-1] + ["<prompt>"]
    result = RunResult(
        trial_id=trial_id,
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
        sandbox_backend=backend.name,
    )
    atomic_write_json(run_json_path, result.model_dump())
    return result, False
```

5. Update `run_matrix` to accept `sandbox`, `sandbox_cfg`, `deny_paths`, resolve + `check_available()` once up front, and pass them to `run_candidate`:
```python
async def run_matrix(
    config: BenchmarkConfig,
    models: list[ModelSpec],
    evals: list[EvalConfig],
    output_dir: Path,
    concurrency: int | None = None,
    omp_bin: str = "omp",
    force: bool = False,
    trial_id: str | None = None,
    *,
    sandbox: SandboxBackend | None = None,
    sandbox_cfg: SandboxConfig | None = None,
    deny_paths: Sequence[Path] = (),
) -> list[tuple[RunResult, bool]]:
    """Run all selected `(model, eval)` pairs concurrently up to the configured limit."""
    cfg = sandbox_cfg if sandbox_cfg is not None else config.sandbox
    backend = sandbox if sandbox is not None else resolve_sandbox_backend(cfg)
    backend.check_available()

    output_dir.mkdir(parents=True, exist_ok=True)
    limit = concurrency if concurrency is not None else config.defaults.concurrency
    if limit < 1:
        raise ValueError(f"concurrency must be >= 1, got {limit}")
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
                trial_id=trial_id,
                sandbox=backend,
                sandbox_cfg=cfg,
                deny_paths=deny_paths,
            )

    tasks = [_worker(m, e) for m in models for e in evals]
    return await asyncio.gather(*tasks)
```

- [ ] **Step 4: Run tests and lint to verify they pass**

Run: `uv run pytest tests/test_omp_runner.py -v && uv run ruff check src/fair_eval/omp_runner.py tests/test_omp_runner.py`
Expected: PASS (all tests in `tests/test_omp_runner.py` pass; zero ruff errors).

- [ ] **Step 5: Commit**

```bash
git add src/fair_eval/omp_runner.py tests/test_omp_runner.py
git commit -m "feat: integrate strict sandbox and neutral staging into omp_runner"
```

---

### Task 4: Integrate Read-Only Sandbox into `src/fair_eval/judge.py`

**Files:**
- Modify: `src/fair_eval/judge.py:1-570`
- Modify: `tests/test_judge.py`

**Interfaces:**
- Consumes: `SandboxConfig` from `fair_eval.config`; `SandboxBackend`, `SandboxSpec`, `NoopSandbox`, `format_eperm_hint`, `resolve_sandbox_backend`, `sandbox_workspace`, `validate_extra_paths` from `fair_eval.sandbox`.
- Produces:
  - `JudgeResult.sandbox_backend: str | None = None`
  - `judge_candidate(..., sandbox: SandboxBackend | None = None, sandbox_cfg: SandboxConfig | None = None, deny_paths: Sequence[Path] = ()) -> tuple[JudgeResult, bool]`
  - `judge_matrix(..., sandbox: SandboxBackend | None = None, sandbox_cfg: SandboxConfig | None = None, deny_paths: Sequence[Path] = ()) -> list[tuple[str, str, JudgeResult, bool]]`

- [ ] **Step 1: Write the failing tests and adjust out-of-staging counter test in `tests/test_judge.py`**

Update imports in `tests/test_judge.py` to include `SandboxConfig` from `fair_eval.config` and `NoopSandbox`, `SandboxUnavailableError` from `fair_eval.sandbox`.
In `test_judge_candidate_retries_on_exit_4_and_recomputes_score`, pass `sandbox=NoopSandbox()` because its mock `omp` writes `counter_file = tmp_path / "attempts.txt"` outside `staging/`.

Append these tests to `tests/test_judge.py`:

```python
async def test_judge_candidate_readonly_staging_and_output_blocked_under_seatbelt(tmp_path: Path):
    import sys

    out_root = tmp_path / "output"
    trial_dir = out_root / "001"
    ev = _sample_eval()
    model_spec = ModelSpec(slug="secret-model", model="prov/secret", thinking="high")
    pair_dir = trial_dir / model_spec.slug / ev.slug
    shots = pair_dir / ".fair-eval" / "screenshots"
    shots.mkdir(parents=True)
    (pair_dir / "snake.html").write_text("<h1>Snake</h1>", encoding="utf-8")
    (shots / "snake-initial.png").write_bytes(b"PNG")
    (pair_dir / ".fair-eval" / "run.json").write_text('{"model_slug": "secret-model"}', encoding="utf-8")
    (pair_dir / ".fair-eval" / "verify.json").write_text(
        _sample_verify().model_dump_json(), encoding="utf-8"
    )

    fake_omp = tmp_path / "omp"
    fake_omp.write_text(
        f"""#!/usr/bin/env python3
import json, pathlib, sys
cwd = pathlib.Path(next(a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--cwd=")))
sess = pathlib.Path(next(a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--session-dir=")))
sess.mkdir(parents=True, exist_ok=True)

# Judge must be able to read staging/verify_summary.json
assert (cwd / "verify_summary.json").exists()

# Under Seatbelt on macOS, writing into staging/ and reading output/ must fail
if sys.platform == "darwin":
    try:
        (cwd / "tamper.txt").write_text("bad", encoding="utf-8")
        raise AssertionError("staging should be read-only")
    except PermissionError:
        pass
    try:
        pathlib.Path({str(pair_dir / ".fair-eval" / "run.json")!r}).read_text(encoding="utf-8")
        raise AssertionError("output/ should be unreadable")
    except PermissionError:
        pass

prompt = sys.argv[-1]
cid = "Candidate-" + prompt.split("Candidate-")[1].split()[0].strip(".,:")
out = {{
    "candidate_id": cid,
    "scores": [
        {{"criterion_id": "comp", "score": 9.0, "evidence": "ok"}},
        {{"criterion_id": "fun", "score": 8.0, "evidence": "ok"}},
    ],
    "strengths": ["solid"],
    "weaknesses": [],
    "overall_comment": "good",
}}
print(json.dumps({{"type": "yield", "data": out, "cost_usd": 0.01}}))
sys.exit(0)
""",
        encoding="utf-8",
    )
    fake_omp.chmod(fake_omp.stat().st_mode | stat.S_IEXEC)

    res, skipped = await judge_candidate(
        model_spec=model_spec,
        eval_cfg=ev,
        judge_cfg=JudgeConfig(model="prov/judge", thinking="high"),
        output_dir=trial_dir,
        omp_bin=str(fake_omp),
        references_root=out_root,
    )
    assert not skipped
    assert res.error is None
    assert res.weighted_total == 84.0
    if sys.platform == "darwin":
        assert res.sandbox_backend == "seatbelt"


async def test_judge_candidate_fail_closed_on_sandbox_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    out_dir = tmp_path / "output"
    ev = _sample_eval()
    m1 = ModelSpec(slug="m1", model="prov/m1")
    pair_dir = out_dir / m1.slug / ev.slug
    (pair_dir / ".fair-eval").mkdir(parents=True)
    (pair_dir / "snake.html").write_text("<h1>Hi</h1>", encoding="utf-8")
    (pair_dir / ".fair-eval" / "verify.json").write_text(
        _sample_verify().model_dump_json(), encoding="utf-8"
    )

    monkeypatch.setattr("fair_eval.sandbox.sys.platform", "linux")
    with pytest.raises(SandboxUnavailableError):
        await judge_candidate(
            model_spec=m1,
            eval_cfg=ev,
            judge_cfg=JudgeConfig(model="prov/judge"),
            output_dir=out_dir,
            sandbox_cfg=SandboxConfig(mode="auto"),
        )
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_judge.py::test_judge_candidate_readonly_staging_and_output_blocked_under_seatbelt tests/test_judge.py::test_judge_candidate_fail_closed_on_sandbox_unavailable -v`
Expected: FAIL because `judge_candidate` does not accept `sandbox_cfg` or populate `sandbox_backend` yet.

- [ ] **Step 3: Update `src/fair_eval/judge.py`**

Modify `src/fair_eval/judge.py`:

1. Update imports to remove unused `tempfile` (replaced by `sandbox_workspace`) and add `Sequence`, `SandboxConfig`, and `fair_eval.sandbox` helpers:
```python
from collections.abc import Sequence
from fair_eval.config import (
    BenchmarkConfig,
    EvalConfig,
    JudgeConfig,
    ModelSpec,
    RubricItem,
    SandboxConfig,
)
from fair_eval.sandbox import (
    SandboxBackend,
    SandboxSpec,
    format_eperm_hint,
    resolve_sandbox_backend,
    sandbox_workspace,
    validate_extra_paths,
)
```
2. Add `sandbox_backend: str | None = None` to `JudgeResult`.
3. Update `judge_candidate` and `judge_matrix`:
```python
async def judge_candidate(
    model_spec: ModelSpec,
    eval_cfg: EvalConfig,
    judge_cfg: JudgeConfig,
    output_dir: Path,
    omp_bin: str = "omp",
    force: bool = False,
    references_root: Path | None = None,
    *,
    sandbox: SandboxBackend | None = None,
    sandbox_cfg: SandboxConfig | None = None,
    deny_paths: Sequence[Path] = (),
) -> tuple[JudgeResult, bool]:
    """Run blind multimodal Judge evaluation for a single `(model, eval)` candidate pair."""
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
                judged_at=_now_iso(),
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
        try:
            existing = JudgeResult.model_validate_json(judge_json_path.read_text(encoding="utf-8"))
            if existing.error is None:
                return existing, True
        except (OSError, UnicodeDecodeError, ValidationError) as exc:
            logger.warning("Ignoring corrupt cached %s: %s", judge_json_path, exc)

    verify_res = VerifyResult.model_validate_json(verify_json_path.read_text(encoding="utf-8"))
    if verify_res.skipped or verify_res.found_html_count == 0:
        skipped_res = JudgeResult(
            judge_model=judge_cfg.model,
            judge_thinking=judge_cfg.thinking,
            candidate_id=f"Candidate-{uuid.uuid4().hex[:8]}",
            judged_at=_now_iso(),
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

    cfg = sandbox_cfg if sandbox_cfg is not None else SandboxConfig()
    backend = sandbox if sandbox is not None else resolve_sandbox_backend(cfg)
    backend.check_available()

    candidate_id = f"Candidate-{uuid.uuid4().hex[:8]}"
    ref_base = references_root if references_root is not None else output_dir
    references_dir = ensure_within_dir(ref_base / "_references" / eval_cfg.slug, ref_base)
    schema_obj = build_judge_schema(eval_cfg)
    weight_map = {r.id: r.weight for r in eval_cfg.rubric}
    hard_timeout = parse_duration_seconds(judge_cfg.max_time) + 60.0
    effective_deny: tuple[Path, ...] = tuple(
        dict.fromkeys(
            [*(Path(p) for p in deny_paths), output_dir.resolve(), ref_base.resolve()]
        )
    )

    with sandbox_workspace("judge") as ws:
        staging_dir = ws.work_dir
        session_dir = ws.session_dir
        schema_path = ws.run_root / "schema.json"
        atomic_write_json(schema_path, schema_obj)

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
        spawn_kwargs: dict[str, Any] = {"start_new_session": True} if os.name == "posix" else {}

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
                    judged_at=_now_iso(),
                    judge_cost_usd=total_judge_cost,
                    scores=scores,
                    weighted_total=weighted,
                    strengths=[str(x) for x in payload.get("strengths", [])],
                    weaknesses=[str(x) for x in payload.get("weaknesses", [])],
                    overall_comment=str(payload.get("overall_comment", "")),
                    error=None,
                    sandbox_backend=backend.name,
                )
                atomic_write_json(judge_json_path, result.model_dump())
                return result, False
            except (KeyError, TypeError, ValidationError, ValueError) as exc:
                last_error = f"Judge payload parse/validation error: {exc}"

        failed_result = JudgeResult(
            judge_model=judge_cfg.model,
            judge_thinking=judge_cfg.thinking,
            candidate_id=candidate_id,
            judged_at=_now_iso(),
            judge_cost_usd=total_judge_cost,
            scores=[],
            weighted_total=None,
            strengths=[],
            weaknesses=[],
            overall_comment="Judge evaluation failed after retry.",
            error=last_error or "Unknown judge error",
            sandbox_backend=backend.name,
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
    references_root: Path | None = None,
    *,
    sandbox: SandboxBackend | None = None,
    sandbox_cfg: SandboxConfig | None = None,
    deny_paths: Sequence[Path] = (),
) -> list[tuple[str, str, JudgeResult, bool]]:
    """Judge all selected `(model, eval)` pairs sequentially."""
    cfg = sandbox_cfg if sandbox_cfg is not None else config.sandbox
    backend = sandbox if sandbox is not None else resolve_sandbox_backend(cfg)
    backend.check_available()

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
                references_root=references_root,
                sandbox=backend,
                sandbox_cfg=cfg,
                deny_paths=deny_paths,
            )
            results.append((m.slug, ev.slug, res, skipped))
    return results
```

- [ ] **Step 4: Run tests and lint to verify they pass**

Run: `uv run pytest tests/test_judge.py -v && uv run ruff check src/fair_eval/judge.py tests/test_judge.py`
Expected: PASS (all tests in `tests/test_judge.py` pass; zero ruff errors).

- [ ] **Step 5: Commit**

```bash
git add src/fair_eval/judge.py tests/test_judge.py
git commit -m "feat: enforce read-only sandbox for blind judge stage"
```

---

### Task 5: Wire CLI `--no-sandbox` & Sandboxed `validate`, Add E2E Tests, and Update `README.md`

**Files:**
- Modify: `src/fair_eval/cli.py:1-379`
- Modify: `tests/test_e2e_pipeline.py`
- Modify: `README.md`

**Interfaces:**
- Consumes: `SandboxBackend`, `resolve_sandbox_backend` from `fair_eval.sandbox`; updated `validate_omp_models`, `run_matrix`, `judge_matrix`.
- Produces:
  - `NoSandboxOption` on `validate`, `run`, `judge`, `all`
  - `_build_deny_paths(config: Path, evals_dir: Path, output_dir: Path | None) -> tuple[Path, ...]`
  - `_resolve_cli_sandbox(cfg: BenchmarkConfig, *, no_sandbox: bool) -> SandboxBackend`

- [ ] **Step 1: Write the failing E2E tests in `tests/test_e2e_pipeline.py`**

In `tests/test_e2e_pipeline.py`:
1. Import `sys` at the top of `tests/test_e2e_pipeline.py`.
2. In `test_full_pipeline_e2e_with_mock_omp_and_real_playwright` (after `assert run_002["trial_id"] == "002"`), verify `sandbox_backend` is persisted in `run.json` and `judge.json`:

```python
        judge_001 = json.loads(
            (trial_one / "model-good" / "mini-chart" / ".fair-eval" / "judge.json").read_text(
                encoding="utf-8"
            )
        )
        if sys.platform == "darwin":
            assert run_002["sandbox_backend"] == "seatbelt"
            assert judge_001["sandbox_backend"] == "seatbelt"
```

3. Append `test_cli_no_sandbox_flag_and_fail_closed_error` to `tests/test_e2e_pipeline.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_e2e_pipeline.py::test_cli_no_sandbox_flag_and_fail_closed_error -v`
Expected: FAIL because `--no-sandbox` CLI option does not exist yet.

- [ ] **Step 3: Update `src/fair_eval/cli.py` and `README.md`**

In `src/fair_eval/cli.py`:

1. Import `SandboxBackend` and `resolve_sandbox_backend` from `fair_eval.sandbox`.
2. Add `NoSandboxOption`:
```python
NoSandboxOption = Annotated[
    bool,
    typer.Option("--no-sandbox", help="Disable OS-level sandbox (unsafe; for debugging or non-macOS)"),
]
```
3. Add helper functions:
```python
def _build_deny_paths(
    config: Path, evals_dir: Path, output_dir: Path | None = None
) -> tuple[Path, ...]:
    raw_items: list[Path] = [evals_dir, config, Path.cwd()]
    if output_dir is not None:
        raw_items.append(output_dir)
    unique: list[Path] = []
    seen: set[Path] = set()
    for p in raw_items:
        for cand in (p, p.resolve()):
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
```
4. Update `_run_validate` to accept `sandbox: SandboxBackend` and `deny_paths: tuple[Path, ...]`:
```python
def _run_validate(
    cfg: BenchmarkConfig,
    omp_bin: str,
    *,
    sandbox: SandboxBackend,
    deny_paths: tuple[Path, ...],
) -> None:
    warnings = validate_omp_models(
        cfg,
        omp_bin=omp_bin,
        sandbox=sandbox,
        sandbox_cfg=cfg.sandbox,
        deny_paths=deny_paths,
    )
    check_playwright_chromium()
    console.print("[green]Validation passed.[/green]")
    for w in warnings:
        console.print(f"[yellow]Warning:[/yellow] {escape(w)}")
```
5. Update `validate`, `run`, `judge`, `_run_all_stages`, and `run_all` in `src/fair_eval/cli.py`:
```python
@app.command()
def validate(
    config: ConfigOption = Path("config/models.yaml"),
    evals_dir: EvalsDirOption = Path("evals"),
    omp_bin: OmpBinOption = "omp",
    no_sandbox: NoSandboxOption = False,
) -> None:
    """Validate configs, omp model catalog, and Playwright Chromium."""
    with _cli_error_guard():
        cfg = load_benchmark_config(config)
        evals = load_all_evals(evals_dir)
        backend = _resolve_cli_sandbox(cfg, no_sandbox=no_sandbox)
        deny_paths = _build_deny_paths(config, evals_dir)
        _run_validate(cfg, omp_bin, sandbox=backend, deny_paths=deny_paths)
        console.print(f"Loaded {len(cfg.models)} model(s) and {len(evals)} eval(s).")
```

```python
@app.command()
def run(
    config: ConfigOption = Path("config/models.yaml"),
    evals_dir: EvalsDirOption = Path("evals"),
    output_dir: OutputDirOption = Path("output"),
    trial: TrialOption = None,
    models: ModelsOption = None,
    evals: EvalsOption = None,
    concurrency: ConcurrencyOption = None,
    force: Annotated[bool, typer.Option("--force", help="Re-run completed candidates")] = False,
    omp_bin: OmpBinOption = "omp",
    no_sandbox: NoSandboxOption = False,
) -> None:
    """Execute model x evaluation matrix under sterile omp isolation."""
    with _cli_error_guard():
        cfg, sel_models, sel_evals = _load_selected(config, evals_dir, models, evals)
        backend = _resolve_cli_sandbox(cfg, no_sandbox=no_sandbox)
        deny_paths = _build_deny_paths(config, evals_dir, output_dir)
        trial_id, trial_dir = resolve_trial_dir(output_dir, trial, create_new=True)
        console.print(f"Trial [bold]{escape(trial_id)}[/bold] ({escape(str(trial_dir))})")
        results = asyncio.run(
            run_matrix(
                config=cfg,
                models=sel_models,
                evals=sel_evals,
                output_dir=trial_dir,
                concurrency=concurrency,
                omp_bin=omp_bin,
                force=force,
                trial_id=trial_id,
                sandbox=backend,
                sandbox_cfg=cfg.sandbox,
                deny_paths=deny_paths,
            )
        )
        _print_run_summary(results, trial_id=trial_id)
```

```python
@app.command()
def judge(
    config: ConfigOption = Path("config/models.yaml"),
    evals_dir: EvalsDirOption = Path("evals"),
    output_dir: OutputDirOption = Path("output"),
    trial: TrialOption = None,
    models: ModelsOption = None,
    evals: EvalsOption = None,
    force: Annotated[bool, typer.Option("--force", help="Re-judge verified candidates")] = False,
    omp_bin: OmpBinOption = "omp",
    no_sandbox: NoSandboxOption = False,
) -> None:
    """Run blind multimodal LLM-as-a-Judge scoring."""
    with _cli_error_guard():
        cfg, sel_models, sel_evals = _load_selected(config, evals_dir, models, evals)
        backend = _resolve_cli_sandbox(cfg, no_sandbox=no_sandbox)
        deny_paths = _build_deny_paths(config, evals_dir, output_dir)
        trial_id, trial_dir = resolve_trial_dir(output_dir, trial, create_new=False)
        console.print(f"Trial [bold]{escape(trial_id)}[/bold] ({escape(str(trial_dir))})")
        results = asyncio.run(
            judge_matrix(
                cfg,
                sel_models,
                sel_evals,
                trial_dir,
                omp_bin=omp_bin,
                force=force,
                references_root=output_dir,
                sandbox=backend,
                sandbox_cfg=cfg.sandbox,
                deny_paths=deny_paths,
            )
        )
        _print_judge_summary(results)
```

```python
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
) -> tuple[str, Path]:
    prep_res = await prepare_all(sel_evals, output_dir, force=force)
    _print_prepare_summary(prep_res)
    trial_id, trial_dir = resolve_trial_dir(output_dir, trial, create_new=True)
    console.print(f"Trial [bold]{escape(trial_id)}[/bold] ({escape(str(trial_dir))})")
    run_res = await run_matrix(
        config=cfg,
        models=sel_models,
        evals=sel_evals,
        output_dir=trial_dir,
        concurrency=concurrency,
        omp_bin=omp_bin,
        force=force,
        trial_id=trial_id,
        sandbox=sandbox,
        sandbox_cfg=cfg.sandbox,
        deny_paths=deny_paths,
    )
    _print_run_summary(run_res, trial_id=trial_id)
    verify_res = await verify_matrix(sel_models, sel_evals, trial_dir, force=force)
    _print_verify_summary(verify_res)
    judge_res = await judge_matrix(
        cfg,
        sel_models,
        sel_evals,
        trial_dir,
        omp_bin=omp_bin,
        force=force,
        references_root=output_dir,
        sandbox=sandbox,
        sandbox_cfg=cfg.sandbox,
        deny_paths=deny_paths,
    )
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
    concurrency: ConcurrencyOption = None,
    force: Annotated[bool, typer.Option("--force", help="Force re-run all stages")] = False,
    omp_bin: OmpBinOption = "omp",
    no_sandbox: NoSandboxOption = False,
) -> None:
    """Run validate -> prepare -> run -> verify -> judge -> report end-to-end."""
    with _cli_error_guard():
        cfg, sel_models, sel_evals = _load_selected(config, evals_dir, models, evals)
        validate_trial_selector(output_dir, trial)
        backend = _resolve_cli_sandbox(cfg, no_sandbox=no_sandbox)
        deny_paths = _build_deny_paths(config, evals_dir, output_dir)
        _run_validate(
            cfg.model_copy(update={"models": sel_models}),
            omp_bin,
            sandbox=backend,
            deny_paths=deny_paths,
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
```

In `README.md`:
1. Under `### Sterile Isolation Guarantees`, add:
```markdown
- **OS-level app sandbox (macOS Seatbelt, fail-closed by default)**: Both `run` and `judge` execute inside isolated temporary workspaces under `<TMPDIR>/fair-eval-sandboxes/` wrapped by `/usr/bin/sandbox-exec`. Reads are denied across `$HOME`, `/Volumes`, `output/`, `evals/`, `config/`, and `~/.omp` history/sessions (allowing only minimal read-only `omp` auth/config files and the active workspace). Writes are globally denied except each run's own `session/`, `tmp/`, and `work/` (`judge` `staging/` is strictly read-only). Non-macOS hosts or failing probes abort fail-closed unless explicitly disabled via `--no-sandbox` or `sandbox.mode: off`.
```
2. Under `### Quick Start (End-to-End)` options list, add:
```markdown
- `--no-sandbox` (disables OS-level Seatbelt sandbox; `validate`, `run`, `judge`, `all`)
```
3. Under `## 4. How to Add Test Subjects (Candidate Models)`, add a `### Sandbox Configuration` subsection documenting:
```yaml
sandbox:
  mode: "auto"            # "auto" (macOS Seatbelt, fail-closed) | "seatbelt" | "off"
  extra_read_paths: []    # Optional extra read-only paths (e.g., "~/.aws")
  extra_write_paths: []   # Optional extra writable paths (e.g., OAuth token refresh file)
```

- [ ] **Step 4: Run full test suite and linter**

Run: `uv run pytest -v && uv run ruff check src tests`
Expected: PASS (every unit, integration, Seatbelt probe, and E2E test passes with zero ruff warnings/errors).

- [ ] **Step 5: Commit**

```bash
git add src/fair_eval/cli.py tests/test_e2e_pipeline.py README.md
git commit -m "feat: wire CLI sandbox controls, E2E tests, and README docs"
```

---

## Final Verification Checklist (After All Tasks Complete)

1. Run `uv run pytest -v` and confirm 100% pass rate (including `tests/test_sandbox.py::test_seatbelt_real_enforcement_probes` on macOS).
2. Run `uv run ruff check src tests` and confirm zero issues.
3. Run `uv run fair-eval validate` against the repository's `config/models.yaml` and `evals/` to verify real local `omp` compatibility inside the strict Seatbelt allowlist.
