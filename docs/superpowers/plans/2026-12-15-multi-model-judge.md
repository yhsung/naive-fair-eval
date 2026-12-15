# Multi-Model Judge Panel Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enable `fair-eval` to score each `(model, eval)` candidate with a panel of 1..N (typically 3) blind multimodal judge models using arithmetic mean aggregation, inter-judge disagreement metrics (`pstdev` / `spread`), strict all-or-nothing completeness, per-judge auto-invalidating caches, Semaphore-bounded concurrency, minimalist reports, and full v1 backward compatibility.

**Architecture:** Extend `BenchmarkConfig` with a `judges:` list (keeping legacy single `judge:` normalized via `effective_judges` and deterministic slug derivation). Run each `(model, eval, judge)` invocation inside its own read-only Seatbelt `sandbox_workspace("judge")` gated by a shared `asyncio.Semaphore`, writing per-judge results to `.fair-eval/judges/<judge-slug>.json` and aggregating all M judges into `.fair-eval/judge.json` (`schema_version: 2`). Update `reporter.py`, `report.html.j2`, and `cli.py` to support both v1 and v2 artifacts with minimalist `±SD` presentation while preserving full per-judge details in JSON.

**Tech Stack:** Python 3.12+, Pydantic v2, PyYAML, Typer, Rich, Jinja2, asyncio, pytest, ruff, uv.

**Spec:** `docs/superpowers/specs/2026-12-15-multi-model-judge-design.md`

## Global Constraints

- Python 3.12+ managed via `uv` (`uv run pytest`, `uv run ruff check src tests`).
- Keep existing `config/models.yaml` model entries unchanged (only document 3-model `judges:` examples in `README.md`).
- Never modify or stage unrelated dirty files (`src/fair_eval/sandbox.py`, `tests/test_sandbox.py`) during commits.
- Strict all-or-nothing scoring: if any configured judge fails or returns no score, aggregated `weighted_total` MUST be `None` and `error` MUST list the failing judge(s).
- Arithmetic mean (`statistics.fmean`) + population standard deviation (`statistics.pstdev`) + spread (`max - min`), rounded to 2 decimal places (`round(..., 2)`).
- Backward compatibility: existing single-judge `judge:` configs, existing `judge_candidate(..., judge_cfg=JudgeConfig(...))` callers, existing `sandbox_backend` assertions on `JudgeResult`, and existing v1 `judge.json` artifacts under `output/001`, `output/002` must all continue working without breaking.
- Minimalist reports: `leaderboard.md` and `report.html` show mean score and `±SD` only when `judge_count > 1`; individual judge essays/evidence/comments stay in `judge.json` and `summary.json` (single-judge mode preserves existing `evidence` and `overall_comment` rendering).

---

## File Structure

- Modify: `src/fair_eval/config.py` — `DefaultsConfig.judge_concurrency`, `effective_judge_concurrency()`, `JudgeConfig.slug`, `_derive_judge_slug()`, `resolve_judge_configs()`, `BenchmarkConfig.judges` / `effective_judges`.
- Modify: `src/fair_eval/omp_runner.py` — `validate_omp_models()` iterates `config.effective_judges`.
- Modify: `src/fair_eval/judge.py` — `AggregatedCriterionScore`, `SingleJudgeResult`, `JudgeResult` (v2 with `sandbox_backend`), `aggregate_judge_results()`, `_run_single_judge()`, per-judge cache + v1 compat cache, updated `judge_candidate()` and concurrent `judge_matrix()`.
- Modify: `src/fair_eval/reporter.py` — v1/v2 normalization in `_collect_pair_artifacts()`, `avg_score_std` & `eval_score_stds` in `_aggregate_results()`, minimalist `±SD` formatting in `_build_markdown()`, `summary.json` v2 in `generate_reports()`.
- Modify: `src/fair_eval/templates/report.html.j2` — multi-judge header, minimalist `±SD` cells & card badge with hover spread tooltip, widened `.bar-row` right column (`96px`), hide per-criterion `evidence` / `overall_comment` when `judge_count > 1`.
- Modify: `src/fair_eval/cli.py` — `--concurrency` on `judge` command, forward `concurrency` to `judge_matrix()` in `judge` and `_run_all_stages()`, multi-judge `_print_judge_summary()`.
- Modify: `README.md` — Section 1, 3, and 5 documentation for multi-model judge panel and 3-model example.
- Modify: `tests/test_config.py`, `tests/test_omp_runner.py`, `tests/test_judge.py`, `tests/test_reporter.py`, `tests/test_e2e_pipeline.py`.

---

### Task 1: Config Schema (`judges:`, slug derivation, `judge_concurrency`, `effective_judges`) & `omp` Catalog Validation

**Files:**
- Modify: `src/fair_eval/config.py:1-183,357-366`
- Modify: `src/fair_eval/omp_runner.py:162-187`
- Test: `tests/test_config.py`
- Test: `tests/test_omp_runner.py`

**Interfaces:**
- Consumes: existing `_validate_slug`, `_validate_thinking`, `parse_duration_seconds` in `src/fair_eval/config.py`.
- Produces:
  - `DefaultsConfig.judge_concurrency: int | None = None`
  - `effective_judge_concurrency(defaults: DefaultsConfig, override: int | None = None) -> int`
  - `JudgeConfig.slug: str | None = None`
  - `resolve_judge_configs(judges: Sequence[JudgeConfig]) -> list[JudgeConfig]` (every returned item has non-empty unique `slug: str`)
  - `BenchmarkConfig.judge: JudgeConfig | None = None`, `BenchmarkConfig.judges: list[JudgeConfig] | None = None`, `@property BenchmarkConfig.effective_judges -> list[JudgeConfig]`

- [ ] **Step 1: Write the failing tests in `tests/test_config.py` and `tests/test_omp_runner.py`**

Append to `tests/test_config.py`:

```python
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
```

Append to `tests/test_omp_runner.py`:

```python
def test_validate_omp_models_multi_judge(tmp_path: Path):
    fake_omp = tmp_path / "omp"
    fake_omp.write_text(
        """#!/usr/bin/env python3
import json, sys
if sys.argv[1:3] == ["models", "--json"]:
    print(json.dumps({"models": [
        {"selector": "prov/mod", "id": "mod", "thinking": ["high"]},
        {"selector": "prov/j1", "id": "j1", "thinking": ["high"]},
        {"selector": "prov/j2", "id": "j2", "thinking": ["medium", "high"]},
        {"selector": "prov/j3", "id": "j3", "thinking": ["low"]}
    ]}))
    sys.exit(0)
""",
        encoding="utf-8",
    )
    fake_omp.chmod(fake_omp.stat().st_mode | stat.S_IEXEC)

    cfg = BenchmarkConfig(
        judges=[
            JudgeConfig(slug="ja", model="prov/j1", thinking="high"),
            JudgeConfig(slug="jb", model="prov/j2", thinking="medium"),
            JudgeConfig(slug="jc", model="prov/j3", thinking="high"),
        ],
        models=[_make_model()],
    )
    warnings = validate_omp_models(cfg, omp_bin=str(fake_omp))
    assert len(warnings) == 1
    assert "judge:jc" in warnings[0]
    assert "thinking='high'" in warnings[0]

    bad_cfg = BenchmarkConfig(
        judges=[
            JudgeConfig(slug="ja", model="prov/j1", thinking="high"),
            JudgeConfig(slug="jb", model="prov/missing-j2", thinking="high"),
        ],
        models=[_make_model()],
    )
    with pytest.raises(ValueError, match=r"judge:jb.*prov/missing-j2"):
        validate_omp_models(bad_cfg, omp_bin=str(fake_omp))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_config.py -k "multi_judge or judge_concurrency" tests/test_omp_runner.py -k "multi_judge" -v`
Expected: FAIL (`ImportError: cannot import name 'resolve_judge_configs'` / `AttributeError` / `ValidationError`).

- [ ] **Step 3: Implement config schema updates in `src/fair_eval/config.py` and catalog validation in `src/fair_eval/omp_runner.py`**

In `src/fair_eval/config.py`:
1. Update imports at lines 3-5 to include `Counter` and `Sequence`:

```python
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Literal
```

2. Update `DefaultsConfig` (lines 54-84) to add `judge_concurrency`:

```python
class DefaultsConfig(BaseModel):
    max_time: int | str = "15m"
    max_cost: float = 2.0
    concurrency: int = 2
    judge_concurrency: int | None = None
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

    @field_validator("judge_concurrency")
    @classmethod
    def _check_judge_concurrency(cls, v: int | None) -> int | None:
        if v is not None and v < 1:
            raise ValueError("judge_concurrency must be >= 1")
        return v

    @field_validator("thinking")
    @classmethod
    def _check_thinking(cls, v: str | None) -> str | None:
        return _validate_thinking(v)
```

3. Update `JudgeConfig` and add `_derive_judge_slug` / `resolve_judge_configs` (lines 86-117):

```python
class JudgeConfig(BaseModel):
    slug: str | None = None
    model: str
    thinking: str | None = "high"
    max_time: int | str = "5m"
    max_cost: float = 1.0

    @field_validator("slug")
    @classmethod
    def _check_slug(cls, v: str | None) -> str | None:
        if v is not None:
            return _validate_slug(v)
        return None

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


def _derive_judge_slug(
    model: str, thinking: str | None, *, include_thinking: bool = False
) -> str:
    tail = model.split("/")[-1].strip().lower()
    cleaned = re.sub(r"[^a-z0-9._-]+", "-", tail).strip("._-")
    base = cleaned if cleaned and cleaned[0].isalnum() else "judge"
    slug = f"{base}-{thinking or 'default'}" if include_thinking else base
    return _validate_slug(slug)


def resolve_judge_configs(judges: Sequence[JudgeConfig]) -> list[JudgeConfig]:
    """Return JudgeConfig copies with deterministic, unique non-empty slugs."""
    if not judges:
        raise ValueError("judges list must not be empty")
    initial = [
        j.slug
        if j.slug is not None
        else _derive_judge_slug(j.model, j.thinking, include_thinking=False)
        for j in judges
    ]
    counts = Counter(initial)
    final_slugs = [
        _derive_judge_slug(j.model, j.thinking, include_thinking=True)
        if j.slug is None and counts[slug] > 1
        else slug
        for j, slug in zip(judges, initial, strict=True)
    ]
    seen: set[str] = set()
    for slug in final_slugs:
        if slug in seen:
            raise ValueError(
                f"Duplicate judge slug: {slug!r}; specify explicit unique slug"
            )
        seen.add(slug)
    return [
        j.model_copy(update={"slug": slug})
        for j, slug in zip(judges, final_slugs, strict=True)
    ]
```

4. Update `BenchmarkConfig` (lines 166-182) and add `effective_judge_concurrency` after `effective_max_cost` (line 366):

```python
class BenchmarkConfig(BaseModel):
    defaults: DefaultsConfig = Field(default_factory=DefaultsConfig)
    judge: JudgeConfig | None = None
    judges: list[JudgeConfig] | None = None
    models: list[ModelSpec]
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)

    @model_validator(mode="after")
    def _check_unique_slugs_and_judges(self) -> BenchmarkConfig:
        if not self.models:
            raise ValueError("models list must not be empty")
        seen: set[str] = set()
        for item in self.models:
            if item.slug in seen:
                raise ValueError(f"Duplicate model slug: {item.slug!r}")
            seen.add(item.slug)

        if self.judge is not None and self.judges is not None:
            raise ValueError("Configure either 'judge' or 'judges', not both")
        if self.judge is None and self.judges is None:
            raise ValueError("Either 'judge' or 'judges' must be configured")

        raw_judges = [self.judge] if self.judge is not None else (self.judges or [])
        resolve_judge_configs(raw_judges)
        return self

    @property
    def effective_judges(self) -> list[JudgeConfig]:
        raw = [self.judge] if self.judge is not None else (self.judges or [])
        return resolve_judge_configs(raw)
```

And at the end of `src/fair_eval/config.py`:

```python
def effective_judge_concurrency(
    defaults: DefaultsConfig, override: int | None = None
) -> int:
    if override is not None:
        if override < 1:
            raise ValueError("concurrency must be >= 1")
        return override
    if defaults.judge_concurrency is not None:
        return defaults.judge_concurrency
    return defaults.concurrency
```

5. Update `validate_omp_models` in `src/fair_eval/omp_runner.py` (lines 165-171):

```python
    to_check: list[tuple[str, str, str | None]] = [
        *[(f"judge:{j.slug}", j.model, j.thinking) for j in config.effective_judges],
        *[
            (m.slug, m.model, effective_thinking(m, config.defaults))
            for m in config.models
        ],
    ]
```

- [ ] **Step 4: Run tests and lint to verify Task 1 passes**

Run: `uv run pytest tests/test_config.py tests/test_omp_runner.py -v && uv run ruff check src/fair_eval/config.py src/fair_eval/omp_runner.py tests/test_config.py tests/test_omp_runner.py`
Expected: All tests PASS and `ruff check` reports 0 errors.

- [ ] **Step 5: Commit Task 1**

```bash
git add src/fair_eval/config.py src/fair_eval/omp_runner.py tests/test_config.py tests/test_omp_runner.py
git commit -m "feat: support multi-judge config schema and omp catalog validation"
```

---

### Task 2: Judge Models, Aggregation Math, Per-Judge Execution & Caching (`judge_candidate`)

**Files:**
- Modify: `src/fair_eval/judge.py:1-72,380-640`
- Test: `tests/test_judge.py`

**Interfaces:**
- Consumes: `JudgeConfig`, `RubricItem`, `resolve_judge_configs` from Task 1 (`src/fair_eval/config.py`).
- Produces:
  - `AggregatedCriterionScore` (`criterion_id`, `weight`, `score`, `score_std`, `score_spread`, `evidence`)
  - `SingleJudgeResult` (`schema_version=1`, `judge_slug`, `judge_model`, `judge_thinking`, `candidate_id`, `judged_at`, `judge_cost_usd`, `scores`, `weighted_total`, `strengths`, `weaknesses`, `overall_comment`, `error`, `sandbox_backend`)
  - `JudgeResult` (`schema_version=2`, `judged_at`, `judge_count`, `judges`, `judge_cost_usd`, `skipped`, `skip_reason`, `scores`, `weighted_total`, `score_std`, `score_spread`, `strengths`, `weaknesses`, `overall_comment`, `error`, `sandbox_backend`)
  - `aggregate_judge_results(single_results: Sequence[SingleJudgeResult], rubric: Sequence[RubricItem], *, judged_at: str | None = None, sandbox_backend: str | None = None) -> JudgeResult`
  - `judge_candidate(..., judge_cfg: JudgeConfig | Sequence[JudgeConfig], ..., semaphore: asyncio.Semaphore | None = None) -> tuple[JudgeResult, bool]`

- [ ] **Step 1: Write the failing tests in `tests/test_judge.py`**

Update imports at top of `tests/test_judge.py` to include `AggregatedCriterionScore`, `SingleJudgeResult`, `aggregate_judge_results`, and append these tests to `tests/test_judge.py`:

```python
def test_aggregate_judge_results_three_judges_single_judge_and_partial_failure():
    ev = _sample_eval()
    r1 = SingleJudgeResult(
        judge_slug="ja",
        judge_model="prov/ja",
        judge_thinking="high",
        candidate_id="Candidate-1",
        judged_at="2026-12-15T10:00:00+08:00",
        judge_cost_usd=0.02,
        scores=[
            CriterionScore(criterion_id="comp", weight=40, score=7.0, evidence="e1c"),
            CriterionScore(criterion_id="fun", weight=60, score=7.0, evidence="e1f"),
        ],
        weighted_total=70.0,
        strengths=["s1"],
        weaknesses=["w1"],
        overall_comment="c1",
        sandbox_backend="seatbelt",
    )
    r2 = SingleJudgeResult(
        judge_slug="jb",
        judge_model="prov/jb",
        judge_thinking="medium",
        candidate_id="Candidate-2",
        judged_at="2026-12-15T10:00:01+08:00",
        judge_cost_usd=0.03,
        scores=[
            CriterionScore(criterion_id="comp", weight=40, score=8.0, evidence="e2c"),
            CriterionScore(criterion_id="fun", weight=60, score=8.0, evidence="e2f"),
        ],
        weighted_total=80.0,
        strengths=["s2"],
        weaknesses=["w2"],
        overall_comment="c2",
        sandbox_backend="seatbelt",
    )
    r3 = SingleJudgeResult(
        judge_slug="jc",
        judge_model="prov/jc",
        judge_thinking="high",
        candidate_id="Candidate-3",
        judged_at="2026-12-15T10:00:02+08:00",
        judge_cost_usd=0.04,
        scores=[
            CriterionScore(criterion_id="comp", weight=40, score=9.0, evidence="e3c"),
            CriterionScore(criterion_id="fun", weight=60, score=9.0, evidence="e3f"),
        ],
        weighted_total=90.0,
        strengths=["s3"],
        weaknesses=["w3"],
        overall_comment="c3",
        sandbox_backend="seatbelt",
    )

    agg3 = aggregate_judge_results([r1, r2, r3], ev.rubric)
    assert agg3.schema_version == 2
    assert agg3.judge_count == 3
    assert agg3.error is None
    assert agg3.weighted_total == 80.0
    assert agg3.score_std == 8.16
    assert agg3.score_spread == 20.0
    assert agg3.judge_cost_usd == pytest.approx(0.09)
    assert agg3.overall_comment == ""
    assert agg3.strengths == []
    assert agg3.weaknesses == []
    assert [s.criterion_id for s in agg3.scores] == ["comp", "fun"]
    assert agg3.scores[0].score == 8.0
    assert agg3.scores[0].score_std == 0.82
    assert agg3.scores[0].score_spread == 2.0
    assert agg3.scores[0].evidence == ""
    assert agg3.sandbox_backend == "seatbelt"

    # Single judge preserves evidence and text summary
    agg1 = aggregate_judge_results([r1], ev.rubric)
    assert agg1.judge_count == 1
    assert agg1.weighted_total == 70.0
    assert agg1.score_std == 0.0
    assert agg1.score_spread == 0.0
    assert agg1.overall_comment == "c1"
    assert agg1.strengths == ["s1"]
    assert agg1.weaknesses == ["w1"]
    assert agg1.scores[0].evidence == "e1c"

    # Strict all-or-nothing on partial failure
    r3_fail = r3.model_copy(
        update={
            "scores": [],
            "weighted_total": None,
            "error": "Judge timed out",
        }
    )
    agg_fail = aggregate_judge_results([r1, r2, r3_fail], ev.rubric)
    assert agg_fail.weighted_total is None
    assert agg_fail.score_std is None
    assert agg_fail.score_spread is None
    assert agg_fail.scores == []
    assert agg_fail.error is not None
    assert "1/3 judge(s) failed" in agg_fail.error
    assert "jc: Judge timed out" in agg_fail.error
    assert "2/3 succeeded" in agg_fail.overall_comment
    assert len(agg_fail.judges) == 3
    assert agg_fail.judge_cost_usd == pytest.approx(0.09)


async def test_judge_candidate_three_judges_partial_failure_resume_and_auto_invalidation(
    tmp_path: Path,
):
    out_dir = tmp_path / "output"
    ev = _sample_eval()
    model_spec = ModelSpec(slug="m1", model="prov/m1", thinking="high")
    pair_dir = out_dir / model_spec.slug / ev.slug
    shots = pair_dir / ".fair-eval" / "screenshots"
    shots.mkdir(parents=True)
    (pair_dir / "snake.html").write_text("<h1>Snake</h1>", encoding="utf-8")
    (shots / "snake-initial.png").write_bytes(b"PNG")
    (pair_dir / ".fair-eval" / "verify.json").write_text(
        _sample_verify().model_dump_json(), encoding="utf-8"
    )

    calls_file = tmp_path / "calls.jsonl"
    mode_file = tmp_path / "mode.txt"
    mode_file.write_text("fail_jb", encoding="utf-8")

    fake_omp = tmp_path / "omp"
    fake_omp.write_text(
        f"""#!/usr/bin/env python3
import json, pathlib, sys
args = sys.argv[1:]
model = next(a.split("=", 1)[1] for a in args if a.startswith("--model="))
thinking = next((a.split("=", 1)[1] for a in args if a.startswith("--thinking=")), None)
with open({str(calls_file)!r}, "a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"model": model, "thinking": thinking}}) + "\\n")

mode = pathlib.Path({str(mode_file)!r}).read_text(encoding="utf-8").strip()
if model == "prov/jb" and mode == "fail_jb":
    sys.stderr.write("temporary provider error")
    sys.exit(1)

prompt = args[-1]
cid = "Candidate-" + prompt.split("Candidate-")[1].split()[0].strip(".,:")
score_map = {{"prov/ja": 7.0, "prov/jb": 8.0, "prov/jc": 9.0, "prov/jd": 10.0}}
val = score_map[model]
out = {{
    "candidate_id": cid,
    "scores": [
        {{"criterion_id": "comp", "score": val, "evidence": f"from {{model}}"}},
        {{"criterion_id": "fun", "score": val, "evidence": f"from {{model}}"}},
    ],
    "strengths": [model],
    "weaknesses": [],
    "overall_comment": f"comment {{model}}",
}}
print(json.dumps({{"type": "yield", "data": out, "cost_usd": 0.01}}))
sys.exit(0)
""",
        encoding="utf-8",
    )
    fake_omp.chmod(fake_omp.stat().st_mode | stat.S_IEXEC)

    judges_v1 = [
        JudgeConfig(slug="ja", model="prov/ja", thinking="high"),
        JudgeConfig(slug="jb", model="prov/jb", thinking="medium"),
        JudgeConfig(slug="jc", model="prov/jc", thinking="high"),
    ]

    # Run 1: jb fails twice -> ja & jc cached, aggregated weighted_total is None
    res1, skipped1 = await judge_candidate(
        model_spec=model_spec,
        eval_cfg=ev,
        judge_cfg=judges_v1,
        output_dir=out_dir,
        omp_bin=str(fake_omp),
        sandbox=NoopSandbox(),
    )
    assert not skipped1
    assert res1.weighted_total is None
    assert res1.error is not None and "1/3 judge(s) failed" in res1.error
    assert (pair_dir / ".fair-eval" / "judges" / "ja.json").exists()
    assert (pair_dir / ".fair-eval" / "judges" / "jb.json").exists()
    assert (pair_dir / ".fair-eval" / "judges" / "jc.json").exists()

    # Run 2: jb fixed -> ONLY jb runs (1 call), ja & jc hit cache, aggregated total = 80.0
    calls_file.unlink()
    mode_file.write_text("ok", encoding="utf-8")
    res2, skipped2 = await judge_candidate(
        model_spec=model_spec,
        eval_cfg=ev,
        judge_cfg=judges_v1,
        output_dir=out_dir,
        omp_bin=str(fake_omp),
        sandbox=NoopSandbox(),
    )
    assert not skipped2
    assert res2.error is None
    assert res2.weighted_total == 80.0
    assert res2.score_std == 8.16
    assert res2.score_spread == 20.0
    calls2 = [json.loads(line) for line in calls_file.read_text(encoding="utf-8").splitlines()]
    assert calls2 == [{"model": "prov/jb", "thinking": "medium"}]

    # Run 3: unchanged config -> full cache hit (0 calls)
    calls_file.unlink()
    res3, skipped3 = await judge_candidate(
        model_spec=model_spec,
        eval_cfg=ev,
        judge_cfg=judges_v1,
        output_dir=out_dir,
        omp_bin=str(fake_omp),
        sandbox=NoopSandbox(),
    )
    assert skipped3
    assert res3.weighted_total == 80.0
    assert not calls_file.exists()

    # Run 4: change jb thinking only -> ONLY jb re-runs
    judges_v2 = [
        JudgeConfig(slug="ja", model="prov/ja", thinking="high"),
        JudgeConfig(slug="jb", model="prov/jb", thinking="high"),
        JudgeConfig(slug="jc", model="prov/jc", thinking="high"),
    ]
    res4, skipped4 = await judge_candidate(
        model_spec=model_spec,
        eval_cfg=ev,
        judge_cfg=judges_v2,
        output_dir=out_dir,
        omp_bin=str(fake_omp),
        sandbox=NoopSandbox(),
    )
    assert not skipped4
    assert res4.weighted_total == 80.0
    calls4 = [json.loads(line) for line in calls_file.read_text(encoding="utf-8").splitlines()]
    assert calls4 == [{"model": "prov/jb", "thinking": "high"}]

    # Run 5: remove jb from panel -> rebuilds judge.json from ja & jc caches with 0 omp calls
    calls_file.unlink()
    judges_v3 = [
        JudgeConfig(slug="ja", model="prov/ja", thinking="high"),
        JudgeConfig(slug="jc", model="prov/jc", thinking="high"),
    ]
    res5, skipped5 = await judge_candidate(
        model_spec=model_spec,
        eval_cfg=ev,
        judge_cfg=judges_v3,
        output_dir=out_dir,
        omp_bin=str(fake_omp),
        sandbox=NoopSandbox(),
    )
    assert not skipped5
    assert res5.judge_count == 2
    assert res5.weighted_total == 80.0  # (70 + 90) / 2
    assert res5.score_std == 10.0
    assert not calls_file.exists()


async def test_judge_candidate_legacy_v1_cache_compatibility(tmp_path: Path):
    out_dir = tmp_path / "output"
    ev = _sample_eval()
    model_spec = ModelSpec(slug="m1", model="prov/m1")
    meta_dir = out_dir / model_spec.slug / ev.slug / ".fair-eval"
    meta_dir.mkdir(parents=True)
    (out_dir / model_spec.slug / ev.slug / "index.html").write_text("<h1>Hi</h1>", encoding="utf-8")
    (meta_dir / "verify.json").write_text(_sample_verify().model_dump_json(), encoding="utf-8")
    (meta_dir / "judge.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "judge_model": "prov/judge",
                "judge_thinking": "high",
                "candidate_id": "Candidate-old1",
                "judged_at": "2026-12-14T21:05:00+08:00",
                "judge_cost_usd": 0.05,
                "skipped": False,
                "skip_reason": None,
                "scores": [
                    {"criterion_id": "comp", "weight": 40, "score": 8.0, "evidence": "good"},
                    {"criterion_id": "fun", "weight": 60, "score": 9.0, "evidence": "great"},
                ],
                "weighted_total": 86.0,
                "strengths": ["clean"],
                "weaknesses": [],
                "overall_comment": "v1 comment",
                "error": None,
                "sandbox_backend": "seatbelt",
            }
        ),
        encoding="utf-8",
    )

    # Matching single judge hits legacy v1 cache without invoking omp or overwriting judge.json
    res, skipped = await judge_candidate(
        model_spec=model_spec,
        eval_cfg=ev,
        judge_cfg=JudgeConfig(model="prov/judge", thinking="high"),
        output_dir=out_dir,
        omp_bin="nonexistent-omp",
        sandbox=NoopSandbox(),
    )
    assert skipped
    assert res.weighted_total == 86.0
    assert res.judge_count == 1
    assert res.overall_comment == "v1 comment"
    assert json.loads((meta_dir / "judge.json").read_text(encoding="utf-8"))["schema_version"] == 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_judge.py -k "aggregate or three_judges or legacy_v1" -v`
Expected: FAIL (`ImportError: cannot import name 'AggregatedCriterionScore'` / `SingleJudgeResult`).

- [ ] **Step 3: Implement multi-judge data models, aggregation, per-judge execution, and caching in `src/fair_eval/judge.py`**

In `src/fair_eval/judge.py`:
1. Add `statistics` to stdlib imports, `Field` to `pydantic` import, and `resolve_judge_configs` to `fair_eval.config` imports:

```python
import asyncio
import contextlib
import json
import logging
import os
import shutil
import signal
import statistics
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from fair_eval.config import (
    BenchmarkConfig,
    EvalConfig,
    JudgeConfig,
    ModelSpec,
    RubricItem,
    SandboxConfig,
    resolve_judge_configs,
)
```

2. Replace `CriterionScore` / `JudgeResult` (lines 46-70) with:

```python
class CriterionScore(BaseModel):
    criterion_id: str
    weight: int
    score: float
    evidence: str


class AggregatedCriterionScore(BaseModel):
    criterion_id: str
    weight: int
    score: float
    score_std: float = 0.0
    score_spread: float = 0.0
    evidence: str = ""


class SingleJudgeResult(BaseModel):
    schema_version: int = 1
    judge_slug: str
    judge_model: str
    judge_thinking: str | None = None
    candidate_id: str
    judged_at: str
    judge_cost_usd: float | None = None
    scores: list[CriterionScore]
    weighted_total: float | None = None
    strengths: list[str]
    weaknesses: list[str]
    overall_comment: str
    error: str | None = None
    sandbox_backend: str | None = None


class JudgeResult(BaseModel):
    schema_version: int = 2
    judged_at: str
    judge_count: int
    judges: list[SingleJudgeResult]
    judge_cost_usd: float | None = None
    skipped: bool = False
    skip_reason: str | None = None
    scores: list[AggregatedCriterionScore]
    weighted_total: float | None = None
    score_std: float | None = None
    score_spread: float | None = None
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    overall_comment: str = ""
    error: str | None = None
    sandbox_backend: str | None = None
```

3. Replace lines 380-640 (`judge_candidate` and `judge_matrix`) with `aggregate_judge_results`, cache helpers, `_run_single_judge`, `judge_candidate`, and `judge_matrix`:

```python
def aggregate_judge_results(
    single_results: Sequence[SingleJudgeResult],
    rubric: Sequence[RubricItem],
    *,
    judged_at: str | None = None,
    sandbox_backend: str | None = None,
) -> JudgeResult:
    """Aggregate M per-judge results into a single v2 JudgeResult (strict all-or-nothing)."""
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
        detail = "; ".join(
            f"{r.judge_slug}: {r.error or 'missing score'}" for r in failed
        )
        return JudgeResult(
            judged_at=ts,
            judge_count=count,
            judges=results,
            judge_cost_usd=total_cost,
            scores=[],
            weighted_total=None,
            score_std=None,
            score_spread=None,
            strengths=[],
            weaknesses=[],
            overall_comment=f"Judge panel incomplete ({count - len(failed)}/{count} succeeded).",
            error=f"{len(failed)}/{count} judge(s) failed: {detail}",
            sandbox_backend=resolved_backend,
        )

    totals = [float(r.weighted_total) for r in results if r.weighted_total is not None]
    weighted_total = round(statistics.fmean(totals), 2)
    score_std = round(statistics.pstdev(totals), 2) if count > 1 else 0.0
    score_spread = round(max(totals) - min(totals), 2) if count > 1 else 0.0

    score_maps = [{s.criterion_id: s for s in r.scores} for r in results]
    agg_scores: list[AggregatedCriterionScore] = []
    for item in rubric:
        c_vals = [m[item.id].score for m in score_maps]
        c_mean = round(statistics.fmean(c_vals), 2)
        c_std = round(statistics.pstdev(c_vals), 2) if count > 1 else 0.0
        c_spread = round(max(c_vals) - min(c_vals), 2) if count > 1 else 0.0
        c_ev = score_maps[0][item.id].evidence if count == 1 else ""
        agg_scores.append(
            AggregatedCriterionScore(
                criterion_id=item.id,
                weight=item.weight,
                score=c_mean,
                score_std=c_std,
                score_spread=c_spread,
                evidence=c_ev,
            )
        )

    if count == 1:
        strengths = list(results[0].strengths)
        weaknesses = list(results[0].weaknesses)
        overall_comment = results[0].overall_comment
    else:
        strengths = []
        weaknesses = []
        overall_comment = ""

    return JudgeResult(
        judged_at=ts,
        judge_count=count,
        judges=results,
        judge_cost_usd=total_cost,
        scores=agg_scores,
        weighted_total=weighted_total,
        score_std=score_std,
        score_spread=score_spread,
        strengths=strengths,
        weaknesses=weaknesses,
        overall_comment=overall_comment,
        error=None,
        sandbox_backend=resolved_backend,
    )


def _load_cached_single_judge(
    path: Path, verify_mtime: float, judge_cfg: JudgeConfig
) -> SingleJudgeResult | None:
    if not path.exists() or path.stat().st_mtime < verify_mtime:
        return None
    try:
        cached = SingleJudgeResult.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValidationError) as exc:
        logger.warning("Ignoring corrupt cached %s: %s", path, exc)
        return None
    if (
        cached.error is not None
        or cached.weighted_total is None
        or cached.judge_model != judge_cfg.model
        or cached.judge_thinking != judge_cfg.thinking
    ):
        return None
    return cached


def _load_legacy_v1_judge_if_matching(
    judge_json_path: Path,
    verify_mtime: float,
    judge_cfg: JudgeConfig,
    rubric: Sequence[RubricItem],
) -> JudgeResult | None:
    if not judge_json_path.exists() or judge_json_path.stat().st_mtime < verify_mtime:
        return None
    try:
        raw = json.loads(judge_json_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    if raw.get("schema_version", 1) != 1 or "judge_model" not in raw:
        return None
    if (
        raw.get("skipped")
        or raw.get("error") is not None
        or raw.get("weighted_total") is None
        or raw.get("judge_model") != judge_cfg.model
        or raw.get("judge_thinking") != judge_cfg.thinking
    ):
        return None
    try:
        slug = judge_cfg.slug or "judge"
        single = SingleJudgeResult(
            judge_slug=slug,
            judge_model=str(raw["judge_model"]),
            judge_thinking=raw.get("judge_thinking"),
            candidate_id=str(raw.get("candidate_id", "Candidate-v1")),
            judged_at=str(raw.get("judged_at", _now_iso())),
            judge_cost_usd=raw.get("judge_cost_usd"),
            scores=[CriterionScore.model_validate(s) for s in raw.get("scores", [])],
            weighted_total=float(raw["weighted_total"]),
            strengths=[str(x) for x in raw.get("strengths", [])],
            weaknesses=[str(x) for x in raw.get("weaknesses", [])],
            overall_comment=str(raw.get("overall_comment", "")),
            error=None,
            sandbox_backend=raw.get("sandbox_backend"),
        )
        return aggregate_judge_results(
            [single],
            rubric,
            judged_at=single.judged_at,
            sandbox_backend=single.sandbox_backend,
        )
    except (KeyError, TypeError, ValidationError, ValueError):
        return None


def _judge_result_matches_configs(
    existing: JudgeResult, judge_cfgs: Sequence[JudgeConfig]
) -> bool:
    actual = [(j.judge_slug, j.judge_model, j.judge_thinking) for j in existing.judges]
    expected = [(j.slug, j.model, j.thinking) for j in judge_cfgs]
    return existing.schema_version == 2 and existing.judge_count == len(judge_cfgs) and actual == expected


async def _run_single_judge(
    *,
    pair_dir: Path,
    eval_cfg: EvalConfig,
    verify_res: VerifyResult,
    judge_cfg: JudgeConfig,
    references_dir: Path,
    omp_bin: str,
    backend: SandboxBackend,
    sandbox_cfg: SandboxConfig,
    effective_deny: tuple[Path, ...],
    weight_map: dict[str, int],
    schema_obj: dict[str, Any],
    single_json_path: Path,
    semaphore: asyncio.Semaphore | None = None,
) -> SingleJudgeResult:
    judge_slug = judge_cfg.slug or "judge"
    sem_ctx: contextlib.AbstractAsyncContextManager[Any] = (
        semaphore if semaphore is not None else contextlib.nullcontext()
    )
    async with sem_ctx:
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
                    result = SingleJudgeResult(
                        judge_slug=judge_slug,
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
                weighted_total=None,
                strengths=[],
                weaknesses=[],
                overall_comment="Judge evaluation failed after retry.",
                error=last_error or "Unknown judge error",
                sandbox_backend=backend.name,
            )
            atomic_write_json(single_json_path, failed_result.model_dump())
            return failed_result


async def judge_candidate(
    model_spec: ModelSpec,
    eval_cfg: EvalConfig,
    judge_cfg: JudgeConfig | Sequence[JudgeConfig],
    output_dir: Path,
    omp_bin: str = "omp",
    force: bool = False,
    references_root: Path | None = None,
    *,
    semaphore: asyncio.Semaphore | None = None,
    sandbox: SandboxBackend | None = None,
    sandbox_cfg: SandboxConfig | None = None,
    deny_paths: Sequence[Path] = (),
) -> tuple[JudgeResult, bool]:
    """Run blind multimodal Judge panel evaluation for a single `(model, eval)` pair."""
    raw_judges = [judge_cfg] if isinstance(judge_cfg, JudgeConfig) else list(judge_cfg)
    judge_cfgs = resolve_judge_configs(raw_judges)

    pair_dir = ensure_within_dir(output_dir / model_spec.slug / eval_cfg.slug, output_dir)
    meta_dir = pair_dir / ".fair-eval"
    verify_json_path = meta_dir / "verify.json"
    judge_json_path = meta_dir / "judge.json"
    judges_dir = meta_dir / "judges"

    if not verify_json_path.exists():
        return (
            JudgeResult(
                judged_at=_now_iso(),
                judge_count=len(judge_cfgs),
                judges=[],
                skipped=True,
                skip_reason="verify.json missing",
                scores=[],
                weighted_total=None,
                overall_comment="Skipped because verification did not run.",
            ),
            True,
        )

    verify_mtime = verify_json_path.stat().st_mtime
    if not force and len(judge_cfgs) == 1:
        only_cfg = judge_cfgs[0]
        only_single_path = judges_dir / f"{only_cfg.slug}.json"
        if not only_single_path.exists():
            legacy_v1 = _load_legacy_v1_judge_if_matching(
                judge_json_path, verify_mtime, only_cfg, eval_cfg.rubric
            )
            if legacy_v1 is not None:
                return legacy_v1, True

    verify_res = VerifyResult.model_validate_json(verify_json_path.read_text(encoding="utf-8"))
    if verify_res.skipped or verify_res.found_html_count == 0:
        skipped_res = JudgeResult(
            judged_at=_now_iso(),
            judge_count=len(judge_cfgs),
            judges=[],
            skipped=True,
            skip_reason=verify_res.skip_reason or "No HTML artifacts to judge",
            scores=[],
            weighted_total=0.0,
            score_std=0.0,
            score_spread=0.0,
            weaknesses=["No HTML artifacts produced"],
            overall_comment="Candidate produced no verifiable HTML output.",
        )
        atomic_write_json(judge_json_path, skipped_res.model_dump())
        return skipped_res, False

    results_by_slug: dict[str, SingleJudgeResult] = {}
    missing_cfgs: list[JudgeConfig] = []
    for j_cfg in judge_cfgs:
        slug = j_cfg.slug or "judge"
        single_path = judges_dir / f"{slug}.json"
        cached_single = (
            None if force else _load_cached_single_judge(single_path, verify_mtime, j_cfg)
        )
        if cached_single is not None:
            results_by_slug[slug] = cached_single
        else:
            missing_cfgs.append(j_cfg)

    any_ran = bool(missing_cfgs)
    if missing_cfgs:
        cfg = sandbox_cfg if sandbox_cfg is not None else SandboxConfig()
        backend = sandbox if sandbox is not None else resolve_sandbox_backend(cfg)
        backend.check_available()

        ref_base = references_root if references_root is not None else output_dir
        references_dir = ensure_within_dir(ref_base / "_references" / eval_cfg.slug, ref_base)
        schema_obj = build_judge_schema(eval_cfg)
        weight_map = {r.id: r.weight for r in eval_cfg.rubric}
        effective_deny: tuple[Path, ...] = tuple(
            dict.fromkeys(
                [*(Path(p) for p in deny_paths), output_dir.resolve(), ref_base.resolve()]
            )
        )

        judges_dir.mkdir(parents=True, exist_ok=True)
        new_results = await asyncio.gather(
            *[
                _run_single_judge(
                    pair_dir=pair_dir,
                    eval_cfg=eval_cfg,
                    verify_res=verify_res,
                    judge_cfg=j_cfg,
                    references_dir=references_dir,
                    omp_bin=omp_bin,
                    backend=backend,
                    sandbox_cfg=cfg,
                    effective_deny=effective_deny,
                    weight_map=weight_map,
                    schema_obj=schema_obj,
                    single_json_path=judges_dir / f"{j_cfg.slug}.json",
                    semaphore=semaphore,
                )
                for j_cfg in missing_cfgs
            ]
        )
        for j_cfg, single_res in zip(missing_cfgs, new_results, strict=True):
            results_by_slug[j_cfg.slug or "judge"] = single_res

    ordered_results = [results_by_slug[j_cfg.slug or "judge"] for j_cfg in judge_cfgs]

    if not force and not any_ran and judge_json_path.exists() and judge_json_path.stat().st_mtime >= verify_mtime:
        try:
            existing_agg = JudgeResult.model_validate_json(
                judge_json_path.read_text(encoding="utf-8")
            )
            if (
                existing_agg.error is None
                and not existing_agg.skipped
                and _judge_result_matches_configs(existing_agg, judge_cfgs)
            ):
                return existing_agg, True
        except (OSError, UnicodeDecodeError, ValidationError) as exc:
            logger.warning("Ignoring corrupt cached %s: %s", judge_json_path, exc)

    aggregated = aggregate_judge_results(ordered_results, eval_cfg.rubric)
    atomic_write_json(judge_json_path, aggregated.model_dump())
    return aggregated, False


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
    """Judge all selected `(model, eval)` pairs."""
    cfg = sandbox_cfg if sandbox_cfg is not None else config.sandbox
    backend = sandbox if sandbox is not None else resolve_sandbox_backend(cfg)
    backend.check_available()

    judge_cfgs = config.effective_judges
    results: list[tuple[str, str, JudgeResult, bool]] = []
    for m in models:
        for ev in evals:
            res, skipped = await judge_candidate(
                model_spec=m,
                eval_cfg=ev,
                judge_cfg=judge_cfgs,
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

- [ ] **Step 4: Run tests and lint to verify Task 2 passes**

Run: `uv run pytest tests/test_judge.py -v && uv run ruff check src/fair_eval/judge.py tests/test_judge.py`
Expected: All existing and new tests in `tests/test_judge.py` PASS and `ruff check` reports 0 errors.

- [ ] **Step 5: Commit Task 2**

```bash
git add src/fair_eval/judge.py tests/test_judge.py
git commit -m "feat: add multi-judge models, aggregation math, and per-judge caching"
```

---

### Task 3: Concurrent `judge_matrix()` Scheduling with Shared `asyncio.Semaphore`

**Files:**
- Modify: `src/fair_eval/judge.py` (`judge_matrix` and imports)
- Test: `tests/test_judge.py`

**Interfaces:**
- Consumes: `effective_judge_concurrency` (`src/fair_eval/config.py`), `judge_candidate(..., semaphore=...)` (Task 2).
- Produces: `judge_matrix(..., concurrency: int | None = None, ...)` scheduling all `(model, eval, judge)` jobs concurrently under a single shared `asyncio.Semaphore`, returning results in deterministic `(models, evals)` order.

- [ ] **Step 1: Write the failing test in `tests/test_judge.py`**

Append to `tests/test_judge.py`:

```python
async def test_judge_matrix_respects_semaphore_concurrency_and_order(tmp_path: Path):
    from fair_eval.config import DefaultsConfig

    out_dir = tmp_path / "output"
    ev = _sample_eval()
    models = [
        ModelSpec(slug="m1", model="prov/m1"),
        ModelSpec(slug="m2", model="prov/m2"),
    ]
    for m in models:
        pair_dir = out_dir / m.slug / ev.slug
        shots = pair_dir / ".fair-eval" / "screenshots"
        shots.mkdir(parents=True)
        (pair_dir / "snake.html").write_text("<h1>Snake</h1>", encoding="utf-8")
        (shots / "snake-initial.png").write_bytes(b"PNG")
        (pair_dir / ".fair-eval" / "verify.json").write_text(
            _sample_verify().model_dump_json(), encoding="utf-8"
        )

    active_file = tmp_path / "active.txt"
    peak_file = tmp_path / "peak.txt"
    lock_file = tmp_path / "lock.txt"
    active_file.write_text("0", encoding="utf-8")
    peak_file.write_text("0", encoding="utf-8")

    fake_omp = tmp_path / "omp"
    fake_omp.write_text(
        f"""#!/usr/bin/env python3
import fcntl, json, pathlib, sys, time
lock_p = pathlib.Path({str(lock_file)!r})
active_p = pathlib.Path({str(active_file)!r})
peak_p = pathlib.Path({str(peak_file)!r})
with open(lock_p, "w") as lf:
    fcntl.flock(lf, fcntl.LOCK_EX)
    cur = int(active_p.read_text()) + 1
    active_p.write_text(str(cur))
    peak = max(int(peak_p.read_text()), cur)
    peak_p.write_text(str(peak))
time.sleep(0.12)
with open(lock_p, "w") as lf:
    fcntl.flock(lf, fcntl.LOCK_EX)
    cur = int(active_p.read_text()) - 1
    active_p.write_text(str(cur))

prompt = sys.argv[-1]
cid = "Candidate-" + prompt.split("Candidate-")[1].split()[0].strip(".,:")
model = next(a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--model="))
val = 8.0 if model == "prov/ja" else 9.0
out = {{
    "candidate_id": cid,
    "scores": [
        {{"criterion_id": "comp", "score": val, "evidence": "ok"}},
        {{"criterion_id": "fun", "score": val, "evidence": "ok"}},
    ],
    "strengths": ["ok"],
    "weaknesses": [],
    "overall_comment": "ok",
}}
print(json.dumps({{"type": "yield", "data": out, "cost_usd": 0.01}}))
sys.exit(0)
""",
        encoding="utf-8",
    )
    fake_omp.chmod(fake_omp.stat().st_mode | stat.S_IEXEC)

    cfg = BenchmarkConfig(
        defaults=DefaultsConfig(concurrency=1, judge_concurrency=2),
        judges=[
            JudgeConfig(slug="ja", model="prov/ja"),
            JudgeConfig(slug="jb", model="prov/jb"),
            JudgeConfig(slug="jc", model="prov/jc"),
        ],
        models=models,
    )
    # Override concurrency=3 over defaults.judge_concurrency=2 -> 2 models * 3 judges = 6 jobs, peak <= 3 and >= 2
    res = await judge_matrix(
        cfg,
        models,
        [ev],
        out_dir,
        omp_bin=str(fake_omp),
        concurrency=3,
        sandbox=NoopSandbox(),
    )
    assert [(m, e) for m, e, _, _ in res] == [("m1", "arcade-games"), ("m2", "arcade-games")]
    assert all(r.weighted_total == pytest.approx(86.67) and not sk for _, _, r, sk in res)
    peak = int(peak_file.read_text())
    assert 2 <= peak <= 3
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_judge.py::test_judge_matrix_respects_semaphore_concurrency_and_order -v`
Expected: FAIL (`TypeError: judge_matrix() got an unexpected keyword argument 'concurrency'`).

- [ ] **Step 3: Update `judge_matrix()` in `src/fair_eval/judge.py`**

Add `effective_judge_concurrency` to imports from `fair_eval.config` in `src/fair_eval/judge.py`, and replace `judge_matrix()` with:

```python
async def judge_matrix(
    config: BenchmarkConfig,
    models: list[ModelSpec],
    evals: list[EvalConfig],
    output_dir: Path,
    omp_bin: str = "omp",
    force: bool = False,
    references_root: Path | None = None,
    *,
    concurrency: int | None = None,
    sandbox: SandboxBackend | None = None,
    sandbox_cfg: SandboxConfig | None = None,
    deny_paths: Sequence[Path] = (),
) -> list[tuple[str, str, JudgeResult, bool]]:
    """Judge all selected `(model, eval)` pairs with Semaphore-bounded concurrency."""
    cfg = sandbox_cfg if sandbox_cfg is not None else config.sandbox
    backend = sandbox if sandbox is not None else resolve_sandbox_backend(cfg)
    backend.check_available()

    effective_conc = effective_judge_concurrency(config.defaults, concurrency)
    semaphore = asyncio.Semaphore(effective_conc)
    judge_cfgs = config.effective_judges

    async def _run_pair(
        m: ModelSpec, ev: EvalConfig
    ) -> tuple[str, str, JudgeResult, bool]:
        res, skipped = await judge_candidate(
            model_spec=m,
            eval_cfg=ev,
            judge_cfg=judge_cfgs,
            output_dir=output_dir,
            omp_bin=omp_bin,
            force=force,
            references_root=references_root,
            semaphore=semaphore,
            sandbox=backend,
            sandbox_cfg=cfg,
            deny_paths=deny_paths,
        )
        return (m.slug, ev.slug, res, skipped)

    tasks = [_run_pair(m, ev) for m in models for ev in evals]
    return list(await asyncio.gather(*tasks))
```

- [ ] **Step 4: Run tests and lint to verify Task 3 passes**

Run: `uv run pytest tests/test_judge.py -v && uv run ruff check src/fair_eval/judge.py tests/test_judge.py`
Expected: All tests in `tests/test_judge.py` PASS and `ruff check` reports 0 errors.

- [ ] **Step 5: Commit Task 3**

```bash
git add src/fair_eval/judge.py tests/test_judge.py
git commit -m "feat: add semaphore-bounded concurrent judge_matrix scheduling"
```

---

### Task 4: Minimalist Reporter (`summary.json` v2, `leaderboard.md`, `report.html.j2`) & v1 Backward Compatibility

**Files:**
- Modify: `src/fair_eval/reporter.py:1-325`
- Modify: `src/fair_eval/templates/report.html.j2:49-195`
- Test: `tests/test_reporter.py`

**Interfaces:**
- Consumes: `BenchmarkConfig.effective_judges`, v1 and v2 `.fair-eval/judge.json` files.
- Produces: `generate_reports()` outputting `summary.json` (`schema_version: 2`, `judges`, `judge`, `avg_score_std`, `eval_score_stds`, `by_eval.*.{score_std,score_spread,judge_count,judges}`), minimalist `±SD` in `leaderboard.md` & `report.html`.

- [ ] **Step 1: Write the failing test in `tests/test_reporter.py`**

Append to `tests/test_reporter.py`:

```python
def test_generate_reports_multi_judge_minimalist_and_summary_v2(tmp_path: Path):
    out_dir = tmp_path / "output"
    cfg = BenchmarkConfig(
        judges=[
            JudgeConfig(slug="ja", model="prov/ja", thinking="high"),
            JudgeConfig(slug="jb", model="prov/jb", thinking="medium"),
            JudgeConfig(slug="jc", model="prov/jc", thinking="high"),
        ],
        models=[
            ModelSpec(slug="m-alpha", model="prov/alpha", thinking="high"),
        ],
    )
    ev1 = EvalConfig(
        slug="eval-one",
        title="Eval One",
        tools=["read"],
        rubric=[RubricItem(id="q", name="Quality", weight=100, description="Q")],
        prompt="p1",
    )
    ev2 = EvalConfig(
        slug="eval-two",
        title="Eval Two",
        tools=["read"],
        rubric=[RubricItem(id="q", name="Quality", weight=100, description="Q")],
        prompt="p2",
    )

    for ev_slug, total, std, spread in (
        ("eval-one", 84.5, 3.2, 7.5),
        ("eval-two", 85.9, 2.4, 5.0),
    ):
        _seed_pair(out_dir, "m-alpha", ev_slug, score=None, cost=0.10, passed=True)
        meta = out_dir / "m-alpha" / ev_slug / ".fair-eval"
        (meta / "judge.json").write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "judged_at": "2026-12-15T12:00:00+08:00",
                    "judge_count": 3,
                    "judges": [
                        {
                            "schema_version": 1,
                            "judge_slug": "ja",
                            "judge_model": "prov/ja",
                            "judge_thinking": "high",
                            "candidate_id": "Candidate-a",
                            "judged_at": "2026-12-15T12:00:00+08:00",
                            "judge_cost_usd": 0.01,
                            "scores": [
                                {
                                    "criterion_id": "q",
                                    "weight": 100,
                                    "score": 8.0,
                                    "evidence": "SECRET_EVIDENCE_SHOULD_NOT_BE_IN_HTML",
                                }
                            ],
                            "weighted_total": 80.0,
                            "strengths": ["ok"],
                            "weaknesses": [],
                            "overall_comment": "SECRET_COMMENT_SHOULD_NOT_BE_IN_HTML",
                        }
                    ],
                    "judge_cost_usd": 0.03,
                    "skipped": False,
                    "skip_reason": None,
                    "scores": [
                        {
                            "criterion_id": "q",
                            "weight": 100,
                            "score": total / 10.0,
                            "score_std": std / 10.0,
                            "score_spread": spread / 10.0,
                            "evidence": "",
                        }
                    ],
                    "weighted_total": total,
                    "score_std": std,
                    "score_spread": spread,
                    "strengths": [],
                    "weaknesses": [],
                    "overall_comment": "",
                    "error": None,
                }
            ),
            encoding="utf-8",
        )

    summary_p, md_p, html_p = generate_reports(cfg, [ev1, ev2], out_dir)
    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    assert summary["schema_version"] == 2
    assert summary["judge"] is None
    assert len(summary["judges"]) == 3
    row = summary["leaderboard"][0]
    assert row["avg_score"] == 85.2
    assert row["avg_score_std"] == 2.8
    assert row["eval_score_stds"] == {"eval-one": 3.2, "eval-two": 2.4}
    entry1 = summary["by_eval"]["eval-one"][0]
    assert entry1["score_std"] == 3.2
    assert entry1["score_spread"] == 7.5
    assert entry1["judge_count"] == 3
    assert len(entry1["judges"]) == 1

    md_text = md_p.read_text(encoding="utf-8")
    assert "Judges (3):" in md_text
    assert "85.20 (±2.8)" in md_text
    assert "84.5 (±3.2)" in md_text

    html_text = html_p.read_text(encoding="utf-8")
    assert "Judges (3):" in html_text
    assert "85.20 (±2.8)" in html_text
    assert "84.5/100 (±3.2)" in html_text
    assert "Spread: 7.5 · 3 judges" in html_text
    assert "SECRET_EVIDENCE_SHOULD_NOT_BE_IN_HTML" not in html_text
    assert "SECRET_COMMENT_SHOULD_NOT_BE_IN_HTML" not in html_text
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_reporter.py::test_generate_reports_multi_judge_minimalist_and_summary_v2 -v`
Expected: FAIL (`KeyError: 'avg_score_std'` / `assert summary["schema_version"] == 2`).

- [ ] **Step 3: Update `src/fair_eval/reporter.py` and `src/fair_eval/templates/report.html.j2`**

Update `src/fair_eval/reporter.py`:
1. Import `JudgeConfig` in line 10:
```python
from fair_eval.config import (
    BenchmarkConfig,
    EvalConfig,
    JudgeConfig,
    ModelSpec,
    effective_thinking,
)
```

2. Add `_format_judges_summary` helper and update `_collect_pair_artifacts`, `_aggregate_results`, `_build_markdown`, and `generate_reports`:

```python
def _format_judges_summary(judges: list[JudgeConfig], *, markdown: bool = False) -> str:
    if len(judges) == 1:
        j = judges[0]
        if markdown:
            return f"Judge: `{j.model}` (thinking: `{j.thinking}`)"
        return f"Judge: {j.model} (thinking: {j.thinking or 'default'})"
    joined = ", ".join(f"{j.model} ({j.thinking or 'default'})" for j in judges)
    return f"Judges ({len(judges)}): {joined}"
```

In `_collect_pair_artifacts`:

```python
    v_passed = bool(verify_data and verify_data.get("passed"))
    verify_errors = (verify_data.get("summary_errors") or []) if verify_data else []
    j_score = _as_float(judge_data.get("weighted_total")) if judge_data else None
    judge_error = judge_data.get("error") if judge_data else None

    if judge_data and judge_data.get("schema_version", 1) >= 2:
        judge_count = int(judge_data.get("judge_count") or 1)
        score_std = _as_float(judge_data.get("score_std")) if judge_count > 1 else None
        score_spread = _as_float(judge_data.get("score_spread")) if judge_count > 1 else None
        raw_judges = judge_data.get("judges") or []
    else:
        judge_count = 1
        score_std = None
        score_spread = None
        raw_judges = [judge_data] if judge_data else []
```

And in the `entry` dict inside `_collect_pair_artifacts`:

```python
    entry = {
        "model_slug": model_spec.slug,
        "model_id": model_spec.model,
        "thinking": thinking,
        "run_status": run_status,
        "run_error": run_error,
        "verify_passed": v_passed,
        "verify_errors": verify_errors,
        "judge_score": j_score,
        "score_std": score_std,
        "score_spread": score_spread,
        "judge_count": judge_count,
        "judge_error": judge_error,
        "scores": (judge_data.get("scores") or []) if judge_data else [],
        "judges": raw_judges,
        "overall_comment": (judge_data.get("overall_comment") or "") if judge_data else "",
        "html_links": html_links,
        "screenshots": screenshots,
    }
```

In `_aggregate_results`:

```python
    for model_spec in selected_models:
        thinking = effective_thinking(model_spec, config.defaults)
        eval_scores: dict[str, float | None] = {}
        eval_score_stds: dict[str, float | None] = {}
        valid_scores: list[float] = []
        valid_stds: list[float] = []
        verify_passed = 0
        total_duration = 0.0
        total_cost: float | None = None

        for ev in evals:
            entry, duration, cost, v_passed, j_score = _collect_pair_artifacts(
                model_spec, thinking, ev, output_dir
            )
            if duration is not None:
                total_duration += duration
            if cost is not None:
                total_cost = (total_cost or 0.0) + cost
            if v_passed:
                verify_passed += 1
            eval_scores[ev.slug] = j_score
            e_std = entry["score_std"]
            eval_score_stds[ev.slug] = (
                e_std if j_score is not None and entry["judge_count"] > 1 else None
            )
            if j_score is not None:
                valid_scores.append(j_score)
                if eval_score_stds[ev.slug] is not None:
                    valid_stds.append(float(eval_score_stds[ev.slug]))
            by_eval[ev.slug].append(entry)

        avg_score = round(sum(valid_scores) / len(valid_scores), 2) if valid_scores else None
        avg_score_std = round(sum(valid_stds) / len(valid_stds), 2) if valid_stds else None
        score_per_dollar = (
            round(avg_score / total_cost, 2)
            if avg_score is not None and total_cost is not None and total_cost > 0
            else None
        )
        leaderboard.append(
            {
                "model_slug": model_spec.slug,
                "model_id": model_spec.model,
                "thinking": thinking,
                "avg_score": avg_score,
                "avg_score_std": avg_score_std,
                "eval_scores": eval_scores,
                "eval_score_stds": eval_score_stds,
                "verify_passed": verify_passed,
                "eval_total": len(evals),
                "total_duration_sec": round(total_duration, 2),
                "total_cost_usd": round(total_cost, 6) if total_cost is not None else None,
                "score_per_dollar": score_per_dollar,
            }
        )
```

In `_build_markdown`:

```python
    judges = config.effective_judges
    md_lines = [
        "# fair-eval Leaderboard",
        "",
        *([f"- Trial: `{trial_id}`"] if trial_id is not None else []),
        f"- Generated: `{generated_at}`",
        f"- {_format_judges_summary(judges, markdown=True)}",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for idx, row in enumerate(leaderboard, start=1):
        if row["avg_score"] is not None:
            avg_s = (
                f"{row['avg_score']:.2f} (±{row['avg_score_std']:.1f})"
                if row.get("avg_score_std") is not None
                else f"{row['avg_score']:.2f}"
            )
        else:
            avg_s = "N/A"
        cost_s = f"${row['total_cost_usd']:.4f}" if row["total_cost_usd"] is not None else "N/A"
        spd_s = f"{row['score_per_dollar']:.1f}" if row["score_per_dollar"] is not None else "N/A"
        ev_cells = []
        for e in evals:
            sc = row["eval_scores"].get(e.slug)
            st = (row.get("eval_score_stds") or {}).get(e.slug)
            if sc is None:
                ev_cells.append("N/A")
            elif st is not None:
                ev_cells.append(f"{sc:.1f} (±{st:.1f})")
            else:
                ev_cells.append(f"{sc:.1f}")
```

In `generate_reports`:

```python
    effective_judges = config.effective_judges
    summary = {
        "schema_version": 2,
        "trial_id": trial_id,
        "generated_at": generated_at,
        "judge": effective_judges[0].model_dump() if len(effective_judges) == 1 else None,
        "judges": [j.model_dump() for j in effective_judges],
        "evals": [ev.slug for ev in evals],
        "leaderboard": leaderboard,
        "by_eval": by_eval,
    }
```

And pass `judge_summary=_format_judges_summary(effective_judges, markdown=False)` to `template.render(...)`.

In `src/fair_eval/templates/report.html.j2`:
1. Line 49: `.bar-row { display: grid; grid-template-columns: 120px 1fr 96px; align-items: center; gap: 8px; margin: 4px 0; font-size: 12px; }`
2. Line 59: `<p>{% if trial_id %}Trial {{ trial_id }} · {% endif %}Generated at {{ generated_at }} · {{ judge_summary }}</p>`
3. Lines 84-88:
```jinja2
          <td><strong>{{ '%.2f'|format(row.avg_score) if row.avg_score is not none else 'N/A' }}{% if row.avg_score is not none and row.avg_score_std is not none %} (±{{ '%.1f'|format(row.avg_score_std) }}){% endif %}</strong></td>
          {% for ev in evals %}
            {% set cell = row.eval_scores.get(ev.slug) %}
            {% set cell_std = (row.eval_score_stds or {}).get(ev.slug) %}
            <td>{{ '%.1f'|format(cell) if cell is not none else 'N/A' }}{% if cell is not none and cell_std is not none %} (±{{ '%.1f'|format(cell_std) }}){% endif %}</td>
          {% endfor %}
```
4. Lines 138-142:
```jinja2
              {% if item.judge_score is not none %}
                {% if item.judge_count > 1 and item.score_std is not none %}
                  <strong title="Spread: {{ '%.1f'|format(item.score_spread or 0.0) }} · {{ item.judge_count }} judges">{{ '%.1f'|format(item.judge_score) }}/100 (±{{ '%.1f'|format(item.score_std) }})</strong>
                {% else %}
                  <strong>{{ '%.1f'|format(item.judge_score) }}/100</strong>
                {% endif %}
              {% else %}
                <strong>N/A</strong>
              {% endif %}
```
5. Lines 172-184:
```jinja2
            {% if item.scores %}
              {% for sc in item.scores %}
              <div class="bar-row">
                <span>{{ sc.criterion_id }} ({{ sc.weight }}%)</span>
                <div class="bar-bg"><div class="bar-fill" style="width: {{ (sc.score * 10)|round(1) }}%"></div></div>
                <span>{{ '%.1f'|format(sc.score) }}/10{% if item.judge_count > 1 and sc.score_std is not none %} (±{{ '%.1f'|format(sc.score_std) }}){% endif %}</span>
              </div>
              {% if item.judge_count <= 1 and sc.evidence %}
                <p style="margin:2px 0 8px;color:var(--muted)">{{ sc.evidence }}</p>
              {% endif %}
              {% endfor %}
            {% endif %}
            {% if item.judge_count <= 1 and item.overall_comment %}
              <p><strong>Judge:</strong> {{ item.overall_comment }}</p>
            {% endif %}
```

- [ ] **Step 4: Run tests and lint to verify Task 4 passes**

Run: `uv run pytest tests/test_reporter.py -v && uv run ruff check src/fair_eval/reporter.py tests/test_reporter.py`
Expected: All existing v1 compatibility tests and the new v2 multi-judge test PASS, and `ruff check` reports 0 errors.

- [ ] **Step 5: Commit Task 4**

```bash
git add src/fair_eval/reporter.py src/fair_eval/templates/report.html.j2 tests/test_reporter.py
git commit -m "feat: add minimalist multi-judge reporting with v1 backward compatibility"
```

---

### Task 5: CLI Integration (`judge --concurrency`, Panel Summary), README Documentation, and Multi-Judge E2E Test

**Files:**
- Modify: `src/fair_eval/cli.py:199-207,298-332,358-405`
- Modify: `README.md:15-88,118-129,207-255`
- Test: `tests/test_e2e_pipeline.py`

**Interfaces:**
- Consumes: `judge_matrix(..., concurrency=...)` (Task 3), `JudgeResult` (`judge_count`, `score_std`, `judges`) (Task 2), `generate_reports()` (Task 4).
- Produces: `fair-eval judge --concurrency N`, updated `_print_judge_summary()`, updated `README.md`, multi-judge E2E test.

- [ ] **Step 1: Write the failing E2E test in `tests/test_e2e_pipeline.py`**

Append to `tests/test_e2e_pipeline.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_e2e_pipeline.py::test_multi_model_judge_e2e_pipeline -v`
Expected: FAIL (`80.0 (±8.2, 3/3)` missing from output / `--concurrency` invalid option on `judge`).

- [ ] **Step 3: Update `src/fair_eval/cli.py` and `README.md`**

In `src/fair_eval/cli.py`:
1. Update `_print_judge_summary` (lines 199-207):

```python
def _print_judge_summary(results: list[tuple[str, str, JudgeResult, bool]]) -> None:
    for m_slug, e_slug, r, skipped in results:
        if skipped:
            tag = "skipped"
        elif r.weighted_total is None:
            if r.judge_count > 1:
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
```

2. Update `judge()` command (lines 298-332) to accept `concurrency: ConcurrencyOption = None` and pass `concurrency=concurrency` to `judge_matrix()`:

```python
@app.command()
def judge(
    config: ConfigOption = Path("config/models.yaml"),
    evals_dir: EvalsDirOption = Path("evals"),
    output_dir: OutputDirOption = Path("output"),
    trial: TrialOption = None,
    models: ModelsOption = None,
    evals: EvalsOption = None,
    concurrency: ConcurrencyOption = None,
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
                concurrency=concurrency,
                sandbox=backend,
                sandbox_cfg=cfg.sandbox,
                deny_paths=deny_paths,
            )
        )
        _print_judge_summary(results)
```

3. Update `_run_all_stages()` (lines 391-403) to pass `concurrency=concurrency` to `judge_matrix()`:

```python
    judge_res = await judge_matrix(
        cfg,
        sel_models,
        sel_evals,
        trial_dir,
        omp_bin=omp_bin,
        force=force,
        references_root=output_dir,
        concurrency=concurrency,
        sandbox=sandbox,
        sandbox_cfg=cfg.sandbox,
        deny_paths=deny_paths,
    )
```

In `README.md`:
1. Update Section 1 `judge` row (line 21):
   `| `judge` | `judge.py` | Stages a blind bundle (candidate source, anonymized screenshots, sanitized `verify_summary.json`, and references) and invokes 1..N multimodal Judges via `omp` with strict JSON Schema output, caching per-judge results and aggregating mean & disagreement (`±SD`). |`
2. Update Section 3 options (`--concurrency`, line 74) and `judge` command table row (line 85):
   - `- `--concurrency N` (overrides `defaults.concurrency` / `defaults.judge_concurrency`; `run`, `judge`, `all`)`
   - `| `uv run fair-eval judge` | `--trial`, `--models`, `--evals`, `--concurrency`, `--force`, `--omp-bin`, `--no-sandbox` | Score verified outputs with the blind Judge panel. |`
   - Update stage caching note (line 98):
     `- `judge` caches each judge individually under `.fair-eval/judges/<judge-slug>.json` (validated by `mtime >= verify.json mtime`, `error is None`, and matching `(judge_model, judge_thinking)`). Partial failures or model/thinking changes automatically re-run only the affected judge(s); legacy single-judge `v1` `judge.json` caches remain compatible.`
   - Update directory tree (lines 126-128) to show `judges/<judge-slug>.json` alongside `judge.json`.
3. Update Section 5 ("5. How to Configure Multi-Model Judges"):
   - Document `judges:` list with a 3-model YAML example (`slug`, `model`, `thinking`, `max_time`, `max_cost`) plus `defaults.judge_concurrency`, while keeping legacy single `judge:` compatibility documented.
   - Document mean + `±SD` scoring, strict all-or-nothing completeness, automatic per-judge cache invalidation on `(model, thinking)` changes, and selective resume on partial failure without `--force`.

- [ ] **Step 4: Run full test suite and linter**

Run: `uv run pytest && uv run ruff check src tests`
Expected: ALL tests across the entire test suite PASS and `ruff check` reports 0 errors.

- [ ] **Step 5: Commit Task 5**

```bash
git add src/fair_eval/cli.py README.md tests/test_e2e_pipeline.py
git commit -m "feat: wire multi-judge CLI concurrency, summary output, docs, and E2E test"
```
