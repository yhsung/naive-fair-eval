from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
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


SandboxMode = Literal["auto", "seatbelt", "off"]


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
        if not v.startswith(("http://", "https://")):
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
