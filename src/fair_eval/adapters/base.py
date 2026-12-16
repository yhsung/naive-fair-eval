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
