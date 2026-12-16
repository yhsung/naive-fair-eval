from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

from playwright.sync_api import sync_playwright

from fair_eval.adapters.base import AdapterContext, PrepareSummary
from fair_eval.config import EvalConfig, ModelSpec
from fair_eval.judge import JudgeResult, judge_matrix
from fair_eval.omp_runner import RunResult, run_matrix
from fair_eval.prepare import prepare_all
from fair_eval.verifier import VerifyResult, verify_matrix

_ORIG_HOOKS: dict[str, object] = {
    "sync_playwright": sync_playwright,
    "prepare_all": prepare_all,
    "verify_matrix": verify_matrix,
}


def check_playwright_chromium() -> None:
    """Verify that Playwright's Chromium binary is installed on disk."""
    hook = _resolve_cli_hook("sync_playwright", sync_playwright)
    with hook() as pw:
        raw_path = pw.chromium.executable_path
        if not raw_path or not Path(raw_path).exists():
            raise RuntimeError(
                "Playwright Chromium binary not found. Run: uv run playwright install chromium"
            )


_ORIG_HOOKS["check_playwright_chromium"] = check_playwright_chromium


def _resolve_cli_hook[Fn: Callable[..., object]](attr_name: str, default_fn: Fn) -> Fn:
    """Honor monkeypatches applied to fair_eval.cli.<attr_name> in existing tests."""
    orig = _ORIG_HOOKS.get(attr_name)
    if orig is not None and default_fn is not orig:
        return default_fn
    cli_mod = sys.modules.get("fair_eval.cli")
    if cli_mod is not None and hasattr(cli_mod, attr_name):
        cli_fn = getattr(cli_mod, attr_name)
        if orig is not None and cli_fn is orig:
            return default_fn
        if (
            attr_name == "check_playwright_chromium"
            and getattr(cli_fn, "__module__", None) == "fair_eval.cli"
            and getattr(cli_fn, "__name__", None) == "check_playwright_chromium"
        ):
            return default_fn
        return cli_fn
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
