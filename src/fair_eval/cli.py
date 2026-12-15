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
from playwright.sync_api import sync_playwright
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from fair_eval.config import (
    BenchmarkConfig,
    EvalConfig,
    ModelSpec,
    filter_matrix,
    load_all_evals,
    load_benchmark_config,
)
from fair_eval.io_utils import resolve_trial_dir, validate_trial_selector
from fair_eval.judge import JudgeResult, judge_matrix
from fair_eval.omp_runner import RunResult, run_matrix, validate_omp_models
from fair_eval.prepare import ReferenceCaptureMeta, prepare_all
from fair_eval.reporter import generate_reports
from fair_eval.sandbox import SandboxBackend, resolve_sandbox_backend
from fair_eval.verifier import VerifyResult, verify_matrix

app = typer.Typer(name="fair-eval", help="Isolated omp-based LLM evaluation benchmark suite.")
console = Console()

ConfigOption = Annotated[Path, typer.Option("--config", help="Path to models.yaml")]
EvalsDirOption = Annotated[Path, typer.Option("--evals-dir", help="Path to evals directory")]
OutputDirOption = Annotated[Path, typer.Option("--output-dir", help="Output root directory")]
ModelsOption = Annotated[str | None, typer.Option("--models", help="Comma-separated model slugs")]
EvalsOption = Annotated[str | None, typer.Option("--evals", help="Comma-separated eval slugs")]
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


def check_playwright_chromium() -> None:
    """Verify that Playwright's Chromium binary is installed on disk."""
    with sync_playwright() as pw:
        raw_path = pw.chromium.executable_path
        if not raw_path or not Path(raw_path).exists():
            raise RuntimeError(
                "Playwright Chromium binary not found. Run: uv run playwright install chromium"
            )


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


def _print_prepare_summary(res: dict[str, list[ReferenceCaptureMeta]]) -> None:
    if not res:
        console.print("No external reference URLs configured for selected eval(s).")
        return
    for slug, metas in res.items():
        warns = [m.warning for m in metas if m.warning]
        console.print(f"Prepared [bold]{escape(slug)}[/bold]: {len(metas)} reference(s)")
        for w in warns:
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
        console.print(
            f"Verify {escape(m_slug)} / {escape(e_slug)}: {tag} ({r.found_html_count} HTML)"
        )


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


@app.command()
def prepare(
    config: ConfigOption = Path("config/models.yaml"),
    evals_dir: EvalsDirOption = Path("evals"),
    output_dir: OutputDirOption = Path("output"),
    evals: EvalsOption = None,
    force: Annotated[bool, typer.Option("--force", help="Re-capture existing references")] = False,
) -> None:
    """Capture external reference URLs once into output/_references/."""
    with _cli_error_guard():
        _, _, sel_evals = _load_selected(config, evals_dir, None, evals)
        res = asyncio.run(prepare_all(sel_evals, output_dir, force=force))
        _print_prepare_summary(res)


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


@app.command()
def verify(
    config: ConfigOption = Path("config/models.yaml"),
    evals_dir: EvalsDirOption = Path("evals"),
    output_dir: OutputDirOption = Path("output"),
    trial: TrialOption = None,
    models: ModelsOption = None,
    evals: EvalsOption = None,
    force: Annotated[bool, typer.Option("--force", help="Re-verify completed candidates")] = False,
) -> None:
    """Verify generated HTML artifacts with Playwright Chromium and capture screenshots."""
    with _cli_error_guard():
        _, sel_models, sel_evals = _load_selected(config, evals_dir, models, evals)
        trial_id, trial_dir = resolve_trial_dir(output_dir, trial, create_new=False)
        console.print(f"Trial [bold]{escape(trial_id)}[/bold] ({escape(str(trial_dir))})")
        results = asyncio.run(verify_matrix(sel_models, sel_evals, trial_dir, force=force))
        _print_verify_summary(results)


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


@app.command()
def report(
    config: ConfigOption = Path("config/models.yaml"),
    evals_dir: EvalsDirOption = Path("evals"),
    output_dir: OutputDirOption = Path("output"),
    trial: TrialOption = None,
    models: ModelsOption = None,
    evals: EvalsOption = None,
) -> None:
    """Generate summary.json, leaderboard.md, and standalone report.html."""
    with _cli_error_guard():
        cfg, sel_models, sel_evals = _load_selected(config, evals_dir, models, evals)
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
        concurrency=concurrency,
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


if __name__ == "__main__":
    app()
