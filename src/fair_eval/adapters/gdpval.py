from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pyarrow.parquet as pq
import yaml
from huggingface_hub import snapshot_download
from pydantic import BaseModel, Field, ValidationError, field_validator

from fair_eval.adapters.base import AdapterContext, PrepareSummary, TaskFilter
from fair_eval.config import (
    EvalConfig,
    GdpvalConfig,
    ModelSpec,
    _validate_slug,
    effective_max_cost,
    effective_max_time,
    effective_thinking,
)
from fair_eval.doc_inspect import find_soffice_bin, inspect_file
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


_SAFE_TASK_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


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

    @field_validator("task_id")
    @classmethod
    def _validate_task_id(cls, v: str) -> str:
        tid = v.strip()
        if not tid or tid in {".", ".."} or not _SAFE_TASK_ID_RE.fullmatch(tid):
            raise ValueError(
                f"Unsafe task_id {v!r}; must be a non-empty single path segment matching [A-Za-z0-9._-]+"
            )
        return tid


class GdpvalManifest(BaseModel):
    schema_version: int = 1
    dataset_repo: str
    revision: str
    commit_sha: str
    snapshot_dir: str
    tasks: list[GdpvalTask]


class InputsRefMeta(BaseModel):
    task_id: str
    commit_sha: str
    extracted_files: list[str] = Field(default_factory=list)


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
            raise TypeError(f"Rubric item #{idx} is not an object")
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
    return any(part in {"__pycache__", ".git"} for part in rel.parts)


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
            inputs_meta_path = inputs_dir / "meta.json"
            inputs_cache_valid = False
            if not ctx.force and inputs_meta_path.exists():
                try:
                    cached_inputs = InputsRefMeta.model_validate_json(
                        inputs_meta_path.read_text(encoding="utf-8")
                    )
                    if (
                        cached_inputs.task_id == task.task_id
                        and cached_inputs.commit_sha == manifest.commit_sha
                        and all(
                            ensure_within_dir(inputs_dir / p, inputs_dir).exists()
                            for p in cached_inputs.extracted_files
                        )
                    ):
                        inputs_cache_valid = True
                except (OSError, UnicodeDecodeError, ValidationError, ValueError):
                    inputs_cache_valid = False

            if not inputs_cache_valid:
                if inputs_dir.exists():
                    shutil.rmtree(inputs_dir)
                inputs_dir.mkdir(parents=True, exist_ok=True)
                inputs_extracted_list: list[str] = []
                with tempfile.TemporaryDirectory(prefix="fair-eval-gdp-in-") as tmp_in:
                    in_renders_tmp = Path(tmp_in) / "renders"
                    for rel_str in task.reference_files:
                        src = ensure_within_dir(snapshot_root / rel_str, snapshot_root)
                        if not src.is_file():
                            warnings.append(f"{task.task_id}: missing reference file {rel_str}")
                            continue
                        f_res, _ = await inspect_file(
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
                        if f_res.extracted_rel_path:
                            inputs_extracted_list.append(Path(f_res.extracted_rel_path).name)
                atomic_write_json(
                    inputs_meta_path,
                    InputsRefMeta(
                        task_id=task.task_id,
                        commit_sha=manifest.commit_sha,
                        extracted_files=inputs_extracted_list,
                    ).model_dump(),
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
