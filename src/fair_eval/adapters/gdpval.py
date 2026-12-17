from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import signal
import statistics
import subprocess
import tempfile
import time
import uuid
from collections.abc import Callable, Sequence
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
    JudgeConfig,
    ModelSpec,
    _validate_slug,
    effective_judge_concurrency,
    effective_max_cost,
    effective_max_time,
    effective_thinking,
    resolve_judge_configs,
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
from fair_eval.judge import (
    GdpvalCriterionVerdict,
    JudgeResult,
    SingleJudgeResult,
    _kill_process_group,
    build_judge_command,
    extract_judge_payload,
)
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


def _resolve_snapshot_file(snapshot_root: Path, rel: str | Path) -> Path:
    """Resolve a dataset-relative path, tolerating HF cache symlinks into its blob store."""
    rel_path = Path(rel)
    if rel_path.is_absolute() or ".." in rel_path.parts:
        raise ValueError(f"Unsafe snapshot path: {rel!r}")
    lexical = snapshot_root.joinpath(*rel_path.parts)
    resolved = lexical.resolve()
    # HF hub caches store snapshot entries as symlinks into <dataset>/blobs/,
    # and newer layouts may use the shared <hub>/blobs/ store instead.
    cache_root = (
        snapshot_root.parent.parent
        if snapshot_root.parent.name == "snapshots"
        else snapshot_root
    )
    allowed_roots = [cache_root]
    shared_blobs = cache_root.parent / "blobs"
    if shared_blobs.is_dir():
        allowed_roots.append(shared_blobs)
    if not any(root == resolved or root in resolved.parents for root in allowed_roots):
        raise ValueError(f"Path {resolved} escapes allowed roots {allowed_roots}")
    return resolved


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
        src = _resolve_snapshot_file(snapshot_root, rel)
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


def _parse_gdpval_verdicts(
    payload: dict[str, Any],
    rubric_map: dict[str, GdpvalRubricItem],
) -> list[GdpvalCriterionVerdict]:
    """Validate and extract per-criterion verdicts without coercing non-boolean `met`."""
    raw_criteria = payload.get("criteria")
    if not isinstance(raw_criteria, list):
        raise TypeError("Judge payload 'criteria' must be a list")
    verdicts: list[GdpvalCriterionVerdict] = []
    for c in raw_criteria:
        if not isinstance(c, dict):
            raise TypeError(f"Criterion entry must be an object, got {type(c).__name__}")
        item_id = str(c["item_id"])
        raw_met = c["met"]
        if not isinstance(raw_met, bool):
            raise TypeError(
                f"Expected boolean 'met' for criterion {item_id!r}, got {raw_met!r}"
            )
        verdicts.append(
            GdpvalCriterionVerdict(
                item_id=item_id,
                score_weight=rubric_map[item_id].score,
                met=raw_met,
                evidence=str(c["evidence"]),
            )
        )
    return verdicts


def _redact_text(
    text: str,
    *,
    task_dir: Path,
    model_slug: str,
    suite_dir: Path | None = None,
) -> str:
    eff_suite = (
        suite_dir
        if suite_dir is not None
        else (task_dir.parent.parent if task_dir.parent.name == "tasks" else None)
    )
    candidates: list[tuple[str, str]] = [
        (str(task_dir.resolve()), "[REDACTED_PATH]"),
        (str(task_dir), "[REDACTED_PATH]"),
    ]
    if eff_suite is not None:
        candidates.extend(
            [
                (str(eff_suite.resolve()), "[REDACTED_PATH]"),
                (str(eff_suite), "[REDACTED_PATH]"),
            ]
        )
    candidates.append((model_slug, "[REDACTED_MODEL]"))

    redactions: list[tuple[str, str]] = []
    seen: set[str] = set()
    for needle, repl in candidates:
        if needle and needle not in seen:
            seen.add(needle)
            redactions.append((needle, repl))
    redactions.sort(key=lambda item: len(item[0]), reverse=True)

    redacted = text
    for needle, repl in redactions:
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

    suite_dir = task_dir.parent.parent if task_dir.parent.name == "tasks" else None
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
                    _redact_text(e, task_dir=task_dir, suite_dir=suite_dir, model_slug=model_slug)
                    for e in f_res.errors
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
                _redact_text(e, task_dir=task_dir, suite_dir=suite_dir, model_slug=model_slug)
                for e in verify_res.summary_errors
            ],
            "files": sanitized_files,
        },
    )

    inputs_src_dir = references_task_dir / "inputs"
    has_inputs = False
    if inputs_src_dir.is_dir():
        for src in sorted(inputs_src_dir.iterdir()):
            if src.is_file() and not src.is_symlink():
                if src.name == "meta.json":
                    continue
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
        mean_score = (
            round(statistics.fmean(scores), 2) if len(scores) == len(items) and scores else None
        )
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
                        src = _resolve_snapshot_file(snapshot_root, rel_str)
                        if not src.is_file():
                            warnings.append(f"{task.task_id}: missing reference file {rel_str}")
                            continue
                        f_res, _ = await inspect_file(
                            src,
                            Path(rel_str),
                            True,
                            inputs_dir,
                            in_renders_tmp,
                            root_dir=snapshot_root,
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
                src = _resolve_snapshot_file(snapshot_root, rel_str)
                if not src.is_file():
                    warnings.append(f"{task.task_id}: missing gold deliverable {rel_str}")
                    continue
                f_res, f_renders = await inspect_file(
                    src,
                    Path(rel_str),
                    True,
                    gold_extracted_dir,
                    gold_renders_dir,
                    root_dir=snapshot_root,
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

                    run_parse_error: str | None = None
                    try:
                        run_data = json.loads(run_json_path.read_text(encoding="utf-8"))
                    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                        run_parse_error = f"Invalid run.json: {exc}"
                    else:
                        if not isinstance(run_data, dict):
                            run_parse_error = (
                                f"Invalid run.json: expected JSON object, got {type(run_data).__name__}"
                            )
                    if run_parse_error is not None:
                        all_cached = False
                        verify_json_path.unlink(missing_ok=True)
                        task_verifies[task.task_id] = TaskVerifyResult(
                            verified_at=_now_iso(),
                            found_deliverable_count=0,
                            passed=False,
                            skipped=False,
                            summary_errors=[run_parse_error],
                        )
                        continue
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
                        verdicts = _parse_gdpval_verdicts(payload, rubric_map)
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
            effective_deny: tuple[Path, ...] = tuple(
                dict.fromkeys(
                    [
                        *(Path(p) for p in ctx.deny_paths),
                        ctx.output_dir.resolve(),
                        ctx.references_root.resolve(),
                        Path(manifest.snapshot_dir).resolve(),
                    ]
                )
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
                        cached_no_deliv: JudgeResult | None = None
                        if not ctx.force and judge_json_path.exists():
                            try:
                                if judge_json_path.stat().st_mtime >= verify_mtime:
                                    existing = JudgeResult.model_validate_json(
                                        judge_json_path.read_text(encoding="utf-8")
                                    )
                                    if (
                                        existing.skipped is True
                                        and existing.skip_reason == "no_deliverable"
                                        and existing.weighted_total == 0.0
                                        and existing.judge_count == len(judge_cfgs)
                                    ):
                                        cached_no_deliv = existing
                            except (OSError, UnicodeDecodeError, ValidationError):
                                cached_no_deliv = None
                        if cached_no_deliv is not None:
                            task_short_circuits[(model_spec.slug, eval_cfg.slug, task.task_id)] = (
                                cached_no_deliv,
                                True,
                            )
                            continue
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
                        cached_single[
                            (model_spec.slug, eval_cfg.slug, task.task_id, j.slug or "judge")
                        ]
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
