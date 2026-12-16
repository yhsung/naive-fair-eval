from __future__ import annotations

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
    effective_judge_concurrency,
    resolve_judge_configs,
)
from fair_eval.io_utils import (
    atomic_write_json,
    ensure_within_dir,
    iter_safe_pair_files,
    parse_duration_seconds,
)
from fair_eval.omp_runner import parse_omp_events
from fair_eval.sandbox import (
    SandboxBackend,
    SandboxSpec,
    format_eperm_hint,
    resolve_sandbox_backend,
    sandbox_workspace,
    validate_extra_paths,
)
from fair_eval.verifier import VerifyResult

logger = logging.getLogger(__name__)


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
    suite_summary: dict[str, Any] | None = None


def _now_iso() -> str:
    return datetime.now(UTC).astimezone().isoformat()


def build_judge_schema(eval_cfg: EvalConfig) -> dict[str, Any]:
    """Build a strict JSON Schema matching the evaluation's rubric criteria."""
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
    """Recompute the 0-100 weighted total score from rubric weights and [1, 10] criterion scores."""
    weight_map = {item.id: item.weight for item in rubric}
    by_id: dict[str, CriterionScore] = {}
    for s in scores:
        if s.criterion_id not in weight_map:
            raise ValueError(f"Unknown rubric criterion in judge response: {s.criterion_id!r}")
        if s.criterion_id in by_id:
            raise ValueError(f"Duplicate rubric criterion in judge response: {s.criterion_id!r}")
        by_id[s.criterion_id] = s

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


def _sanitize_error_strings(errors: list[str], pair_dir: Path) -> list[str]:
    """Redact workspace paths and candidate model slug from verifier error strings."""
    redactions: list[tuple[str, str]] = []
    seen: set[str] = set()
    for needle, repl in (
        (str(pair_dir.resolve()), "[REDACTED_PATH]"),
        (str(pair_dir), "[REDACTED_PATH]"),
        (pair_dir.parent.name, "[REDACTED_MODEL]"),
    ):
        if needle and needle not in seen:
            seen.add(needle)
            redactions.append((needle, repl))
    redactions.sort(key=lambda item: len(item[0]), reverse=True)

    sanitized: list[str] = []
    for err in errors:
        text = err
        for needle, repl in redactions:
            text = text.replace(needle, repl)
        sanitized.append(text)
    return sanitized


def stage_blind_bundle(
    pair_dir: Path,
    eval_cfg: EvalConfig,
    verify_result: VerifyResult,
    references_dir: Path,
    staging_dir: Path,
    candidate_id: str,
) -> tuple[list[str], str]:
    """Copy candidate artifacts, anonymized screenshots, references, and sanitized verify summary."""
    artifacts_dst = staging_dir / "artifacts"
    shots_dst = staging_dir / "screenshots"
    artifacts_dst.mkdir(parents=True, exist_ok=True)
    shots_dst.mkdir(parents=True, exist_ok=True)

    # Copy non-metadata candidate artifacts (excluding symlinks and metadata escapes)
    for src, rel in iter_safe_pair_files(pair_dir):
        ensure_within_dir(src, pair_dir)
        dst = ensure_within_dir(artifacts_dst / rel, artifacts_dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    # Anonymize screenshots
    attached_images: list[str] = []
    shot_idx = 1
    sanitized_pages: list[dict[str, Any]] = []
    for p in verify_result.pages:
        anon_shots: dict[str, str] = {}
        for kind, rel_shot in p.screenshots.items():
            src_shot = ensure_within_dir(pair_dir / rel_shot, pair_dir)
            if src_shot.exists() and not src_shot.is_symlink():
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
                "console_errors": _sanitize_error_strings(p.console_errors, pair_dir),
                "page_errors": _sanitize_error_strings(p.page_errors, pair_dir),
                "failed_requests": _sanitize_error_strings(p.failed_requests, pair_dir),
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
        "summary_errors": _sanitize_error_strings(verify_result.summary_errors, pair_dir),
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
        "\nReference snapshots and extracted text/notes are in `references/` — "
        "cross-check style fidelity and data accuracy against them."
        if has_refs
        else ""
    )
    prompt = (
        f"You are an impartial blind evaluator grading {candidate_id} "
        f"on evaluation `{eval_cfg.title}`.\n\n"
        f"Original Task Prompt given to candidate:\n```\n{eval_cfg.prompt}\n```\n\n"
        f"Grading Rubric (score each criterion from 1.0 to 10.0; cite concrete evidence "
        f"from screenshots, verify_summary.json, or artifacts/):\n"
        f"{rubric_lines}\n\n"
        f"Inspection Files in current working directory:\n"
        f"- `verify_summary.json`: automated Chromium checks "
        f"(console/page errors, blank screen, DOM metrics, interaction diff)\n"
        f"- `artifacts/`: candidate source files\n"
        f"- `screenshots/`: rendered PNG screenshots"
        f"{ref_instruction}\n\n"
        f"Use `read` to inspect `verify_summary.json`, `artifacts/`, and `references/` "
        f"if needed, then yield the structured JSON evaluation for {candidate_id}."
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
    """Construct the sterile read-only `omp` command for a blind Judge invocation."""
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


def _strip_json_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return stripped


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


async def _kill_process_group(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    if os.name == "posix" and proc.pid is not None:
        with contextlib.suppress(ProcessLookupError, OSError):
            os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(ProcessLookupError):
        proc.kill()
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(proc.communicate(), timeout=5.0)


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
    expected_ids = [item.id for item in rubric]
    for r, score_map in zip(results, score_maps, strict=True):
        missing = [cid for cid in expected_ids if cid not in score_map]
        if missing:
            raise ValueError(
                f"Judge {r.judge_slug!r} is missing rubric criteria: {missing}"
            )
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
    path: Path,
    verify_mtime: float,
    judge_cfg: JudgeConfig,
    expected_criteria: set[str],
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
        or {s.criterion_id for s in cached.scores} != expected_criteria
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
        scores = [CriterionScore.model_validate(s) for s in raw.get("scores", [])]
        if {s.criterion_id for s in scores} != {item.id for item in rubric}:
            return None
        single = SingleJudgeResult(
            judge_slug=slug,
            judge_model=str(raw["judge_model"]),
            judge_thinking=raw.get("judge_thinking"),
            candidate_id=str(raw.get("candidate_id", "Candidate-v1")),
            judged_at=str(raw.get("judged_at", _now_iso())),
            judge_cost_usd=raw.get("judge_cost_usd"),
            scores=scores,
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


def _load_cached_skipped_judge(
    judge_json_path: Path,
    verify_mtime: float,
    judge_cfgs: Sequence[JudgeConfig],
    judges_dir: Path,
) -> JudgeResult | None:
    if not judge_json_path.exists() or judge_json_path.stat().st_mtime < verify_mtime:
        return None
    try:
        raw = json.loads(judge_json_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.warning("Ignoring corrupt cached %s: %s", judge_json_path, exc)
        return None
    if not isinstance(raw, dict):
        return None

    if (
        len(judge_cfgs) == 1
        and not (judges_dir / f"{judge_cfgs[0].slug}.json").exists()
        and raw.get("schema_version", 1) == 1
        and "judge_model" in raw
    ):
        if raw.get("skipped") is not True or raw.get("error") is not None:
            return None
        try:
            raw_total = raw.get("weighted_total")
            weighted_total = float(raw_total) if raw_total is not None else None
            return JudgeResult(
                judged_at=str(raw.get("judged_at", _now_iso())),
                judge_count=1,
                judges=[],
                judge_cost_usd=raw.get("judge_cost_usd"),
                skipped=True,
                skip_reason=raw.get("skip_reason"),
                scores=[],
                weighted_total=weighted_total,
                score_std=0.0 if weighted_total is not None else None,
                score_spread=0.0 if weighted_total is not None else None,
                strengths=[str(x) for x in raw.get("strengths", [])],
                weaknesses=[str(x) for x in raw.get("weaknesses", [])],
                overall_comment=str(raw.get("overall_comment", "")),
                error=None,
                sandbox_backend=raw.get("sandbox_backend"),
            )
        except (TypeError, ValidationError, ValueError):
            return None

    if raw.get("schema_version") == 2:
        try:
            existing = JudgeResult.model_validate(raw)
        except ValidationError as exc:
            logger.warning("Ignoring corrupt cached %s: %s", judge_json_path, exc)
            return None
        if (
            existing.skipped is True
            and existing.error is None
            and existing.judge_count == len(judge_cfgs)
        ):
            return existing
    return None


def _judge_result_matches_configs(
    existing: JudgeResult, judge_cfgs: Sequence[JudgeConfig]
) -> bool:
    actual = [(j.judge_slug, j.judge_model, j.judge_thinking) for j in existing.judges]
    expected = [(j.slug, j.model, j.thinking) for j in judge_cfgs]
    return (
        existing.schema_version == 2
        and existing.judge_count == len(judge_cfgs)
        and actual == expected
    )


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
    verify_res = VerifyResult.model_validate_json(verify_json_path.read_text(encoding="utf-8"))
    if verify_res.skipped or verify_res.found_html_count == 0:
        if not force:
            cached_skipped = _load_cached_skipped_judge(
                judge_json_path, verify_mtime, judge_cfgs, judges_dir
            )
            if cached_skipped is not None:
                return cached_skipped, True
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

    if not force and len(judge_cfgs) == 1:
        only_cfg = judge_cfgs[0]
        only_single_path = judges_dir / f"{only_cfg.slug}.json"
        if not only_single_path.exists():
            legacy_v1 = _load_legacy_v1_judge_if_matching(
                judge_json_path, verify_mtime, only_cfg, eval_cfg.rubric
            )
            if legacy_v1 is not None:
                return legacy_v1, True

    expected_criteria = {item.id for item in eval_cfg.rubric}
    results_by_slug: dict[str, SingleJudgeResult] = {}
    missing_cfgs: list[JudgeConfig] = []
    for j_cfg in judge_cfgs:
        slug = j_cfg.slug or "judge"
        single_path = judges_dir / f"{slug}.json"
        cached_single = (
            None
            if force
            else _load_cached_single_judge(
                single_path, verify_mtime, j_cfg, expected_criteria
            )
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

    if (
        not force
        and not any_ran
        and judge_json_path.exists()
        and judge_json_path.stat().st_mtime >= verify_mtime
    ):
        try:
            existing_agg = JudgeResult.model_validate_json(
                judge_json_path.read_text(encoding="utf-8")
            )
            if (
                existing_agg.error is None
                and not existing_agg.skipped
                and _judge_result_matches_configs(existing_agg, judge_cfgs)
                and existing_agg.judges == ordered_results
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
