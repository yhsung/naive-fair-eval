from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import shutil
import signal
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from fair_eval.config import (
    BenchmarkConfig,
    EvalConfig,
    JudgeConfig,
    ModelSpec,
    RubricItem,
    SandboxConfig,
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


class JudgeResult(BaseModel):
    schema_version: int = 1
    judge_model: str
    judge_thinking: str | None = None
    candidate_id: str
    judged_at: str
    judge_cost_usd: float | None = None
    skipped: bool = False
    skip_reason: str | None = None
    scores: list[CriterionScore]
    weighted_total: float | None = None
    strengths: list[str]
    weaknesses: list[str]
    overall_comment: str
    error: str | None = None
    sandbox_backend: str | None = None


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


def _find_candidate_dict(node: Any) -> dict[str, Any] | None:
    if isinstance(node, dict):
        if "scores" in node and isinstance(node["scores"], list) and "candidate_id" in node:
            return node
        for v in node.values():
            found = _find_candidate_dict(v)
            if found is not None:
                return found
    elif isinstance(node, list):
        for item in node:
            found = _find_candidate_dict(item)
            if found is not None:
                return found
    elif isinstance(node, str) and "scores" in node and "candidate_id" in node:
        candidate_text = _strip_json_fence(node)
        if candidate_text.startswith("{"):
            try:
                parsed = json.loads(candidate_text)
            except json.JSONDecodeError:
                return None
            return _find_candidate_dict(parsed)
    return None


def extract_judge_payload(events_text: str, raw_stdout: str) -> dict[str, Any]:
    """Extract structured judge JSON from omp JSONL events (yield tool or assistant JSON)."""
    for raw_line in reversed(events_text.splitlines()):
        line = raw_line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        found = _find_candidate_dict(ev)
        if found is not None:
            return found
    stripped = _strip_json_fence(raw_stdout)
    if stripped.startswith("{"):
        parsed = json.loads(stripped)
        found = _find_candidate_dict(parsed)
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
