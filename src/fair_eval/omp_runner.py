from __future__ import annotations

import asyncio
import contextlib
import difflib
import json
import logging
import os
import shutil
import signal
import subprocess
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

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
from fair_eval.io_utils import (
    atomic_write_json,
    atomic_write_text,
    ensure_within_dir,
    iter_safe_pair_files,
    parse_duration_seconds,
)
from fair_eval.sandbox import (
    SandboxBackend,
    SandboxSpec,
    format_eperm_hint,
    resolve_sandbox_backend,
    sandbox_workspace,
    validate_extra_paths,
)

logger = logging.getLogger(__name__)
TERMINATE_GRACE_SECONDS = 5.0


class RunUsage(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    total_tokens: int | None = None


class RunResult(BaseModel):
    schema_version: int = 1
    trial_id: str | None = None
    model_slug: str
    model_id: str
    thinking: str | None = None
    eval_slug: str
    status: Literal["ok", "max_cost", "timeout", "error"]
    exit_code: int
    started_at: str
    finished_at: str
    duration_sec: float
    usage: RunUsage
    cost_usd: float | None = None
    files_created: list[str]
    omp_version: str | None = None
    command_args: list[str]
    error: str | None = None
    sandbox_backend: str | None = None
    task_id: str | None = None
    suite_run: dict[str, Any] | None = None


def get_omp_version(omp_bin: str = "omp") -> str | None:
    """Return the version string reported by `omp --version`, or None if unavailable."""
    try:
        proc = subprocess.run(
            [omp_bin, "--version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode == 0:
            lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
            return lines[-1] if lines else None
    except (OSError, subprocess.SubprocessError):
        return None
    return None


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
    if proc.returncode != 0:
        raise RuntimeError(
            f"`{omp_bin} models --json` failed ({proc.returncode}): {proc.stderr.strip()}"
        )
    payload = json.loads(proc.stdout)
    catalog = payload.get("models", [])
    by_selector = {m.get("selector"): m for m in catalog if m.get("selector")}
    by_id = {m.get("id"): m for m in catalog if m.get("id")}
    all_keys = sorted(set(by_selector) | set(by_id))

    warnings: list[str] = []
    missing: list[str] = []

    to_check: list[tuple[str, str, str | None]] = [
        *[(f"judge:{j.slug}", j.model, j.thinking) for j in config.effective_judges],
        *[
            (m.slug, m.model, effective_thinking(m, config.defaults))
            for m in config.models
        ],
    ]
    for label, model_ref, thinking in to_check:
        entry = by_selector.get(model_ref) or by_id.get(model_ref)
        if entry is None:
            close = difflib.get_close_matches(model_ref, all_keys, n=3)
            hint = f" (closest: {', '.join(close)})" if close else ""
            missing.append(f"{label}: {model_ref!r}{hint}")
            continue
        allowed_thinking = entry.get("thinking")
        if thinking and isinstance(allowed_thinking, list) and thinking not in allowed_thinking:
            warnings.append(
                f"{label} ({model_ref}) requests thinking={thinking!r}, "
                f"catalog lists {allowed_thinking}"
            )
    if missing:
        raise ValueError("Unresolved models in omp catalog: " + "; ".join(missing))
    return warnings


def build_candidate_command(
    omp_bin: str,
    model_spec: ModelSpec,
    eval_cfg: EvalConfig,
    defaults: DefaultsConfig,
    pair_dir: Path,
    session_dir: Path,
) -> list[str]:
    """Construct the fully isolated sterile `omp` CLI command for a candidate run."""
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
            f"--cwd={pair_dir}",
            f"--session-dir={session_dir}",
            "--",
            eval_cfg.prompt,
        ]
    )
    return cmd


def _extract_int(obj: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        val = obj.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return int(val)
    return None


def _extract_cost(obj: dict[str, Any]) -> float | None:
    for key in ("cost_usd", "total_cost", "cost"):
        val = obj.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
        if isinstance(val, dict):
            total = val.get("total")
            if isinstance(total, (int, float)) and not isinstance(total, bool):
                return float(total)
    return None


def _extract_event_usage_and_cost(
    ev: dict[str, Any],
) -> tuple[tuple[int | None, int | None, int | None, int | None], float | None]:
    """Extract at most one token-usage tuple and one USD cost from a single event."""
    msg = ev.get("message") if isinstance(ev.get("message"), dict) else None
    ev_usage = ev.get("usage") if isinstance(ev.get("usage"), dict) else None
    msg_usage = (
        msg.get("usage") if msg is not None and isinstance(msg.get("usage"), dict) else None
    )

    tokens: tuple[int | None, int | None, int | None, int | None] = (None, None, None, None)
    for candidate in (ev_usage, msg_usage, ev, msg):
        if candidate is None:
            continue
        inp = _extract_int(candidate, "input_tokens", "input")
        out = _extract_int(candidate, "output_tokens", "output")
        cr = _extract_int(candidate, "cache_read_tokens", "cacheRead", "cache_read")
        cw = _extract_int(candidate, "cache_write_tokens", "cacheWrite", "cache_write")
        if any(v is not None for v in (inp, out, cr, cw)):
            tokens = (inp, out, cr, cw)
            break

    cost: float | None = None
    for candidate in (ev, ev_usage, msg, msg_usage):
        if candidate is None:
            continue
        c = _extract_cost(candidate)
        if c is not None:
            cost = c
            break

    return tokens, cost


def parse_omp_events(events_text: str) -> tuple[RunUsage, float | None]:
    """Defensively accumulate token usage and USD cost across omp JSONL events."""
    inp_sum: int | None = None
    out_sum: int | None = None
    cr_sum: int | None = None
    cw_sum: int | None = None
    cost_sum: float | None = None

    def _add_int(acc: int | None, val: int | None) -> int | None:
        if val is None:
            return acc
        return (acc or 0) + val

    for raw_line in events_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue

        (inp, out, cr, cw), cost = _extract_event_usage_and_cost(ev)
        inp_sum = _add_int(inp_sum, inp)
        out_sum = _add_int(out_sum, out)
        cr_sum = _add_int(cr_sum, cr)
        cw_sum = _add_int(cw_sum, cw)
        if cost is not None:
            cost_sum = (cost_sum or 0.0) + cost

    parts = [v for v in (inp_sum, out_sum, cr_sum, cw_sum) if v is not None]
    total_tokens = sum(parts) if parts else None
    usage = RunUsage(
        input_tokens=inp_sum,
        output_tokens=out_sum,
        cache_read_tokens=cr_sum,
        cache_write_tokens=cw_sum,
        total_tokens=total_tokens,
    )
    return usage, cost_sum


def _signal_process_group(proc: asyncio.subprocess.Process, sig: int) -> None:
    if proc.returncode is not None:
        return
    if os.name == "posix" and proc.pid is not None:
        try:
            os.killpg(proc.pid, sig)
            return
        except ProcessLookupError:
            pass
        except OSError:
            pass
    try:
        if sig == signal.SIGKILL:
            proc.kill()
        else:
            proc.terminate()
    except ProcessLookupError:
        pass


async def _terminate_process_group(proc: asyncio.subprocess.Process) -> tuple[bytes, bytes]:
    _signal_process_group(proc, signal.SIGTERM)
    try:
        try:
            return await asyncio.wait_for(proc.communicate(), timeout=TERMINATE_GRACE_SECONDS)
        except TimeoutError:
            _signal_process_group(proc, signal.SIGKILL)
            try:
                return await asyncio.wait_for(proc.communicate(), timeout=TERMINATE_GRACE_SECONDS)
            except TimeoutError:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(proc.wait(), timeout=1.0)
                return b"", b""
    except BaseException:
        _signal_process_group(proc, signal.SIGKILL)
        with contextlib.suppress(BaseException):
            await asyncio.wait_for(proc.wait(), timeout=1.0)
        raise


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
