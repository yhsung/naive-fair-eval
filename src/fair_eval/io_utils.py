from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any

_DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([smh]?)\s*$", re.IGNORECASE)
_TRIAL_ID_RE = re.compile(r"^\d+$")


def atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text via sibling temp file, fsync, and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp-{os.getpid()}"
    try:
        with open(tmp_path, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def atomic_write_json(path: Path, data: Any) -> None:
    """Serialize data as pretty JSON and write atomically."""
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    atomic_write_text(path, payload)


def parse_duration_seconds(value: float | str) -> float:
    """Parse seconds or '<num>[s|m|h]' duration string into positive float seconds."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        secs = float(value)
        if not math.isfinite(secs) or secs <= 0:
            raise ValueError(f"Duration must be positive, got {value!r}")
        return secs
    match = _DURATION_RE.match(str(value))
    if not match:
        raise ValueError(f"Invalid duration format: {value!r}")
    amount = float(match.group(1))
    unit = match.group(2).lower()
    multiplier = {"": 1.0, "s": 1.0, "m": 60.0, "h": 3600.0}[unit]
    secs = amount * multiplier
    if not math.isfinite(secs) or secs <= 0:
        raise ValueError(f"Duration must be positive, got {value!r}")
    return secs


def ensure_within_dir(target: Path, root: Path) -> Path:
    """Resolve target and assert it sits strictly inside root (or equals root)."""
    resolved_root = root.resolve()
    resolved_target = target.resolve()
    if resolved_target != resolved_root and resolved_root not in resolved_target.parents:
        raise ValueError(f"Path {resolved_target} escapes allowed root {resolved_root}")
    return resolved_target


def iter_safe_pair_files(pair_dir: Path) -> list[tuple[Path, Path]]:
    """Return sorted (path, rel_path) pairs for safe non-symlink, non-metadata files."""
    resolved_root = pair_dir.resolve()
    safe_files: list[tuple[Path, Path]] = []
    for candidate in pair_dir.rglob("*"):
        if candidate.is_symlink() or not candidate.is_file():
            continue
        rel = candidate.relative_to(pair_dir)
        if any(part.lower() == ".fair-eval" for part in rel.parts):
            continue
        try:
            resolved_rel = candidate.resolve().relative_to(resolved_root)
        except (OSError, RuntimeError, ValueError):
            continue
        if any(part.lower() == ".fair-eval" for part in resolved_rel.parts):
            continue
        safe_files.append((candidate, rel))
    safe_files.sort(key=lambda item: item[1].as_posix())
    return safe_files


def format_trial_id(trial_num: int) -> str:
    """Format a positive integer trial number as a zero-padded 3+ digit string."""
    if isinstance(trial_num, bool) or not isinstance(trial_num, int) or trial_num < 1:
        raise ValueError(f"Trial number must be a positive integer, got {trial_num!r}")
    return f"{trial_num:03d}"


def parse_trial_id(value: str) -> str:
    """Validate and normalize a numeric trial ID string to 3+ zero-padded digits."""
    stripped = value.strip()
    if not _TRIAL_ID_RE.fullmatch(stripped) or int(stripped) < 1:
        raise ValueError(
            f"Invalid trial ID {value!r}; expected a positive integer (e.g. '001' or '1') or 'latest'."
        )
    return format_trial_id(int(stripped))


def list_trial_dirs(output_dir: Path) -> list[tuple[int, Path]]:
    """Return existing non-symlink numeric trial directories sorted by trial number."""
    if not output_dir.is_dir():
        return []
    trials: list[tuple[int, Path]] = []
    for child in output_dir.iterdir():
        if child.is_symlink() or not child.is_dir():
            continue
        if _TRIAL_ID_RE.fullmatch(child.name):
            num = int(child.name)
            if num >= 1:
                trials.append((num, child))
    trials.sort(key=lambda item: (item[0], item[1].name))
    return trials


def latest_trial_id(output_dir: Path) -> str | None:
    """Return the highest-numbered existing trial directory name, or None if none exist."""
    trials = list_trial_dirs(output_dir)
    return trials[-1][1].name if trials else None


def allocate_next_trial_dir(output_dir: Path) -> tuple[str, Path]:
    """Atomically allocate the next monotonically increasing trial directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_num = max((n for n, _ in list_trial_dirs(output_dir)), default=0) + 1
    while True:
        trial_id = format_trial_id(candidate_num)
        raw_target = output_dir / trial_id
        if raw_target.is_symlink() or raw_target.exists():
            candidate_num += 1
            continue
        trial_dir = ensure_within_dir(raw_target, output_dir)
        try:
            trial_dir.mkdir(exist_ok=False)
            return trial_id, trial_dir
        except FileExistsError:
            candidate_num += 1


def _check_trial_path_safe(path: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"Trial path must not be a symlink: {path}")
    if path.exists() and not path.is_dir():
        raise ValueError(f"Trial path is not a directory: {path}")


def validate_trial_selector(output_dir: Path, trial: str | None) -> None:
    """Validate `--trial` selector syntax and target path safety without creating directories."""
    if trial is None:
        return
    stripped = trial.strip()
    if stripped.lower() == "latest":
        if latest_trial_id(output_dir) is None:
            raise FileNotFoundError(
                f"No trial directories found under {output_dir}. Run `fair-eval run` or `fair-eval all` first."
            )
        return
    norm = parse_trial_id(stripped)
    _check_trial_path_safe(output_dir / stripped)
    if norm != stripped:
        _check_trial_path_safe(output_dir / norm)


def resolve_trial_dir(
    output_dir: Path, trial: str | None, *, create_new: bool
) -> tuple[str, Path]:
    """Resolve an existing trial directory or allocate a new one."""
    if trial is None:
        if create_new:
            return allocate_next_trial_dir(output_dir)
        latest = latest_trial_id(output_dir)
        if latest is None:
            raise FileNotFoundError(
                f"No trial directories found under {output_dir}. Run `fair-eval run` or `fair-eval all` first."
            )
        return latest, ensure_within_dir(output_dir / latest, output_dir)

    stripped = trial.strip()
    if stripped.lower() == "latest":
        latest = latest_trial_id(output_dir)
        if latest is None:
            raise FileNotFoundError(
                f"No trial directories found under {output_dir}. Run `fair-eval run` or `fair-eval all` first."
            )
        return latest, ensure_within_dir(output_dir / latest, output_dir)

    norm = parse_trial_id(stripped)
    num = int(norm)
    exact_path = output_dir / stripped
    norm_path = output_dir / norm
    _check_trial_path_safe(exact_path)
    if norm_path != exact_path:
        _check_trial_path_safe(norm_path)

    matched: Path | None = None
    if exact_path.exists() and exact_path.is_dir() and not exact_path.is_symlink():
        matched = exact_path
    else:
        by_num = dict(list_trial_dirs(output_dir))
        matched = by_num.get(num)

    if matched is not None:
        return matched.name, ensure_within_dir(matched, output_dir)

    target = ensure_within_dir(norm_path, output_dir)
    if create_new:
        target.mkdir(parents=True, exist_ok=True)
        return norm, target
    raise FileNotFoundError(f"Trial directory not found: {target}")
