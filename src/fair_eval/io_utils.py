from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any

_DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([smh]?)\s*$", re.IGNORECASE)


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
