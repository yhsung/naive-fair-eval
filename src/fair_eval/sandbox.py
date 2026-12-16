from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from fair_eval.config import SandboxConfig

SANDBOX_EXEC_BIN = "/usr/bin/sandbox-exec"
_SYSTEM_FALLBACK_PATH = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
_OMP_RO_FILES: tuple[str, ...] = (
    "agent/agent.db",
    "agent/agent.db-wal",
    "agent/agent.db-shm",
    "agent/models.db",
    "agent/models.db-wal",
    "agent/models.db-shm",
    "agent/models.yml",
    "agent/config.yml",
    "agent/codex-client-version.json",
    "install-id",
)
_OMP_RO_WAL_SIBLINGS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("agent/agent.db", ("agent/agent.db-wal", "agent/agent.db-shm")),
    ("agent/models.db", ("agent/models.db-wal", "agent/models.db-shm")),
)
_DEV_WRITE_LITERALS: tuple[str, ...] = (
    "/dev/null",
    "/dev/zero",
    "/dev/random",
    "/dev/urandom",
    "/dev/tty",
    "/dev/dtracehelper",
)


class SandboxUnavailableError(RuntimeError):
    """Raised when fail-closed sandbox enforcement is required but unavailable or broken."""


@dataclass(frozen=True)
class SandboxWorkspace:
    sandbox_parent: Path
    run_root: Path
    work_dir: Path
    session_dir: Path
    tmp_dir: Path


@dataclass(frozen=True)
class SandboxSpec:
    stage: Literal["run", "judge", "validate"]
    sandbox_parent: Path
    run_root: Path
    work_dir: Path
    work_writable: bool
    session_dir: Path
    tmp_dir: Path
    omp_bin: str
    deny_paths: tuple[Path, ...] = ()
    extra_read_paths: tuple[Path, ...] = ()
    extra_write_paths: tuple[Path, ...] = ()
    extra_ro_files: tuple[Path, ...] = ()
    extra_ro_subpaths: tuple[Path, ...] = ()
    prepend_path_dirs: tuple[Path, ...] = ()
    extra_env: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class SandboxedCommand:
    argv: list[str]
    cwd: Path
    env: dict[str, str]
    profile_text: str | None
    backend_name: str


class SandboxBackend(Protocol):
    name: str

    def check_available(self) -> None: ...

    def prepare_command(
        self,
        cmd: list[str],
        spec: SandboxSpec,
        base_env: Mapping[str, str] | None = None,
    ) -> SandboxedCommand: ...


def default_sandbox_parent() -> Path:
    return Path(tempfile.gettempdir()).resolve() / "fair-eval-sandboxes"


@contextlib.contextmanager
def sandbox_workspace(
    stage: Literal["run", "judge", "validate"],
    sandbox_parent: Path | None = None,
) -> Iterator[SandboxWorkspace]:
    """Create an isolated temporary sandbox workspace and delete it on exit."""
    parent = (sandbox_parent if sandbox_parent is not None else default_sandbox_parent()).resolve()
    parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(parent, 0o700)

    run_root = parent / f"{stage}-{uuid.uuid4().hex[:12]}"
    run_root.mkdir(mode=0o700, parents=True, exist_ok=False)
    work_name = "staging" if stage == "judge" else "work"
    work_dir = run_root / work_name
    session_dir = run_root / "session"
    tmp_dir = run_root / "tmp"
    work_dir.mkdir(mode=0o700)
    session_dir.mkdir(mode=0o700)
    tmp_dir.mkdir(mode=0o700)

    try:
        yield SandboxWorkspace(
            sandbox_parent=parent,
            run_root=run_root,
            work_dir=work_dir,
            session_dir=session_dir,
            tmp_dir=tmp_dir,
        )
    finally:
        shutil.rmtree(run_root, ignore_errors=True)


def _is_within_or_equal(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


def _paths_overlap(a: Path, b: Path) -> bool:
    return a == b or a in b.parents or b in a.parents


def validate_extra_paths(
    raw_paths: Sequence[str],
    *,
    home_real: Path | None = None,
    deny_paths: Sequence[Path] = (),
    sandbox_parent: Path | None = None,
) -> tuple[Path, ...]:
    """Expand, resolve, and reject dangerous allowlist entries."""
    home = (home_real if home_real is not None else Path.home()).resolve()
    sb_parent = (
        sandbox_parent if sandbox_parent is not None else default_sandbox_parent()
    ).resolve()
    volumes = Path("/Volumes")
    protected_roots = (Path("/"), home, volumes, volumes.resolve())

    resolved_deny: list[Path] = []
    for d in deny_paths:
        resolved_deny.append(d.resolve())

    validated: list[Path] = []
    seen: set[Path] = set()
    for raw in raw_paths:
        expanded = os.path.expanduser(raw.strip())
        if not expanded or not os.path.isabs(expanded):
            raise ValueError(f"Sandbox extra path must be absolute (or start with '~'): {raw!r}")
        resolved = Path(expanded).resolve()
        if any(_is_within_or_equal(root, resolved) for root in protected_roots):
            raise ValueError(f"Sandbox extra path is too broad and forbidden: {raw!r}")
        if _paths_overlap(resolved, sb_parent):
            raise ValueError(
                f"Sandbox extra path overlaps sandbox parent directory: {raw!r}"
            )
        for denied in resolved_deny:
            if _paths_overlap(resolved, denied):
                raise ValueError(
                    f"Sandbox extra path {raw!r} overlaps protected path {denied}"
                )
        if resolved not in seen:
            seen.add(resolved)
            validated.append(resolved)
    return tuple(validated)


def resolve_venv_ro_subpaths(
    venv_dir: Path,
    *,
    home_real: Path | None = None,
) -> tuple[Path, ...]:
    """Resolve read-only subpaths for an isolated Python venv and its managed interpreter root."""
    home = (home_real if home_real is not None else Path.home()).resolve()
    volumes = Path("/Volumes")
    broad_roots = (Path("/"), home, home.parent, volumes, volumes.resolve(), Path("/Users"))

    resolved_venv = Path(os.path.expanduser(str(venv_dir))).resolve()
    candidates: list[Path] = []

    def _add_if_safe(candidate: Path) -> None:
        res = candidate.resolve()
        if any(_is_within_or_equal(root, res) for root in broad_roots):
            raise ValueError(f"Managed venv subpath is too broad and forbidden: {res}")
        if res not in candidates:
            candidates.append(res)

    _add_if_safe(resolved_venv)
    for py_name in ("python3", "python"):
        py_link = resolved_venv / "bin" / py_name
        if py_link.exists() or py_link.is_symlink():
            py_real = py_link.resolve()
            if not _is_within_or_equal(py_real, resolved_venv):
                toolchain_root = py_real.parent.parent
                if toolchain_root.exists():
                    _add_if_safe(toolchain_root)
            break
    return tuple(candidates)


def _sbpl_quote(value: str) -> str:
    if any(ch in value for ch in ("\n", "\r", "\0")):
        raise ValueError(f"Unsafe control character in SBPL path: {value!r}")
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _path_filter(path: Path) -> str:
    # Existing directories use subpath; existing files or non-existing file paths use literal.
    if path.exists() and path.is_dir():
        return f"(subpath {_sbpl_quote(str(path))})"
    return f"(literal {_sbpl_quote(str(path))})"


def _collect_ancestors(paths: Iterable[Path]) -> list[Path]:
    ancestors: set[Path] = set()
    for p in paths:
        for parent in p.parents:
            if parent != Path("/"):
                ancestors.add(parent)
    return sorted(ancestors, key=lambda item: (len(item.parts), str(item)))


def _resolve_omp_binaries(spec: SandboxSpec, sandbox_parent_real: Path) -> list[Path]:
    deny_dir_roots: list[Path] = []
    for d in spec.deny_paths:
        resolved_d = d.resolve()
        if resolved_d.is_dir() or not resolved_d.exists():
            deny_dir_roots.append(resolved_d)

    found = shutil.which(spec.omp_bin)
    if found is None:
        cand = Path(spec.omp_bin)
        if not cand.is_absolute() or not cand.exists():
            return []
        raw_bin = cand
    else:
        raw_bin = Path(found)

    candidates: list[Path] = []
    for p in (raw_bin, raw_bin.resolve()):
        if not p.exists():
            continue
        if _is_within_or_equal(p, sandbox_parent_real):
            continue
        if any(_is_within_or_equal(p, deny_dir) for deny_dir in deny_dir_roots):
            continue
        if p not in candidates:
            candidates.append(p)
    return candidates


def sanitize_env(
    spec: SandboxSpec,
    base_env: Mapping[str, str] | None = None,
    *,
    home_real: Path | None = None,
) -> dict[str, str]:
    """Return a clean environment dictionary with neutral PWD/TMPDIR and safe PATH."""
    home = (home_real if home_real is not None else Path.home()).resolve()
    env = dict(base_env if base_env is not None else os.environ)
    env.pop("VIRTUAL_ENV", None)
    env.pop("OLDPWD", None)
    # Strip parent omp-harness preload injections (e.g. when fair-eval itself is
    # launched from inside an omp session): they point at files under the denied
    # home tree, so a sandboxed child omp would fail to even start. Candidate
    # runs are sterile by design, so these never legitimately apply to them.
    for var in ("BUN_OPTIONS", "NODE_OPTIONS"):
        env.pop(var, None)
    for var in [k for k in env if k.startswith("PI_TOUCH_")]:
        env.pop(var, None)
    if "PYTHONPATH" in env:
        kept = [
            entry
            for entry in env["PYTHONPATH"].split(os.pathsep)
            if "touch-hook" not in Path(entry).parts
        ]
        if kept:
            env["PYTHONPATH"] = os.pathsep.join(kept)
        else:
            env.pop("PYTHONPATH", None)

    work_real = spec.work_dir.resolve()
    tmp_real = spec.tmp_dir.resolve()
    env["PWD"] = str(work_real)
    env["TMPDIR"] = str(tmp_real)
    # Redirect omp's daemon state (socket/token/db) into the writable sandbox
    # tmp: on startup omp probes the host daemon socket and throws on EPERM
    # instead of falling back, and candidates must never lease sessions
    # against the host daemon. The redirected socket does not exist, so omp
    # enrolls offline leases locally. A TCP endpoint override is dropped too.
    env["OMP_DAEMON_DIR"] = str(tmp_real / "omp-daemon")
    env.pop("OMP_DAEMON_TCP", None)

    deny_dirs: list[Path] = []
    for d in spec.deny_paths:
        d_res = d.resolve()
        if d_res.is_dir() or not d_res.exists():
            deny_dirs.append(d_res)
    allow_read_resolved = [
        p.resolve() for p in (*spec.extra_read_paths, *spec.extra_ro_subpaths)
    ]

    raw_path = env.get("PATH", "")
    kept_parts: list[str] = []
    for entry in raw_path.split(os.pathsep):
        if not entry:
            continue
        entry_path = Path(entry)
        try:
            entry_res = entry_path.resolve()
        except OSError:
            continue
        if any(_is_within_or_equal(entry_res, deny_dir) for deny_dir in deny_dirs):
            continue
        if _is_within_or_equal(entry_res, home) and not any(
            _is_within_or_equal(entry_res, allowed) for allowed in allow_read_resolved
        ):
            continue
        kept_parts.append(entry)

    prepended = [str(p.resolve()) for p in spec.prepend_path_dirs]
    combined_parts = prepended + [p for p in kept_parts if p not in prepended]
    env["PATH"] = os.pathsep.join(combined_parts) if combined_parts else _SYSTEM_FALLBACK_PATH
    for key, val in spec.extra_env:
        env[key] = val
    return env


def build_seatbelt_profile(spec: SandboxSpec, *, home_real: Path | None = None) -> str:
    """Build a strict-allowlist macOS Seatbelt SBPL profile for run/judge/validate."""
    home = (home_real if home_real is not None else Path.home()).resolve()
    sb_parent = spec.sandbox_parent.resolve()
    run_root = spec.run_root.resolve()
    work_dir = spec.work_dir.resolve()
    session_dir = spec.session_dir.resolve()
    tmp_dir = spec.tmp_dir.resolve()
    volumes = Path("/Volumes")

    lines: list[str] = [
        "(version 1)",
        "(allow default)",
        ";; Default-deny filesystem writes",
        "(deny file-write*)",
        '(allow file-write* (subpath "/dev/fd"))',
        '(allow file-write* (regex #"^/dev/ttys[0-9]+$"))',
    ]
    for dev_node in _DEV_WRITE_LITERALS:
        lines.append(f"(allow file-write* (literal {_sbpl_quote(dev_node)}))")
    lines.append(f"(allow file-write* (subpath {_sbpl_quote(str(session_dir))}))")
    lines.append(f"(allow file-write* (subpath {_sbpl_quote(str(tmp_dir))}))")
    if spec.work_writable:
        lines.append(f"(allow file-write* (subpath {_sbpl_quote(str(work_dir))}))")
    for extra_w in spec.extra_write_paths:
        lines.append(f"(allow file-write* {_path_filter(extra_w.resolve())})")
    if spec.stage == "judge":
        # The judge attaches screenshots and omp persists them as content-
        # addressed blobs under the agent dir; denying that write makes the
        # judge exit 1 at shutdown. Write-only: reads stay denied below.
        blobs_dir = (home / ".omp" / "agent" / "blobs").resolve()
        lines.append(f'(allow file-write* (subpath {_sbpl_quote(str(blobs_dir))}))')
        lines.append(f"(allow file-read-metadata (subpath {_sbpl_quote(str(blobs_dir))}))")

    lines.append(";; Strict read denials")
    deny_targets: list[Path] = []
    for base in (home, volumes, sb_parent, *spec.deny_paths):
        for candidate in (base, base.resolve()):
            if candidate not in deny_targets:
                deny_targets.append(candidate)
    for d in deny_targets:
        if d in (home, home.resolve(), volumes, volumes.resolve(), sb_parent):
            lines.append(f"(deny file-read* (subpath {_sbpl_quote(str(d))}))")
        else:
            lines.append(f"(deny file-read* {_path_filter(d)})")

    lines.append(";; Minimal read allowlist")
    ro_files: list[Path] = []
    omp_root = home / ".omp"
    for rel in _OMP_RO_FILES:
        p = (omp_root / rel).resolve()
        if p.exists() and p not in ro_files:
            ro_files.append(p)
    for db_rel, wal_rels in _OMP_RO_WAL_SIBLINGS:
        if (omp_root / db_rel).exists():
            for wal_rel in wal_rels:
                wal_path = (omp_root / wal_rel).resolve()
                if wal_path not in ro_files:
                    ro_files.append(wal_path)

    for extra_ro in spec.extra_ro_files:
        p = extra_ro.resolve()
        if p not in ro_files:
            ro_files.append(p)

    for omp_bin_path in _resolve_omp_binaries(spec, sb_parent):
        if omp_bin_path not in ro_files:
            ro_files.append(omp_bin_path)

    ro_subpaths: list[Path] = [run_root]
    omp_natives = (omp_root / "natives").resolve()
    if omp_natives.is_dir():
        ro_subpaths.append(omp_natives)

    broad_roots = (Path("/"), home, home.parent, volumes, volumes.resolve())
    resolved_deny = [d.resolve() for d in spec.deny_paths]
    for sub in spec.extra_ro_subpaths:
        sub_res = sub.resolve()
        if any(_is_within_or_equal(root, sub_res) for root in broad_roots):
            raise ValueError(f"Sandbox extra_ro_subpath is too broad and forbidden: {sub_res}")
        if _paths_overlap(sub_res, sb_parent):
            raise ValueError(f"Sandbox extra_ro_subpath overlaps sandbox parent: {sub_res}")
        for denied in resolved_deny:
            if _paths_overlap(sub_res, denied):
                raise ValueError(
                    f"Sandbox extra_ro_subpath {sub_res} overlaps protected path {denied}"
                )
        if sub_res not in ro_subpaths:
            ro_subpaths.append(sub_res)

    extra_ro_resolved = [p.resolve() for p in (*spec.extra_read_paths, *spec.extra_write_paths)]
    ancestors = _collect_ancestors([*ro_files, *ro_subpaths, *extra_ro_resolved])
    for anc in ancestors:
        lines.append(f"(allow file-read-metadata (literal {_sbpl_quote(str(anc))}))")

    for p in ro_files:
        lines.append(f"(allow file-read* (literal {_sbpl_quote(str(p))}))")
    for sub in ro_subpaths:
        lines.append(f"(allow file-read* (subpath {_sbpl_quote(str(sub))}))")
    for extra in extra_ro_resolved:
        lines.append(f"(allow file-read* {_path_filter(extra)})")

    return "\n".join(lines) + "\n"


class NoopSandbox:
    name: str = "off"

    def check_available(self) -> None:
        return None

    def prepare_command(
        self,
        cmd: list[str],
        spec: SandboxSpec,
        base_env: Mapping[str, str] | None = None,
    ) -> SandboxedCommand:
        return SandboxedCommand(
            argv=list(cmd),
            cwd=spec.work_dir.resolve(),
            env=sanitize_env(spec, base_env),
            profile_text=None,
            backend_name=self.name,
        )


class SeatbeltSandbox:
    name: str = "seatbelt"

    def __init__(self, sandbox_exec_bin: str = SANDBOX_EXEC_BIN) -> None:
        self._sandbox_exec_bin = sandbox_exec_bin

    def check_available(self) -> None:
        if sys.platform != "darwin":
            raise SandboxUnavailableError(
                f"macOS Seatbelt sandbox is only supported on darwin (got {sys.platform!r}). "
                "Re-run with `--no-sandbox` or set `sandbox.mode: off` to disable."
            )
        exe = Path(self._sandbox_exec_bin)
        if not exe.exists() or not os.access(exe, os.X_OK):
            raise SandboxUnavailableError(
                f"Seatbelt executable not found or not executable: {self._sandbox_exec_bin}. "
                "Re-run with `--no-sandbox` to disable."
            )
        with tempfile.TemporaryDirectory(prefix="fair-eval-sb-probe-") as tmp_dir:
            probe_dir = Path(tmp_dir).resolve()
            secret = probe_dir / "probe.txt"
            secret.write_text("probe", encoding="utf-8")
            probe_profile = (
                "(version 1)\n"
                "(allow default)\n"
                f"(deny file-read* (subpath {_sbpl_quote(str(probe_dir))}))\n"
            )
            try:
                proc = subprocess.run(
                    [self._sandbox_exec_bin, "-p", probe_profile, "--", "/bin/cat", str(secret)],
                    cwd="/tmp",
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                raise SandboxUnavailableError(
                    f"Seatbelt enforcement probe failed to execute: {exc}"
                ) from exc
            if proc.returncode == 0:
                raise SandboxUnavailableError(
                    "Seatbelt failed enforcement probe (test read was not blocked)."
                )

    def prepare_command(
        self,
        cmd: list[str],
        spec: SandboxSpec,
        base_env: Mapping[str, str] | None = None,
    ) -> SandboxedCommand:
        profile = build_seatbelt_profile(spec)
        return SandboxedCommand(
            argv=[self._sandbox_exec_bin, "-p", profile, "--", *cmd],
            cwd=spec.work_dir.resolve(),
            env=sanitize_env(spec, base_env),
            profile_text=profile,
            backend_name=self.name,
        )


def resolve_sandbox_backend(
    sandbox_cfg: SandboxConfig | None = None,
    *,
    no_sandbox: bool = False,
) -> SandboxBackend:
    """Resolve the active SandboxBackend, failing closed unless explicitly disabled."""
    cfg = sandbox_cfg if sandbox_cfg is not None else SandboxConfig()
    if no_sandbox or cfg.mode == "off":
        return NoopSandbox()
    if sys.platform != "darwin":
        raise SandboxUnavailableError(
            f"OS-level sandbox requires macOS Seatbelt (current platform: {sys.platform!r}). "
            "Pass `--no-sandbox` or configure `sandbox.mode: off` to run without isolation."
        )
    if cfg.mode in ("auto", "seatbelt"):
        return SeatbeltSandbox()
    raise SandboxUnavailableError(f"Unsupported sandbox mode: {cfg.mode!r}")


def format_eperm_hint(stderr_text: str, backend_name: str | None) -> str | None:
    """Return a concise diagnostic hint when Seatbelt EPERM appears in subprocess stderr."""
    if backend_name != "seatbelt":
        return None
    if "Operation not permitted" in stderr_text or "EPERM" in stderr_text:
        return (
            " (Hint: blocked by strict Seatbelt sandbox; add required paths via "
            "sandbox.extra_read_paths / sandbox.extra_write_paths or debug with --no-sandbox)"
        )
    return None
