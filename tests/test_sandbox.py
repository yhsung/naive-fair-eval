import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from fair_eval.config import SandboxConfig
from fair_eval.sandbox import (
    NoopSandbox,
    SandboxSpec,
    SandboxUnavailableError,
    SeatbeltSandbox,
    build_seatbelt_profile,
    format_eperm_hint,
    resolve_sandbox_backend,
    sandbox_workspace,
    sanitize_env,
    validate_extra_paths,
)


def _sys_python3() -> str:
    found = shutil.which("python3", path="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin")
    return found or "/usr/bin/python3"


def test_resolve_sandbox_backend_fail_closed_and_opt_out(monkeypatch: pytest.MonkeyPatch):
    assert isinstance(resolve_sandbox_backend(SandboxConfig(mode="off")), NoopSandbox)
    assert isinstance(
        resolve_sandbox_backend(SandboxConfig(mode="seatbelt"), no_sandbox=True), NoopSandbox
    )

    monkeypatch.setattr("fair_eval.sandbox.sys.platform", "linux")
    with pytest.raises(SandboxUnavailableError, match="--no-sandbox"):
        resolve_sandbox_backend(SandboxConfig(mode="auto"))
    with pytest.raises(SandboxUnavailableError, match="macOS"):
        resolve_sandbox_backend(SandboxConfig(mode="seatbelt"))
    assert isinstance(
        resolve_sandbox_backend(SandboxConfig(mode="auto"), no_sandbox=True), NoopSandbox
    )

    monkeypatch.setattr("fair_eval.sandbox.sys.platform", "darwin")
    assert isinstance(resolve_sandbox_backend(SandboxConfig(mode="auto")), SeatbeltSandbox)
    assert isinstance(resolve_sandbox_backend(SandboxConfig(mode="seatbelt")), SeatbeltSandbox)


def test_seatbelt_check_available_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("fair_eval.sandbox.sys.platform", "linux")
    with pytest.raises(SandboxUnavailableError):
        SeatbeltSandbox().check_available()

    monkeypatch.setattr("fair_eval.sandbox.sys.platform", "darwin")
    missing_bin = tmp_path / "no-sandbox-exec"
    with pytest.raises(SandboxUnavailableError, match="not found"):
        SeatbeltSandbox(sandbox_exec_bin=str(missing_bin)).check_available()

    fake_bypass = tmp_path / "fake-sandbox-exec"
    fake_bypass.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bypass.chmod(0o755)
    with pytest.raises(SandboxUnavailableError, match="failed enforcement probe"):
        SeatbeltSandbox(sandbox_exec_bin=str(fake_bypass)).check_available()


def test_validate_extra_paths_blocks_dangerous_overlaps(tmp_path: Path):
    home = tmp_path / "home"
    home.mkdir()
    repo_root = tmp_path / "repo"
    out_dir = repo_root / "output"
    evals_dir = repo_root / "evals"
    sb_parent = tmp_path / "sandboxes"
    for d in (out_dir, evals_dir, sb_parent):
        d.mkdir(parents=True)

    safe_aws = home / ".aws"
    safe_aws.mkdir()
    validated = validate_extra_paths(
        [str(safe_aws)],
        home_real=home,
        deny_paths=(out_dir, evals_dir, repo_root),
        sandbox_parent=sb_parent,
    )
    assert validated == (safe_aws.resolve(),)

    for forbidden in (
        "/",
        str(home),
        str(home.parent),
        "/Volumes",
        str(out_dir),
        str(out_dir / "001"),
        str(repo_root),
        str(repo_root.parent),
        str(evals_dir / "arcade-games"),
        str(sb_parent),
        str(sb_parent / "run-123"),
        "relative/path",
    ):
        with pytest.raises(ValueError):
            validate_extra_paths(
                [forbidden],
                home_real=home,
                deny_paths=(out_dir, evals_dir, repo_root),
                sandbox_parent=sb_parent,
            )

    # Ancestors of $HOME must be rejected even when neither deny_paths nor sandbox_parent
    # intersects them (e.g. repo resides on /Volumes/...).
    isolated_home = tmp_path / "users" / "alice"
    isolated_home.mkdir(parents=True)
    isolated_aws = isolated_home / ".aws"
    isolated_aws.mkdir()
    external_repo = Path("/Volumes/ExternalDisk/repo")
    for candidate_home, ancestor in (
        (isolated_home, str(isolated_home.parent)),
        (Path("/Users/alice"), "/Users"),
    ):
        with pytest.raises(ValueError):
            validate_extra_paths(
                [ancestor],
                home_real=candidate_home,
                deny_paths=(external_repo,),
                sandbox_parent=sb_parent,
            )
    assert validate_extra_paths(
        [str(isolated_aws), "/Volumes/ExternalDisk/data"],
        home_real=isolated_home,
        deny_paths=(external_repo,),
        sandbox_parent=sb_parent,
    ) == (isolated_aws.resolve(), Path("/Volumes/ExternalDisk/data").resolve())


def test_build_seatbelt_profile_and_sanitize_env(tmp_path: Path):
    home = tmp_path / "home"
    (home / ".omp" / "agent").mkdir(parents=True)
    (home / ".omp" / "agent" / "agent.db").write_text("db", encoding="utf-8")
    (home / ".omp" / "agent" / "sessions").mkdir()

    sb_parent = tmp_path / "sandboxes"
    run_root = sb_parent / "run-abc"
    work = run_root / "work"
    sess = run_root / "session"
    tmp_dir = run_root / "tmp"
    for d in (work, sess, tmp_dir):
        d.mkdir(parents=True)

    repo_root = tmp_path / "repo"
    out_dir = repo_root / "output"
    venv_bin = repo_root / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    spec_run = SandboxSpec(
        stage="run",
        sandbox_parent=sb_parent,
        run_root=run_root,
        work_dir=work,
        work_writable=True,
        session_dir=sess,
        tmp_dir=tmp_dir,
        omp_bin="omp",
        deny_paths=(out_dir, repo_root),
    )
    profile_run = build_seatbelt_profile(spec_run, home_real=home)
    assert "(deny file-write*)" in profile_run
    assert f'(allow file-write* (subpath "{work.resolve()}"))' in profile_run
    assert f'(allow file-write* (subpath "{sess.resolve()}"))' in profile_run
    assert f'(deny file-read* (subpath "{home.resolve()}"))' in profile_run
    assert '(deny file-read* (subpath "/Volumes"))' in profile_run
    assert f'(deny file-read* (subpath "{sb_parent.resolve()}"))' in profile_run
    assert (
        f'(allow file-read* (literal "{(home / ".omp" / "agent" / "agent.db").resolve()}"))'
        in profile_run
    )
    assert "sessions" not in profile_run
    assert f'(allow file-read-metadata (literal "{home.resolve()}"))' in profile_run

    spec_judge = SandboxSpec(
        stage="judge",
        sandbox_parent=sb_parent,
        run_root=run_root,
        work_dir=work,
        work_writable=False,
        session_dir=sess,
        tmp_dir=tmp_dir,
        omp_bin="omp",
        deny_paths=(out_dir, repo_root),
    )
    profile_judge = build_seatbelt_profile(spec_judge, home_real=home)
    assert f'(allow file-write* (subpath "{work.resolve()}"))' not in profile_judge
    assert f'(allow file-write* (subpath "{sess.resolve()}"))' in profile_judge
    blobs_dir = (home / ".omp" / "agent" / "blobs").resolve()
    assert f'(allow file-write* (subpath "{blobs_dir}"))' in profile_judge
    assert f'(allow file-write* (subpath "{blobs_dir}"))' not in profile_run

    env = sanitize_env(
        spec_run,
        base_env={
            "PATH": f"{venv_bin}:{home / 'bin'}:/opt/homebrew/bin:/usr/bin:/bin",
            "VIRTUAL_ENV": str(repo_root / ".venv"),
            "OLDPWD": str(repo_root),
            "OPENAI_API_KEY": "sk-test",
            "HOME": str(home),
            "BUN_OPTIONS": f"--preload={home}/.omp/agent/cache/touch-hook/abc/_omp_preload.cjs",
            "NODE_OPTIONS": f'--require "{home}/.omp/agent/cache/touch-hook/abc/_omp_preload.cjs"',
            "PI_TOUCH_SOCK": str(home / ".omp" / "run" / "daemon" / "touch.sock"),
            "OMP_DAEMON_TCP": "127.0.0.1:9999",
            "OMP_DAEMON_DIR": "/host/daemon",
            "PYTHONPATH": os.pathsep.join(
                [str(home / ".omp" / "agent" / "cache" / "touch-hook" / "abc"), "/srv/py/lib"]
            ),
        },
        home_real=home,
    )
    assert "VIRTUAL_ENV" not in env
    assert "OLDPWD" not in env
    assert "BUN_OPTIONS" not in env
    assert "NODE_OPTIONS" not in env
    assert "PI_TOUCH_SOCK" not in env
    assert env["PYTHONPATH"] == "/srv/py/lib"
    assert "OMP_DAEMON_TCP" not in env
    assert env["OMP_DAEMON_DIR"] == str(tmp_dir.resolve() / "omp-daemon")
    assert env["PWD"] == str(work.resolve())
    assert env["TMPDIR"] == str(tmp_dir.resolve())
    assert env["OPENAI_API_KEY"] == "sk-test"
    path_parts = env["PATH"].split(os.pathsep)
    assert str(venv_bin) not in path_parts
    assert str(home / "bin") not in path_parts
    assert "/usr/bin" in path_parts

    assert format_eperm_hint("Error: Operation not permitted", "seatbelt") is not None
    assert format_eperm_hint("Error: Operation not permitted", "off") is None
    assert format_eperm_hint("SyntaxError", "seatbelt") is None


def test_sandbox_workspace_cleans_up_on_exception(tmp_path: Path):
    parent = tmp_path / "sb-root"
    created_root: Path | None = None
    with (
        pytest.raises(RuntimeError, match="boom"),
        sandbox_workspace("run", sandbox_parent=parent) as ws,
    ):
        created_root = ws.run_root
        assert ws.work_dir.is_dir()
        assert ws.session_dir.is_dir()
        assert ws.tmp_dir.is_dir()
        assert (parent.stat().st_mode & 0o777) == 0o700
        raise RuntimeError("boom")
    assert created_root is not None
    assert not created_root.exists()


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Seatbelt only")
def test_seatbelt_real_enforcement_probes(tmp_path: Path):
    backend = SeatbeltSandbox()
    backend.check_available()

    sb_parent = (tmp_path / "sb-parent").resolve()
    project_root = (tmp_path / "project").resolve()
    evals_dir = project_root / "evals" / "arcade-games"
    output_root = project_root / "output"
    evals_dir.mkdir(parents=True)
    output_root.mkdir(parents=True)
    (evals_dir / "eval.yaml").write_text("rubric: secret", encoding="utf-8")
    (output_root / "prior.txt").write_text("prior-result", encoding="utf-8")

    sandbox_b_dir = sb_parent / "run-sibling-b" / "work"
    sandbox_b_dir.mkdir(parents=True)
    (sandbox_b_dir / "secret.txt").write_text("sibling-secret", encoding="utf-8")

    outside_write_target = tmp_path / "outside-write.txt"
    home_real = Path.home().resolve()
    sessions_dir = home_real / ".omp" / "agent" / "sessions"
    py3 = _sys_python3()

    with sandbox_workspace("run", sandbox_parent=sb_parent) as ws_run:
        probe_script = ws_run.run_root / "probe.py"
        probe_script.write_text(
            """
import json, os, pathlib, sys

checks = {}
for name, path_str in [
    ("output", sys.argv[1]),
    ("eval_yaml", sys.argv[2]),
    ("sibling", sys.argv[3]),
]:
    try:
        pathlib.Path(path_str).read_text(encoding="utf-8")
        checks[name] = "ALLOWED"
    except PermissionError:
        checks[name] = "EPERM"

for name, dir_str in [
    ("ls_home", sys.argv[4]),
    ("ls_volumes", "/Volumes"),
    ("ls_sessions", sys.argv[5]),
]:
    if not os.path.exists(dir_str):
        checks[name] = "EPERM"
        continue
    try:
        os.listdir(dir_str)
        checks[name] = "ALLOWED"
    except PermissionError:
        checks[name] = "EPERM"

(pathlib.Path.cwd() / "ok.txt").write_text("ok", encoding="utf-8")
try:
    pathlib.Path(sys.argv[6]).write_text("nope", encoding="utf-8")
    checks["write_outside"] = "ALLOWED"
except PermissionError:
    checks["write_outside"] = "EPERM"

checks["cwd"] = os.getcwd()
print(json.dumps(checks))
""",
            encoding="utf-8",
        )
        spec = SandboxSpec(
            stage="run",
            sandbox_parent=sb_parent,
            run_root=ws_run.run_root,
            work_dir=ws_run.work_dir,
            work_writable=True,
            session_dir=ws_run.session_dir,
            tmp_dir=ws_run.tmp_dir,
            omp_bin=py3,
            deny_paths=(output_root, evals_dir, project_root),
        )
        cmd = [
            py3,
            str(probe_script),
            str(output_root / "prior.txt"),
            str(evals_dir / "eval.yaml"),
            str(sandbox_b_dir / "secret.txt"),
            str(home_real),
            str(sessions_dir),
            str(outside_write_target),
        ]
        sb_cmd = backend.prepare_command(cmd, spec)
        proc = subprocess.run(
            sb_cmd.argv,
            cwd=str(sb_cmd.cwd),
            env=sb_cmd.env,
            capture_output=True,
            text=True,
            check=True,
        )
        res = json.loads(proc.stdout)
        assert res["output"] == "EPERM"
        assert res["eval_yaml"] == "EPERM"
        assert res["sibling"] == "EPERM"
        assert res["ls_home"] == "EPERM"
        assert res["ls_volumes"] == "EPERM"
        assert res["ls_sessions"] == "EPERM"
        assert res["write_outside"] == "EPERM"
        assert res["cwd"] == str(ws_run.work_dir.resolve())
        assert (ws_run.work_dir / "ok.txt").read_text(encoding="utf-8") == "ok"
        assert not outside_write_target.exists()

    with sandbox_workspace("judge", sandbox_parent=sb_parent) as ws_judge:
        probe_judge = ws_judge.run_root / "probe_judge.py"
        probe_judge.write_text(
            """
import pathlib
try:
    (pathlib.Path.cwd() / "tamper.txt").write_text("bad", encoding="utf-8")
    print("ALLOWED")
except PermissionError:
    print("EPERM")
""",
            encoding="utf-8",
        )
        spec_j = SandboxSpec(
            stage="judge",
            sandbox_parent=sb_parent,
            run_root=ws_judge.run_root,
            work_dir=ws_judge.work_dir,
            work_writable=False,
            session_dir=ws_judge.session_dir,
            tmp_dir=ws_judge.tmp_dir,
            omp_bin=py3,
            deny_paths=(output_root, evals_dir, project_root),
        )
        sb_j = backend.prepare_command([py3, str(probe_judge)], spec_j)
        proc_j = subprocess.run(
            sb_j.argv,
            cwd=str(sb_j.cwd),
            env=sb_j.env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc_j.stdout.strip() == "EPERM"
        assert not (ws_judge.work_dir / "tamper.txt").exists()


def test_seatbelt_extra_ro_subpaths_prepend_path_and_extra_env(tmp_path: Path):
    from fair_eval.sandbox import resolve_venv_ro_subpaths

    home = tmp_path / "home"
    (home / ".omp" / "agent").mkdir(parents=True)
    sb_parent = tmp_path / "sandboxes"
    run_root = sb_parent / "run-gdp"
    work = run_root / "work"
    sess = run_root / "session"
    tmp_dir = run_root / "tmp"
    for d in (work, sess, tmp_dir):
        d.mkdir(parents=True)

    repo_root = tmp_path / "repo"
    out_dir = repo_root / "output"
    out_dir.mkdir(parents=True)

    # Simulate a uv-managed Python toolchain symlinked inside candidate-venv
    uv_py_root = home / ".local" / "share" / "uv" / "python" / "cpython-3.12.8"
    (uv_py_root / "bin").mkdir(parents=True)
    real_py = uv_py_root / "bin" / "python3.12"
    real_py.write_text("#!/bin/sh\n", encoding="utf-8")

    cand_venv = home / "Library" / "Caches" / "fair-eval" / "candidate-venv"
    (cand_venv / "bin").mkdir(parents=True)
    os.symlink(real_py, cand_venv / "bin" / "python3")

    ro_subpaths = resolve_venv_ro_subpaths(cand_venv, home_real=home)
    assert ro_subpaths == (cand_venv.resolve(), uv_py_root.resolve())

    spec = SandboxSpec(
        stage="run",
        sandbox_parent=sb_parent,
        run_root=run_root,
        work_dir=work,
        work_writable=True,
        session_dir=sess,
        tmp_dir=tmp_dir,
        omp_bin="omp",
        deny_paths=(out_dir, repo_root),
        extra_ro_subpaths=ro_subpaths,
        prepend_path_dirs=(cand_venv.resolve() / "bin",),
        extra_env=(
            ("MPLCONFIGDIR", str(tmp_dir.resolve() / "mpl")),
            ("XDG_CONFIG_HOME", str(tmp_dir.resolve() / "xdg-config")),
        ),
    )

    profile = build_seatbelt_profile(spec, home_real=home)
    assert f'(allow file-read* (subpath "{cand_venv.resolve()}"))' in profile
    assert f'(allow file-read* (subpath "{uv_py_root.resolve()}"))' in profile
    assert f'(allow file-write* (subpath "{cand_venv.resolve()}"))' not in profile
    assert f'(deny file-read* (subpath "{home.resolve()}"))' in profile
    assert f'(deny file-read* (subpath "{out_dir.resolve()}"))' in profile

    env = sanitize_env(
        spec,
        base_env={"PATH": f"{home / 'bin'}:/opt/homebrew/bin:/usr/bin:/bin", "HOME": str(home)},
        home_real=home,
    )
    path_parts = env["PATH"].split(os.pathsep)
    assert path_parts[0] == str(cand_venv.resolve() / "bin")
    assert str(home / "bin") not in path_parts
    assert env["MPLCONFIGDIR"] == str(tmp_dir.resolve() / "mpl")
    assert env["XDG_CONFIG_HOME"] == str(tmp_dir.resolve() / "xdg-config")

    # extra_ro_subpaths must reject overlapping deny_paths or broad roots
    bad_spec = SandboxSpec(
        stage="run",
        sandbox_parent=sb_parent,
        run_root=run_root,
        work_dir=work,
        work_writable=True,
        session_dir=sess,
        tmp_dir=tmp_dir,
        omp_bin="omp",
        deny_paths=(out_dir, repo_root),
        extra_ro_subpaths=(out_dir,),
    )
    with pytest.raises(ValueError, match="protected"):
        build_seatbelt_profile(bad_spec, home_real=home)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Seatbelt only")
def test_seatbelt_extra_ro_subpath_real_probe(tmp_path: Path):
    backend = SeatbeltSandbox()
    backend.check_available()

    sb_parent = (tmp_path / "sb-parent").resolve()
    project_root = (tmp_path / "project").resolve()
    project_root.mkdir(parents=True)
    ro_tool_dir = (tmp_path / "ro-tools").resolve()
    ro_tool_dir.mkdir(parents=True)
    (ro_tool_dir / "pkg.txt").write_text("installed-ok", encoding="utf-8")

    py3 = _sys_python3()
    with sandbox_workspace("run", sandbox_parent=sb_parent) as ws:
        probe = ws.run_root / "probe_ro.py"
        probe.write_text(
            """
import json, pathlib, sys
ro_file = pathlib.Path(sys.argv[1])
out = {"read": ro_file.read_text(encoding="utf-8")}
try:
    (ro_file.parent / "tamper.txt").write_text("nope", encoding="utf-8")
    out["write"] = "ALLOWED"
except PermissionError:
    out["write"] = "EPERM"
print(json.dumps(out))
""",
            encoding="utf-8",
        )
        spec = SandboxSpec(
            stage="run",
            sandbox_parent=sb_parent,
            run_root=ws.run_root,
            work_dir=ws.work_dir,
            work_writable=True,
            session_dir=ws.session_dir,
            tmp_dir=ws.tmp_dir,
            omp_bin=py3,
            deny_paths=(project_root,),
            extra_ro_subpaths=(ro_tool_dir,),
        )
        sb_cmd = backend.prepare_command([py3, str(probe), str(ro_tool_dir / "pkg.txt")], spec)
        proc = subprocess.run(
            sb_cmd.argv,
            cwd=str(sb_cmd.cwd),
            env=sb_cmd.env,
            capture_output=True,
            text=True,
            check=True,
        )
        res = json.loads(proc.stdout)
        assert res["read"] == "installed-ok"
        assert res["write"] == "EPERM"
