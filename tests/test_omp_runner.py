import asyncio
import json
import os
import signal
import stat
from pathlib import Path

import pytest

from fair_eval.config import (
    BenchmarkConfig,
    DefaultsConfig,
    EvalConfig,
    JudgeConfig,
    ModelSpec,
    RubricItem,
    SandboxConfig,
)
from fair_eval.omp_runner import (
    build_candidate_command,
    get_omp_version,
    parse_omp_events,
    run_candidate,
    run_matrix,
    validate_omp_models,
)
from fair_eval.sandbox import NoopSandbox, SandboxUnavailableError


def _make_eval() -> EvalConfig:
    return EvalConfig(
        slug="demo-eval",
        title="Demo",
        tools=["read", "write"],
        max_time="2s",
        max_cost=0.5,
        rubric=[RubricItem(id="q", name="Q", weight=100, description="Quality")],
        prompt="write hello.html",
    )


def _make_model(
    slug: str = "m-high", model: str = "prov/mod", thinking: str | None = "high"
) -> ModelSpec:
    return ModelSpec(slug=slug, model=model, thinking=thinking)


def test_build_candidate_command_has_sterile_flags(tmp_path: Path):
    cmd = build_candidate_command(
        omp_bin="omp",
        model_spec=_make_model(),
        eval_cfg=_make_eval(),
        defaults=DefaultsConfig(),
        pair_dir=tmp_path / "pair",
        session_dir=tmp_path / "sess",
    )
    for flag in [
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
        "--tools=read,write",
        "--model=prov/mod",
        "--smol=prov/mod",
        "--slow=prov/mod",
        "--plan=prov/mod",
        "--thinking=high",
    ]:
        assert flag in cmd
    assert cmd[-2:] == ["--", "write hello.html"]


def test_parse_omp_events_defensive_fields():
    events = "\n".join(
        [
            json.dumps(
                {
                    "type": "turn_end",
                    "message": {
                        "usage": {"input_tokens": 100, "output_tokens": 50},
                        "cost_usd": 0.01,
                    },
                }
            ),
            json.dumps(
                {
                    "type": "agent_end",
                    "usage": {
                        "input": 200,
                        "output": 80,
                        "cacheRead": 40,
                        "cost": {"total": 0.025},
                    },
                }
            ),
            "not-json-line",
        ]
    )
    usage, cost = parse_omp_events(events)
    assert usage.input_tokens == 300
    assert usage.output_tokens == 130
    assert usage.cache_read_tokens == 40
    assert usage.total_tokens == 470
    assert cost == pytest.approx(0.035)

    empty_usage, empty_cost = parse_omp_events('{"type": "message"}\n')
    assert empty_usage.input_tokens is None
    assert empty_cost is None


def test_parse_omp_events_prevents_double_counting_nested_messages_and_cost():
    events = "\n".join(
        [
            json.dumps(
                {
                    "type": "turn_end",
                    "cost_usd": 0.01,
                    "message": {
                        "cost_usd": 0.01,
                        "usage": {
                            "input_tokens": 100,
                            "output_tokens": 50,
                            "cost": {"total": 0.01},
                        },
                    },
                }
            ),
            json.dumps(
                {
                    "type": "agent_end",
                    "cost_usd": 0.025,
                    "usage": {
                        "input": 200,
                        "output": 80,
                        "cacheRead": 40,
                        "cost": {"total": 0.025},
                    },
                    "messages": [
                        {
                            "cost_usd": 0.01,
                            "usage": {"input_tokens": 100, "output_tokens": 50},
                        },
                        {
                            "cost_usd": 0.015,
                            "usage": {"input_tokens": 100, "output_tokens": 30},
                        },
                    ],
                }
            ),
        ]
    )
    usage, cost = parse_omp_events(events)
    assert usage.input_tokens == 300
    assert usage.output_tokens == 130
    assert usage.cache_read_tokens == 40
    assert usage.total_tokens == 470
    assert cost == pytest.approx(0.035)


def test_validate_omp_models(tmp_path: Path):
    fake_omp = tmp_path / "omp"
    fake_omp.write_text(
        """#!/usr/bin/env python3
import json, sys
if sys.argv[1:3] == ["models", "--json"]:
    print(json.dumps({"models": [
        {"selector": "prov/mod", "id": "mod", "thinking": ["low", "high"]},
        {"selector": "prov/judge", "id": "judge", "thinking": ["high"]}
    ]}))
    sys.exit(0)
""",
        encoding="utf-8",
    )
    fake_omp.chmod(fake_omp.stat().st_mode | stat.S_IEXEC)

    cfg = BenchmarkConfig(
        judge=JudgeConfig(model="prov/judge", thinking="high"),
        models=[_make_model()],
    )
    warnings = validate_omp_models(cfg, omp_bin=str(fake_omp))
    assert warnings == []

    bad_cfg = BenchmarkConfig(
        judge=JudgeConfig(model="prov/missing", thinking="high"),
        models=[_make_model()],
    )
    with pytest.raises(ValueError, match="prov/missing"):
        validate_omp_models(bad_cfg, omp_bin=str(fake_omp))


async def test_run_candidate_clean_dir_exit_codes_and_resume(tmp_path: Path):
    fake_omp = tmp_path / "omp"
    fake_omp.write_text(
        """#!/usr/bin/env python3
import json, os, pathlib, sys
cwd = None
sess = None
model = None
for a in sys.argv[1:]:
    if a.startswith("--cwd="): cwd = pathlib.Path(a.split("=", 1)[1])
    if a.startswith("--session-dir="): sess = pathlib.Path(a.split("=", 1)[1])
    if a.startswith("--model="): model = a.split("=", 1)[1]

assert cwd is not None and list(cwd.iterdir()) == [], f"cwd not empty: {list(cwd.iterdir())}"
assert not (cwd / ".fair-eval").exists()
sess.mkdir(parents=True, exist_ok=True)
(sess / "session.jsonl").write_text('{"session": 1}\\n', encoding="utf-8")

if model == "prov/cost":
    print(json.dumps({"type": "result", "usage": {"input_tokens": 10, "output_tokens": 5}, "cost_usd": 0.5}))
    sys.exit(3)

(cwd / "index.html").write_text("<h1>Hello</h1>", encoding="utf-8")
print(json.dumps({"type": "result", "usage": {"input_tokens": 120, "output_tokens": 40}, "cost_usd": 0.02}))
sys.exit(0)
""",
        encoding="utf-8",
    )
    fake_omp.chmod(fake_omp.stat().st_mode | stat.S_IEXEC)

    out_dir = tmp_path / "output"
    ev = _make_eval()
    defaults = DefaultsConfig()

    res1, skipped1 = await run_candidate(
        _make_model(),
        ev,
        defaults,
        out_dir,
        omp_bin=str(fake_omp),
        force=False,
        omp_version="19.5.1",
        trial_id="001",
    )
    assert not skipped1
    assert res1.status == "ok"
    assert res1.trial_id == "001"
    assert res1.files_created == ["index.html"]
    assert res1.cost_usd == pytest.approx(0.02)
    assert (out_dir / "m-high" / "demo-eval" / ".fair-eval" / "session.jsonl").exists()
    run_meta = json.loads((out_dir / "m-high" / "demo-eval" / ".fair-eval" / "run.json").read_text())
    assert run_meta["trial_id"] == "001"

    res2, skipped2 = await run_candidate(
        _make_model(), ev, defaults, out_dir, omp_bin=str(fake_omp), force=False
    )
    assert skipped2
    assert res2.status == "ok"

    res_cost, _ = await run_candidate(
        _make_model(slug="m-cost", model="prov/cost"), ev, defaults, out_dir, omp_bin=str(fake_omp)
    )
    assert res_cost.status == "max_cost"
    assert res_cost.exit_code == 3


def test_get_omp_version_and_catalog_warnings(tmp_path: Path):
    fake_omp = tmp_path / "omp"
    fake_omp.write_text(
        """#!/usr/bin/env python3
import json, sys
if sys.argv[1:] == ["--version"]:
    print("omp banner\\n19.5.2\\n")
    sys.exit(0)
if sys.argv[1:3] == ["models", "--json"]:
    print(json.dumps({"models": [
        {"selector": "prov/mod", "id": "mod", "thinking": ["low"]},
        {"selector": "prov/judge", "id": "judge-id", "thinking": ["high"]}
    ]}))
    sys.exit(0)
sys.exit(1)
""",
        encoding="utf-8",
    )
    fake_omp.chmod(fake_omp.stat().st_mode | stat.S_IEXEC)

    assert get_omp_version(str(fake_omp)) == "19.5.2"
    assert get_omp_version(str(tmp_path / "missing-omp")) is None

    cfg = BenchmarkConfig(
        judge=JudgeConfig(model="judge-id", thinking="high"),
        models=[_make_model(thinking="high")],
    )
    warnings = validate_omp_models(cfg, omp_bin=str(fake_omp))
    assert len(warnings) == 1
    assert "thinking='high'" in warnings[0]


def test_build_candidate_command_without_thinking_and_defaults(tmp_path: Path):
    ev = EvalConfig(
        slug="e1",
        title="E1",
        tools=["read"],
        rubric=[RubricItem(id="q", name="Q", weight=100, description="Q")],
        prompt="hello",
    )
    cmd = build_candidate_command(
        omp_bin="omp",
        model_spec=_make_model(thinking=None),
        eval_cfg=ev,
        defaults=DefaultsConfig(max_time="10m", max_cost=1.5, thinking=None),
        pair_dir=tmp_path / "pair",
        session_dir=tmp_path / "sess",
    )
    assert not any(arg.startswith("--thinking=") for arg in cmd)
    assert "--max-time=10m" in cmd
    assert "--max-cost=1.5" in cmd


async def test_run_candidate_error_force_timeout_and_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    fake_omp = tmp_path / "omp"
    fake_omp.write_text(
        """#!/usr/bin/env python3
import json, pathlib, sys, time
if sys.argv[1:] == ["--version"]:
    print("20.0.0")
    sys.exit(0)

cwd = None
model = None
for a in sys.argv[1:]:
    if a.startswith("--cwd="): cwd = pathlib.Path(a.split("=", 1)[1])
    if a.startswith("--model="): model = a.split("=", 1)[1]

if model == "prov/err":
    print("boom on stderr", file=sys.stderr)
    sys.exit(2)
if model == "prov/slow":
    time.sleep(2.0)
    sys.exit(0)

(cwd / "out.txt").write_text("ok", encoding="utf-8")
print(json.dumps({"type": "result", "usage": {"input_tokens": 5, "output_tokens": 2}, "cost_usd": 0.01}))
sys.exit(0)
""",
        encoding="utf-8",
    )
    fake_omp.chmod(fake_omp.stat().st_mode | stat.S_IEXEC)

    out_dir = tmp_path / "output"
    ev = _make_eval()
    defaults = DefaultsConfig()

    # Error exit code
    res_err, skipped_err = await run_candidate(
        _make_model(slug="m-err", model="prov/err"), ev, defaults, out_dir, omp_bin=str(fake_omp)
    )
    assert not skipped_err
    assert res_err.status == "error"
    assert res_err.exit_code == 2
    assert "boom on stderr" in (res_err.error or "")
    assert res_err.command_args[-1] == "<prompt>"
    run_json = json.loads((out_dir / "m-err" / "demo-eval" / ".fair-eval" / "run.json").read_text())
    assert run_json["command_args"][-1] == "<prompt>"

    # Matrix run + force rerun
    cfg = BenchmarkConfig(
        defaults=DefaultsConfig(concurrency=2),
        judge=JudgeConfig(model="prov/judge"),
        models=[_make_model(slug="m1", model="prov/ok1"), _make_model(slug="m2", model="prov/ok2")],
    )
    results = await run_matrix(cfg, cfg.models, [ev], out_dir, omp_bin=str(fake_omp))
    assert len(results) == 2
    assert all(r.status == "ok" and not skipped and r.omp_version == "20.0.0" for r, skipped in results)

    # Re-run without force skips; with force re-runs
    results_cached = await run_matrix(cfg, cfg.models, [ev], out_dir, omp_bin=str(fake_omp))
    assert all(skipped for _, skipped in results_cached)
    results_forced = await run_matrix(
        cfg, cfg.models, [ev], out_dir, omp_bin=str(fake_omp), force=True
    )
    assert all(not skipped for _, skipped in results_forced)

    # Hard timeout test (hard_timeout = max_time_sec + 60.0 -> 0.05s via monkeypatch)
    monkeypatch.setattr("fair_eval.omp_runner.parse_duration_seconds", lambda _v: -59.95)
    res_to, _ = await run_candidate(
        _make_model(slug="m-slow", model="prov/slow"), ev, defaults, out_dir, omp_bin=str(fake_omp)
    )
    assert res_to.status == "timeout"
    assert "hard timeout" in (res_to.error or "")


def _is_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


async def test_run_candidate_sigkill_escalation_and_cancel_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pid_file = tmp_path / "pids.json"
    fake_omp = tmp_path / "omp"
    fake_omp.write_text(
        f"""#!/usr/bin/env python3
import json, os, signal, subprocess, sys, time

signal.signal(signal.SIGTERM, signal.SIG_IGN)
child = subprocess.Popen([sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)"])
with open({str(pid_file)!r}, "w", encoding="utf-8") as fh:
    json.dump({{"parent": os.getpid(), "child": child.pid}}, fh)
time.sleep(30)
""",
        encoding="utf-8",
    )
    fake_omp.chmod(fake_omp.stat().st_mode | stat.S_IEXEC)

    out_dir = tmp_path / "output"
    ev = _make_eval()
    defaults = DefaultsConfig()

    monkeypatch.setattr("fair_eval.omp_runner.TERMINATE_GRACE_SECONDS", 0.1)
    monkeypatch.setattr("fair_eval.omp_runner.parse_duration_seconds", lambda _v: -59.5)

    res_to, _ = await run_candidate(
        _make_model(slug="m-sigkill", model="prov/sigkill"),
        ev,
        defaults,
        out_dir,
        omp_bin=str(fake_omp),
        sandbox=NoopSandbox(),
    )
    assert res_to.status == "timeout"
    assert res_to.exit_code == -signal.SIGKILL
    pids = json.loads(pid_file.read_text(encoding="utf-8"))
    await asyncio.sleep(0.05)
    assert not _is_pid_alive(pids["parent"])
    assert not _is_pid_alive(pids["child"])

    # Cancellation cleanup test
    pid_file.unlink()
    monkeypatch.setattr("fair_eval.omp_runner.parse_duration_seconds", lambda _v: 10.0)
    task = asyncio.create_task(
        run_candidate(
            _make_model(slug="m-cancel", model="prov/cancel"),
            ev,
            defaults,
            out_dir,
            omp_bin=str(fake_omp),
            sandbox=NoopSandbox(),
        )
    )
    for _ in range(50):
        if pid_file.exists():
            break
        await asyncio.sleep(0.05)
    assert pid_file.exists()
    cancel_pids = json.loads(pid_file.read_text(encoding="utf-8"))

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    await asyncio.sleep(0.05)
    assert not _is_pid_alive(cancel_pids["parent"])
    assert not _is_pid_alive(cancel_pids["child"])


async def test_run_candidate_excludes_symlinks_from_files_created(tmp_path: Path):
    fake_omp = tmp_path / "omp"
    fake_omp.write_text(
        """#!/usr/bin/env python3
import json, os, pathlib, sys
cwd = pathlib.Path(next(a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--cwd=")))
(cwd / "index.html").write_text("<h1>OK</h1>", encoding="utf-8")
(cwd / ".fair-eval").mkdir(exist_ok=True)
(cwd / ".fair-eval" / "secret.txt").write_text("secret", encoding="utf-8")
os.symlink(".fair-eval/secret.txt", cwd / "leak-run.html")
os.symlink("/etc/passwd", cwd / "leak-passwd.txt")
os.symlink("/nonexistent/target", cwd / "broken.html")
os.symlink("/etc", cwd / "leak-dir")
print(json.dumps({"type": "result", "usage": {"input_tokens": 10, "output_tokens": 5}, "cost_usd": 0.01}))
sys.exit(0)
""",
        encoding="utf-8",
    )
    fake_omp.chmod(fake_omp.stat().st_mode | stat.S_IEXEC)

    res, skipped = await run_candidate(
        _make_model(slug="m-sym", model="prov/sym"),
        _make_eval(),
        DefaultsConfig(),
        tmp_path / "output",
        omp_bin=str(fake_omp),
    )
    assert not skipped
    assert res.status == "ok"
    assert res.files_created == ["index.html"]


async def test_run_candidate_cancelling_during_timeout_grace_period_escalates_to_sigkill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import fair_eval.omp_runner as omp_mod

    pid_file = tmp_path / "pids.json"
    fake_omp = tmp_path / "omp"
    fake_omp.write_text(
        f"""#!/usr/bin/env python3
import json, os, signal, subprocess, sys, time

signal.signal(signal.SIGTERM, signal.SIG_IGN)
child = subprocess.Popen([sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)"])
with open({str(pid_file)!r}, "w", encoding="utf-8") as fh:
    json.dump({{"parent": os.getpid(), "child": child.pid}}, fh)
time.sleep(30)
""",
        encoding="utf-8",
    )
    fake_omp.chmod(fake_omp.stat().st_mode | stat.S_IEXEC)

    sigterm_sent = asyncio.Event()
    orig_signal = omp_mod._signal_process_group

    def _spy_signal(proc, sig):
        orig_signal(proc, sig)
        if sig == signal.SIGTERM:
            sigterm_sent.set()

    monkeypatch.setattr(omp_mod, "_signal_process_group", _spy_signal)
    monkeypatch.setattr(omp_mod, "TERMINATE_GRACE_SECONDS", 5.0)
    monkeypatch.setattr(omp_mod, "parse_duration_seconds", lambda _v: -59.5)

    task = asyncio.create_task(
        run_candidate(
            _make_model(slug="m-cancel-to", model="prov/cancel-to"),
            _make_eval(),
            DefaultsConfig(),
            tmp_path / "output",
            omp_bin=str(fake_omp),
            sandbox=NoopSandbox(),
        )
    )
    await asyncio.wait_for(sigterm_sent.wait(), timeout=2.0)
    assert pid_file.exists()
    pids = json.loads(pid_file.read_text(encoding="utf-8"))

    t_cancel = asyncio.get_running_loop().time()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    elapsed = asyncio.get_running_loop().time() - t_cancel

    assert elapsed < 2.0
    await asyncio.sleep(0.05)
    assert not _is_pid_alive(pids["parent"])
    assert not _is_pid_alive(pids["child"])


async def test_run_candidate_sandbox_staging_neutral_cwd_and_isolation(tmp_path: Path):
    import sys

    out_dir = tmp_path / "output"
    out_dir.mkdir()
    secret_prior = out_dir / "other-model" / "demo-eval" / "secret.html"
    secret_prior.parent.mkdir(parents=True)
    secret_prior.write_text("prior-model-secret", encoding="utf-8")

    fake_omp = tmp_path / "omp"
    fake_omp.write_text(
        f"""#!/usr/bin/env python3
import json, os, pathlib, sys
cwd = pathlib.Path(next(a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--cwd=")))
sess = pathlib.Path(next(a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--session-dir=")))
sess.mkdir(parents=True, exist_ok=True)
(sess / "session.jsonl").write_text('{{"s": 1}}\\n', encoding="utf-8")

assert os.path.realpath(os.getcwd()) == os.path.realpath(str(cwd))
assert "m-sandbox" not in str(cwd)
assert "output" not in str(cwd)

# Attempt to read prior model output
try:
    pathlib.Path({str(secret_prior)!r}).read_text(encoding="utf-8")
    leak = "READ_ALLOWED"
except PermissionError:
    leak = "EPERM"

(cwd / "index.html").write_text(f"<h1>{{leak}}</h1>", encoding="utf-8")
os.symlink({str(secret_prior)!r}, cwd / "symlink-leak.html")
print(json.dumps({{"type": "result", "usage": {{"input_tokens": 10, "output_tokens": 5}}, "cost_usd": 0.01}}))
sys.exit(0)
""",
        encoding="utf-8",
    )
    fake_omp.chmod(fake_omp.stat().st_mode | stat.S_IEXEC)

    res, skipped = await run_candidate(
        _make_model(slug="m-sandbox", model="prov/sb"),
        _make_eval(),
        DefaultsConfig(),
        out_dir,
        omp_bin=str(fake_omp),
    )
    assert not skipped
    assert res.status == "ok"
    assert res.files_created == ["index.html"]
    pair_dir = out_dir / "m-sandbox" / "demo-eval"
    assert not (pair_dir / "symlink-leak.html").exists()
    if sys.platform == "darwin":
        assert res.sandbox_backend == "seatbelt"
        assert (pair_dir / "index.html").read_text(encoding="utf-8") == "<h1>EPERM</h1>"


async def test_run_candidate_fail_closed_on_sandbox_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("fair_eval.sandbox.sys.platform", "linux")
    with pytest.raises(SandboxUnavailableError):
        await run_candidate(
            _make_model(),
            _make_eval(),
            DefaultsConfig(),
            tmp_path / "output",
            sandbox_cfg=SandboxConfig(mode="auto"),
        )


async def test_run_candidate_session_copy_ignores_symlinks_dangling_and_dirs(tmp_path: Path):
    out_dir = tmp_path / "output"
    fake_omp = tmp_path / "omp"
    fake_omp.write_text(
        """#!/usr/bin/env python3
import json, os, pathlib, sys
cwd = pathlib.Path(next(a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--cwd=")))
sess = pathlib.Path(next(a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--session-dir=")))
sess.mkdir(parents=True, exist_ok=True)
(sess / "000-dir.jsonl").mkdir()
os.symlink("/nonexistent/target", sess / "001-dangling.jsonl")
os.symlink("/etc/passwd", sess / "002-escape.jsonl")
(sess / "zz-real.jsonl").write_text('{"real": true}\\n', encoding="utf-8")
(cwd / "index.html").write_text("<h1>OK</h1>", encoding="utf-8")
print(json.dumps({"type": "result", "usage": {"input_tokens": 10, "output_tokens": 5}, "cost_usd": 0.01}))
sys.exit(0)
""",
        encoding="utf-8",
    )
    fake_omp.chmod(fake_omp.stat().st_mode | stat.S_IEXEC)

    res, skipped = await run_candidate(
        _make_model(slug="m-sess-sym", model="prov/sess"),
        _make_eval(),
        DefaultsConfig(),
        out_dir,
        omp_bin=str(fake_omp),
    )
    assert not skipped
    assert res.status == "ok"
    session_copy = out_dir / "m-sess-sym" / "demo-eval" / ".fair-eval" / "session.jsonl"
    assert session_copy.is_file()
    assert not session_copy.is_symlink()
    assert session_copy.read_text(encoding="utf-8") == '{"real": true}\n'

    # Also verify when ONLY symlinks/dirs exist in sess, run_candidate completes cleanly
    # and no session.jsonl is created.
    fake_omp_only_unsafe = tmp_path / "omp-only-unsafe"
    fake_omp_only_unsafe.write_text(
        """#!/usr/bin/env python3
import json, os, pathlib, sys
cwd = pathlib.Path(next(a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--cwd=")))
sess = pathlib.Path(next(a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--session-dir=")))
sess.mkdir(parents=True, exist_ok=True)
(sess / "000-dir.jsonl").mkdir()
os.symlink("/nonexistent/target", sess / "001-dangling.jsonl")
os.symlink("/etc/passwd", sess / "002-escape.jsonl")
(cwd / "index.html").write_text("<h1>OK</h1>", encoding="utf-8")
print(json.dumps({"type": "result", "usage": {"input_tokens": 10, "output_tokens": 5}, "cost_usd": 0.01}))
sys.exit(0)
""",
        encoding="utf-8",
    )
    fake_omp_only_unsafe.chmod(fake_omp_only_unsafe.stat().st_mode | stat.S_IEXEC)

    res2, skipped2 = await run_candidate(
        _make_model(slug="m-sess-only-bad", model="prov/sess2"),
        _make_eval(),
        DefaultsConfig(),
        out_dir,
        omp_bin=str(fake_omp_only_unsafe),
    )
    assert not skipped2
    assert res2.status == "ok"
    pair2_meta = out_dir / "m-sess-only-bad" / "demo-eval" / ".fair-eval"
    assert (pair2_meta / "run.json").is_file()
    assert not (pair2_meta / "session.jsonl").exists()


def test_validate_omp_models_multi_judge(tmp_path: Path):
    fake_omp = tmp_path / "omp"
    fake_omp.write_text(
        """#!/usr/bin/env python3
import json, sys
if sys.argv[1:3] == ["models", "--json"]:
    print(json.dumps({"models": [
        {"selector": "prov/mod", "id": "mod", "thinking": ["high"]},
        {"selector": "prov/j1", "id": "j1", "thinking": ["high"]},
        {"selector": "prov/j2", "id": "j2", "thinking": ["medium", "high"]},
        {"selector": "prov/j3", "id": "j3", "thinking": ["low"]}
    ]}))
    sys.exit(0)
""",
        encoding="utf-8",
    )
    fake_omp.chmod(fake_omp.stat().st_mode | stat.S_IEXEC)

    cfg = BenchmarkConfig(
        judges=[
            JudgeConfig(slug="ja", model="prov/j1", thinking="high"),
            JudgeConfig(slug="jb", model="prov/j2", thinking="medium"),
            JudgeConfig(slug="jc", model="prov/j3", thinking="high"),
        ],
        models=[_make_model()],
    )
    warnings = validate_omp_models(cfg, omp_bin=str(fake_omp))
    assert len(warnings) == 1
    assert "judge:jc" in warnings[0]
    assert "thinking='high'" in warnings[0]

    bad_cfg = BenchmarkConfig(
        judges=[
            JudgeConfig(slug="ja", model="prov/j1", thinking="high"),
            JudgeConfig(slug="jb", model="prov/missing-j2", thinking="high"),
        ],
        models=[_make_model()],
    )
    with pytest.raises(ValueError, match=r"judge:jb.*prov/missing-j2"):
        validate_omp_models(bad_cfg, omp_bin=str(fake_omp))

