import json
import stat
from pathlib import Path

import pytest

from fair_eval.config import (
    BenchmarkConfig,
    EvalConfig,
    JudgeConfig,
    ModelSpec,
    RubricItem,
    SandboxConfig,
)
from fair_eval.judge import (
    CriterionScore,
    JudgeResult,
    build_judge_command,
    build_judge_schema,
    compute_weighted_total,
    extract_judge_payload,
    judge_candidate,
    judge_matrix,
    stage_blind_bundle,
)
from fair_eval.sandbox import NoopSandbox, SandboxUnavailableError
from fair_eval.verifier import PageVerifyResult, VerifyResult


def _sample_eval() -> EvalConfig:
    return EvalConfig(
        slug="arcade-games",
        title="Arcade",
        tools=["read", "write"],
        rubric=[
            RubricItem(id="comp", name="Comp", weight=40, description="Complete"),
            RubricItem(id="fun", name="Fun", weight=60, description="Fun"),
        ],
        prompt="write games",
    )


def _sample_verify(
    *,
    passed: bool = True,
    skipped: bool = False,
    skip_reason: str | None = None,
    found_html_count: int = 1,
    pages: list[PageVerifyResult] | None = None,
) -> VerifyResult:
    if pages is None and found_html_count > 0:
        pages = [
            PageVerifyResult(
                path="snake.html",
                title="Snake",
                console_errors=[],
                page_errors=[],
                failed_requests=[],
                blank_screen=False,
                dom_metrics={"canvas_count": 1},
                screenshots={"initial": ".fair-eval/screenshots/snake-initial.png"},
            )
        ]
    return VerifyResult(
        profile="arcade_games",
        verified_at="2026-12-14T21:00:00+08:00",
        expected_html_count=1,
        found_html_count=found_html_count,
        keyword_matches={},
        passed=passed,
        skipped=skipped,
        skip_reason=skip_reason,
        summary_errors=[],
        pages=pages or [],
    )


def test_compute_weighted_total_math():
    ev = _sample_eval()
    scores = [
        CriterionScore(criterion_id="comp", weight=40, score=8.0, evidence="good"),
        CriterionScore(criterion_id="fun", weight=60, score=5.0, evidence="ok"),
    ]
    # (8/10)*40 + (5/10)*60 = 32 + 30 = 62.0
    assert compute_weighted_total(scores, ev.rubric) == 62.0


def test_compute_weighted_total_validates_missing_duplicate_and_range():
    ev = _sample_eval()
    with pytest.raises(ValueError, match="Missing"):
        compute_weighted_total(
            [CriterionScore(criterion_id="comp", weight=40, score=8.0, evidence="ok")],
            ev.rubric,
        )
    with pytest.raises(ValueError, match="Duplicate"):
        compute_weighted_total(
            [
                CriterionScore(criterion_id="comp", weight=40, score=8.0, evidence="ok"),
                CriterionScore(criterion_id="comp", weight=40, score=7.0, evidence="ok"),
            ],
            ev.rubric,
        )
    with pytest.raises(ValueError, match="range"):
        compute_weighted_total(
            [
                CriterionScore(criterion_id="comp", weight=40, score=11.0, evidence="bad"),
                CriterionScore(criterion_id="fun", weight=60, score=5.0, evidence="ok"),
            ],
            ev.rubric,
        )


def test_build_judge_schema_and_command(tmp_path: Path):
    ev = _sample_eval()
    schema = build_judge_schema(ev)
    assert schema["additionalProperties"] is False
    assert schema["properties"]["scores"]["minItems"] == 2
    assert schema["properties"]["scores"]["maxItems"] == 2
    assert schema["properties"]["scores"]["items"]["properties"]["criterion_id"]["enum"] == [
        "comp",
        "fun",
    ]

    cmd = build_judge_command(
        omp_bin="omp",
        judge_cfg=JudgeConfig(model="prov/judge", thinking="high", max_time="3m", max_cost=1.5),
        schema_path=tmp_path / "schema.json",
        staging_dir=tmp_path / "staging",
        session_dir=tmp_path / "session",
        attached_images=["screenshots/shot-01.png"],
        prompt_text="Judge prompt",
    )
    for expected in (
        "--no-tools",
        "--tools=read",
        "--output-schema-mode=strict",
        f"--output-schema={tmp_path / 'schema.json'}",
        "--model=prov/judge",
        "--thinking=high",
        f"--cwd={tmp_path / 'staging'}",
    ):
        assert expected in cmd
    assert cmd[-3:] == ["--", "@screenshots/shot-01.png", "Judge prompt"]


def test_stage_blind_bundle_has_zero_identity_leakage(tmp_path: Path):
    pair_dir = tmp_path / "output" / "secret-claude-sonnet-high" / "arcade-games"
    shots = pair_dir / ".fair-eval" / "screenshots"
    shots.mkdir(parents=True)
    (pair_dir / "snake.html").write_text("<h1>Snake</h1>", encoding="utf-8")
    (pair_dir / ".fair-eval" / "run.json").write_text(
        json.dumps({"model_slug": "secret-claude-sonnet-high", "cost_usd": 0.42}),
        encoding="utf-8",
    )
    (pair_dir / ".fair-eval" / "omp-events.jsonl").write_text("secret-claude-sonnet-high", encoding="utf-8")
    (pair_dir / ".fair-eval" / "session.jsonl").write_text("secret-claude-sonnet-high", encoding="utf-8")
    (shots / "snake-initial.png").write_bytes(b"fake-png-bytes")

    verify_res = _sample_verify()
    refs_dir = tmp_path / "output" / "_references" / "arcade-games"
    refs_dir.mkdir(parents=True)
    (refs_dir / "manual_notes.md").write_text("Reference note", encoding="utf-8")
    (refs_dir / "ref-demo-viewport.png").write_bytes(b"PNG-REF")

    staging = tmp_path / "staging"
    staging.mkdir()
    attached, prompt = stage_blind_bundle(
        pair_dir=pair_dir,
        eval_cfg=_sample_eval(),
        verify_result=verify_res,
        references_dir=refs_dir,
        staging_dir=staging,
        candidate_id="Candidate-abcd1234",
    )
    assert "screenshots/shot-01.png" in attached
    assert "references/ref-demo-viewport.png" in attached
    assert (staging / "references" / "manual_notes.md").exists()
    assert not (staging / "artifacts" / ".fair-eval").exists()
    assert "secret-claude-sonnet-high" not in prompt
    for p in staging.rglob("*"):
        assert p.name not in {"session.jsonl", "omp-events.jsonl", "run.json"}
        if p.is_file() and p.suffix in {".json", ".txt", ".md", ".html"}:
            text = p.read_text(encoding="utf-8", errors="ignore")
            assert "secret-claude-sonnet-high" not in text
            assert "cost_usd" not in text


def test_extract_judge_payload_from_omp_jsonl():
    payload = {
        "candidate_id": "Candidate-1234",
        "scores": [
            {"criterion_id": "comp", "score": 9.0, "evidence": "3 files"},
            {"criterion_id": "fun", "score": 8.0, "evidence": "particles"},
        ],
        "strengths": ["polished"],
        "weaknesses": ["none"],
        "overall_comment": "solid",
    }
    events = "\n".join(
        [
            json.dumps({"type": "tool_execution_start", "toolName": "yield", "args": payload}),
            json.dumps({"type": "agent_end", "usage": {"input_tokens": 500, "output_tokens": 200}, "cost_usd": 0.04}),
        ]
    )
    extracted = extract_judge_payload(events, events)
    assert extracted["candidate_id"] == "Candidate-1234"
    assert len(extracted["scores"]) == 2


def test_extract_judge_payload_from_embedded_assistant_json():
    payload = {
        "candidate_id": "Candidate-9999",
        "scores": [
            {"criterion_id": "comp", "score": 7.0, "evidence": "ok"},
            {"criterion_id": "fun", "score": 6.0, "evidence": "ok"},
        ],
        "strengths": ["clean"],
        "weaknesses": ["basic"],
        "overall_comment": "good",
    }
    events = json.dumps(
        {
            "type": "message_end",
            "message": {"role": "assistant", "content": [{"type": "text", "text": json.dumps(payload)}]},
        }
    )
    extracted = extract_judge_payload(events, events)
    assert extracted["candidate_id"] == "Candidate-9999"


async def test_judge_candidate_retries_on_exit_4_and_recomputes_score(tmp_path: Path):
    out_dir = tmp_path / "output"
    ev = _sample_eval()
    model_spec = ModelSpec(slug="secret-model-x", model="prov/secret-x", thinking="high")
    pair_dir = out_dir / model_spec.slug / ev.slug
    shots = pair_dir / ".fair-eval" / "screenshots"
    shots.mkdir(parents=True)
    (pair_dir / "snake.html").write_text("<h1>Snake</h1>", encoding="utf-8")
    (shots / "snake-initial.png").write_bytes(b"PNG")
    (pair_dir / ".fair-eval" / "verify.json").write_text(
        _sample_verify().model_dump_json(),
        encoding="utf-8",
    )

    counter_file = tmp_path / "attempts.txt"
    fake_omp = tmp_path / "omp"
    fake_omp.write_text(
        f"""#!/usr/bin/env python3
import json, pathlib, sys
counter = pathlib.Path({str(counter_file)!r})
n = int(counter.read_text()) + 1 if counter.exists() else 1
counter.write_text(str(n))

prompt = sys.argv[-1]
assert "secret-model-x" not in prompt
assert "prov/secret-x" not in prompt
cwd_arg = [a for a in sys.argv if a.startswith("--cwd=")][0].split("=", 1)[1]
assert "secret-model-x" not in cwd_arg

if n == 1:
    sys.stderr.write("schema violation")
    sys.exit(4)

cid = [line for line in prompt.splitlines() if "Candidate-" in line][0].split("Candidate-")[1].split()[0]
cid = "Candidate-" + cid.strip(".,:")
out = {{
    "candidate_id": cid,
    "scores": [
        {{"criterion_id": "comp", "score": 10.0, "evidence": "complete"}},
        {{"criterion_id": "fun", "score": 5.0, "evidence": "average"}},
    ],
    "strengths": ["works"],
    "weaknesses": ["plain"],
    "overall_comment": "ok",
}}
print(json.dumps({{"type": "yield", "data": out, "cost_usd": 0.03}}))
sys.exit(0)
""",
        encoding="utf-8",
    )
    fake_omp.chmod(fake_omp.stat().st_mode | stat.S_IEXEC)

    res, skipped = await judge_candidate(
        model_spec=model_spec,
        eval_cfg=ev,
        judge_cfg=JudgeConfig(model="prov/judge", thinking="high", max_time="2m", max_cost=1.0),
        output_dir=out_dir,
        omp_bin=str(fake_omp),
        sandbox=NoopSandbox(),
    )
    assert not skipped
    assert res.error is None
    # (10/10)*40 + (5/10)*60 = 70.0
    assert res.weighted_total == 70.0
    assert res.judge_cost_usd == pytest.approx(0.03)
    assert counter_file.read_text() == "2"

    # Second call without force uses cached judge.json
    cached, cached_skipped = await judge_candidate(
        model_spec=model_spec,
        eval_cfg=ev,
        judge_cfg=JudgeConfig(model="prov/judge", thinking="high", max_time="2m", max_cost=1.0),
        output_dir=out_dir,
        omp_bin=str(fake_omp),
        sandbox=NoopSandbox(),
    )
    assert cached_skipped
    assert cached.weighted_total == 70.0
    assert counter_file.read_text() == "2"


async def test_judge_candidate_skips_missing_verify_and_empty_html(tmp_path: Path):
    out_dir = tmp_path / "output"
    ev = _sample_eval()
    model_spec = ModelSpec(slug="m1", model="prov/m1")
    judge_cfg = JudgeConfig(model="prov/judge")

    res_missing, skipped_missing = await judge_candidate(
        model_spec=model_spec,
        eval_cfg=ev,
        judge_cfg=judge_cfg,
        output_dir=out_dir,
        omp_bin="nonexistent-omp",
    )
    assert skipped_missing
    assert res_missing.skipped
    assert res_missing.skip_reason == "verify.json missing"

    pair_dir = out_dir / model_spec.slug / ev.slug / ".fair-eval"
    pair_dir.mkdir(parents=True)
    (pair_dir / "verify.json").write_text(
        _sample_verify(passed=False, skipped=True, skip_reason="No HTML", found_html_count=0).model_dump_json(),
        encoding="utf-8",
    )
    res_empty, skipped_empty = await judge_candidate(
        model_spec=model_spec,
        eval_cfg=ev,
        judge_cfg=judge_cfg,
        output_dir=out_dir,
        omp_bin="nonexistent-omp",
    )
    assert not skipped_empty
    assert res_empty.skipped
    assert res_empty.weighted_total == 0.0
    assert (pair_dir / "judge.json").exists()


async def test_judge_candidate_records_error_after_two_failures_and_matrix(tmp_path: Path):
    out_dir = tmp_path / "output"
    ev = _sample_eval()
    m1 = ModelSpec(slug="m1", model="prov/m1")
    pair_dir = out_dir / m1.slug / ev.slug
    (pair_dir / ".fair-eval").mkdir(parents=True)
    (pair_dir / "index.html").write_text("<h1>Hi</h1>", encoding="utf-8")
    (pair_dir / ".fair-eval" / "verify.json").write_text(
        _sample_verify().model_dump_json(), encoding="utf-8"
    )

    bad_omp = tmp_path / "bad-omp"
    bad_omp.write_text("#!/usr/bin/env python3\nimport sys\nprint('not-json')\nsys.exit(1)\n", encoding="utf-8")
    bad_omp.chmod(bad_omp.stat().st_mode | stat.S_IEXEC)

    cfg = BenchmarkConfig(judge=JudgeConfig(model="prov/judge"), models=[m1])
    matrix = await judge_matrix(cfg, [m1], [ev], out_dir, omp_bin=str(bad_omp))
    assert len(matrix) == 1
    m_slug, e_slug, res, skipped = matrix[0]
    assert (m_slug, e_slug) == ("m1", "arcade-games")
    assert not skipped
    assert isinstance(res, JudgeResult)
    assert res.error is not None
    assert "exited with code 1" in res.error


def test_stage_blind_bundle_blocks_symlinks_and_redacts_error_paths(tmp_path: Path):
    import os

    pair_dir = tmp_path / "output" / "secret-claude-sonnet-high" / "arcade-games"
    shots = pair_dir / ".fair-eval" / "screenshots"
    shots.mkdir(parents=True)
    (pair_dir / "snake.html").write_text("<h1>Snake</h1>", encoding="utf-8")
    (pair_dir / ".fair-eval" / "run.json").write_text(
        json.dumps({"model_slug": "secret-claude-sonnet-high", "cost_usd": 0.42}),
        encoding="utf-8",
    )
    (shots / "snake-initial.png").write_bytes(b"fake-png-bytes")

    # Malicious symlinks targeting .fair-eval metadata and host files
    os.symlink(".fair-eval/run.json", pair_dir / "leak-run.json")
    os.symlink("/etc/passwd", pair_dir / "leak-passwd.txt")
    os.symlink(".fair-eval", pair_dir / "leak-dir")

    resolved_pair = str(pair_dir.resolve())
    verify_res = VerifyResult(
        profile="arcade_games",
        verified_at="2026-12-14T21:00:00+08:00",
        expected_html_count=1,
        found_html_count=1,
        keyword_matches={},
        passed=False,
        summary_errors=[
            f"Error in {pair_dir}/snake.html for secret-claude-sonnet-high",
        ],
        pages=[
            PageVerifyResult(
                path="snake.html",
                title="Snake",
                console_errors=[f"Console error at {resolved_pair}/app.js"],
                page_errors=[f"ReferenceError in secret-claude-sonnet-high at {pair_dir}/game.js"],
                failed_requests=[f"HTTP 404 {resolved_pair}/secret-claude-sonnet-high/missing.js"],
                blank_screen=False,
                dom_metrics={"canvas_count": 1},
                screenshots={"initial": ".fair-eval/screenshots/snake-initial.png"},
            )
        ],
    )

    refs_dir = tmp_path / "output" / "_references" / "arcade-games"
    staging = tmp_path / "staging"
    staging.mkdir()

    stage_blind_bundle(
        pair_dir=pair_dir,
        eval_cfg=_sample_eval(),
        verify_result=verify_res,
        references_dir=refs_dir,
        staging_dir=staging,
        candidate_id="Candidate-abcd1234",
    )

    assert (staging / "artifacts" / "snake.html").exists()
    assert not (staging / "artifacts" / "leak-run.json").exists()
    assert not (staging / "artifacts" / "leak-passwd.txt").exists()
    assert not (staging / "artifacts" / "leak-dir").exists()

    summary_text = (staging / "verify_summary.json").read_text(encoding="utf-8")
    assert "secret-claude-sonnet-high" not in summary_text
    assert str(pair_dir) not in summary_text
    assert resolved_pair not in summary_text

    summary_obj = json.loads(summary_text)
    assert len(summary_obj["summary_errors"]) == 1
    assert len(summary_obj["pages"][0]["console_errors"]) == 1
    assert len(summary_obj["pages"][0]["page_errors"]) == 1
    assert len(summary_obj["pages"][0]["failed_requests"]) == 1


async def test_judge_candidate_uses_shared_references_root_under_trial_dir(tmp_path: Path):
    out_root = tmp_path / "output"
    trial_dir = out_root / "001"
    ev = _sample_eval()
    model_spec = ModelSpec(slug="secret-trial-model", model="prov/secret-t", thinking="high")
    pair_dir = trial_dir / model_spec.slug / ev.slug
    shots = pair_dir / ".fair-eval" / "screenshots"
    shots.mkdir(parents=True)
    (pair_dir / "snake.html").write_text("<h1>Snake</h1>", encoding="utf-8")
    (shots / "snake-initial.png").write_bytes(b"PNG")
    (pair_dir / ".fair-eval" / "verify.json").write_text(
        _sample_verify(
            pages=[
                PageVerifyResult(
                    path="snake.html",
                    title="Snake",
                    console_errors=[f"Error in {pair_dir}/app.js"],
                    page_errors=[],
                    failed_requests=[],
                    blank_screen=False,
                    dom_metrics={"canvas_count": 1},
                    screenshots={"initial": ".fair-eval/screenshots/snake-initial.png"},
                )
            ]
        ).model_dump_json(),
        encoding="utf-8",
    )

    refs_dir = out_root / "_references" / ev.slug
    refs_dir.mkdir(parents=True)
    (refs_dir / "manual_notes.md").write_text("Shared reference note", encoding="utf-8")
    (refs_dir / "ref-shared-viewport.png").write_bytes(b"PNG-REF")

    fake_omp = tmp_path / "omp"
    fake_omp.write_text(
        """#!/usr/bin/env python3
import json, pathlib, sys
cwd = pathlib.Path(next(a.split("=", 1)[1] for a in sys.argv if a.startswith("--cwd=")))
prompt = sys.argv[-1]
assert "secret-trial-model" not in prompt
assert (cwd / "references" / "manual_notes.md").exists()
verify_text = (cwd / "verify_summary.json").read_text(encoding="utf-8")
assert "secret-trial-model" not in verify_text
assert str(cwd) not in verify_text
cid = "Candidate-" + prompt.split("Candidate-")[1].split()[0].strip(".,:")
out = {
    "candidate_id": cid,
    "scores": [
        {"criterion_id": "comp", "score": 8.0, "evidence": "ok"},
        {"criterion_id": "fun", "score": 9.0, "evidence": "great"},
    ],
    "strengths": ["clean"],
    "weaknesses": [],
    "overall_comment": "solid",
}
print(json.dumps({"type": "yield", "data": out, "cost_usd": 0.02}))
sys.exit(0)
""",
        encoding="utf-8",
    )
    fake_omp.chmod(fake_omp.stat().st_mode | stat.S_IEXEC)

    res, skipped = await judge_candidate(
        model_spec=model_spec,
        eval_cfg=ev,
        judge_cfg=JudgeConfig(model="prov/judge", thinking="high"),
        output_dir=trial_dir,
        omp_bin=str(fake_omp),
        references_root=out_root,
    )
    assert not skipped
    assert res.error is None
    assert res.weighted_total == 86.0
    assert (pair_dir / ".fair-eval" / "judge.json").exists()


async def test_judge_candidate_readonly_staging_and_output_blocked_under_seatbelt(tmp_path: Path):
    import sys

    out_root = tmp_path / "output"
    trial_dir = out_root / "001"
    ev = _sample_eval()
    model_spec = ModelSpec(slug="secret-model", model="prov/secret", thinking="high")
    pair_dir = trial_dir / model_spec.slug / ev.slug
    shots = pair_dir / ".fair-eval" / "screenshots"
    shots.mkdir(parents=True)
    (pair_dir / "snake.html").write_text("<h1>Snake</h1>", encoding="utf-8")
    (shots / "snake-initial.png").write_bytes(b"PNG")
    (pair_dir / ".fair-eval" / "run.json").write_text('{"model_slug": "secret-model"}', encoding="utf-8")
    (pair_dir / ".fair-eval" / "verify.json").write_text(
        _sample_verify().model_dump_json(), encoding="utf-8"
    )

    fake_omp = tmp_path / "omp"
    fake_omp.write_text(
        f"""#!/usr/bin/env python3
import json, pathlib, sys
cwd = pathlib.Path(next(a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--cwd=")))
sess = pathlib.Path(next(a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--session-dir=")))
sess.mkdir(parents=True, exist_ok=True)

# Judge must be able to read staging/verify_summary.json
assert (cwd / "verify_summary.json").exists()

# Under Seatbelt on macOS, writing into staging/ and reading output/ must fail
if sys.platform == "darwin":
    try:
        (cwd / "tamper.txt").write_text("bad", encoding="utf-8")
        raise AssertionError("staging should be read-only")
    except PermissionError:
        pass
    try:
        pathlib.Path({str(pair_dir / ".fair-eval" / "run.json")!r}).read_text(encoding="utf-8")
        raise AssertionError("output/ should be unreadable")
    except PermissionError:
        pass

prompt = sys.argv[-1]
cid = "Candidate-" + prompt.split("Candidate-")[1].split()[0].strip(".,:")
out = {{
    "candidate_id": cid,
    "scores": [
        {{"criterion_id": "comp", "score": 9.0, "evidence": "ok"}},
        {{"criterion_id": "fun", "score": 8.0, "evidence": "ok"}},
    ],
    "strengths": ["solid"],
    "weaknesses": [],
    "overall_comment": "good",
}}
print(json.dumps({{"type": "yield", "data": out, "cost_usd": 0.01}}))
sys.exit(0)
""",
        encoding="utf-8",
    )
    fake_omp.chmod(fake_omp.stat().st_mode | stat.S_IEXEC)

    res, skipped = await judge_candidate(
        model_spec=model_spec,
        eval_cfg=ev,
        judge_cfg=JudgeConfig(model="prov/judge", thinking="high"),
        output_dir=trial_dir,
        omp_bin=str(fake_omp),
        references_root=out_root,
    )
    assert not skipped
    assert res.error is None
    assert res.weighted_total == 84.0
    if sys.platform == "darwin":
        assert res.sandbox_backend == "seatbelt"


async def test_judge_candidate_fail_closed_on_sandbox_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    out_dir = tmp_path / "output"
    ev = _sample_eval()
    m1 = ModelSpec(slug="m1", model="prov/m1")
    pair_dir = out_dir / m1.slug / ev.slug
    (pair_dir / ".fair-eval").mkdir(parents=True)
    (pair_dir / "snake.html").write_text("<h1>Hi</h1>", encoding="utf-8")
    (pair_dir / ".fair-eval" / "verify.json").write_text(
        _sample_verify().model_dump_json(), encoding="utf-8"
    )

    monkeypatch.setattr("fair_eval.sandbox.sys.platform", "linux")
    with pytest.raises(SandboxUnavailableError):
        await judge_candidate(
            model_spec=m1,
            eval_cfg=ev,
            judge_cfg=JudgeConfig(model="prov/judge"),
            output_dir=out_dir,
            sandbox_cfg=SandboxConfig(mode="auto"),
        )
