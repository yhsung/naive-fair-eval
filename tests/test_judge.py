import asyncio
import json
import os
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
    AggregatedCriterionScore,
    CriterionScore,
    JudgeResult,
    SingleJudgeResult,
    aggregate_judge_results,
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


def test_aggregate_judge_results_three_judges_single_judge_and_partial_failure():
    ev = _sample_eval()
    r1 = SingleJudgeResult(
        judge_slug="ja",
        judge_model="prov/ja",
        judge_thinking="high",
        candidate_id="Candidate-1",
        judged_at="2026-12-15T10:00:00+08:00",
        judge_cost_usd=0.02,
        scores=[
            CriterionScore(criterion_id="comp", weight=40, score=7.0, evidence="e1c"),
            CriterionScore(criterion_id="fun", weight=60, score=7.0, evidence="e1f"),
        ],
        weighted_total=70.0,
        strengths=["s1"],
        weaknesses=["w1"],
        overall_comment="c1",
        sandbox_backend="seatbelt",
    )
    r2 = SingleJudgeResult(
        judge_slug="jb",
        judge_model="prov/jb",
        judge_thinking="medium",
        candidate_id="Candidate-2",
        judged_at="2026-12-15T10:00:01+08:00",
        judge_cost_usd=0.03,
        scores=[
            CriterionScore(criterion_id="comp", weight=40, score=8.0, evidence="e2c"),
            CriterionScore(criterion_id="fun", weight=60, score=8.0, evidence="e2f"),
        ],
        weighted_total=80.0,
        strengths=["s2"],
        weaknesses=["w2"],
        overall_comment="c2",
        sandbox_backend="seatbelt",
    )
    r3 = SingleJudgeResult(
        judge_slug="jc",
        judge_model="prov/jc",
        judge_thinking="high",
        candidate_id="Candidate-3",
        judged_at="2026-12-15T10:00:02+08:00",
        judge_cost_usd=0.04,
        scores=[
            CriterionScore(criterion_id="comp", weight=40, score=9.0, evidence="e3c"),
            CriterionScore(criterion_id="fun", weight=60, score=9.0, evidence="e3f"),
        ],
        weighted_total=90.0,
        strengths=["s3"],
        weaknesses=["w3"],
        overall_comment="c3",
        sandbox_backend="seatbelt",
    )

    agg3 = aggregate_judge_results([r1, r2, r3], ev.rubric)
    assert agg3.schema_version == 2
    assert agg3.judge_count == 3
    assert agg3.error is None
    assert agg3.weighted_total == 80.0
    assert agg3.score_std == 8.16
    assert agg3.score_spread == 20.0
    assert agg3.judge_cost_usd == pytest.approx(0.09)
    assert agg3.overall_comment == ""
    assert agg3.strengths == []
    assert agg3.weaknesses == []
    assert [s.criterion_id for s in agg3.scores] == ["comp", "fun"]
    assert isinstance(agg3.scores[0], AggregatedCriterionScore)
    assert agg3.scores[0].score == 8.0
    assert agg3.scores[0].score_std == 0.82
    assert agg3.scores[0].score_spread == 2.0
    assert agg3.scores[0].evidence == ""
    assert agg3.sandbox_backend == "seatbelt"

    # Single judge preserves evidence and text summary
    agg1 = aggregate_judge_results([r1], ev.rubric)
    assert agg1.judge_count == 1
    assert agg1.weighted_total == 70.0
    assert agg1.score_std == 0.0
    assert agg1.score_spread == 0.0
    assert agg1.overall_comment == "c1"
    assert agg1.strengths == ["s1"]
    assert agg1.weaknesses == ["w1"]
    assert agg1.scores[0].evidence == "e1c"

    # Strict all-or-nothing on partial failure
    r3_fail = r3.model_copy(
        update={
            "scores": [],
            "weighted_total": None,
            "error": "Judge timed out",
        }
    )
    agg_fail = aggregate_judge_results([r1, r2, r3_fail], ev.rubric)
    assert agg_fail.weighted_total is None
    assert agg_fail.score_std is None
    assert agg_fail.score_spread is None
    assert agg_fail.scores == []
    assert agg_fail.error is not None
    assert "1/3 judge(s) failed" in agg_fail.error
    assert "jc: Judge timed out" in agg_fail.error
    assert "2/3 succeeded" in agg_fail.overall_comment
    assert len(agg_fail.judges) == 3
    assert agg_fail.judge_cost_usd == pytest.approx(0.09)


async def test_judge_candidate_three_judges_partial_failure_resume_and_auto_invalidation(
    tmp_path: Path,
):
    out_dir = tmp_path / "output"
    ev = _sample_eval()
    model_spec = ModelSpec(slug="m1", model="prov/m1", thinking="high")
    pair_dir = out_dir / model_spec.slug / ev.slug
    shots = pair_dir / ".fair-eval" / "screenshots"
    shots.mkdir(parents=True)
    (pair_dir / "snake.html").write_text("<h1>Snake</h1>", encoding="utf-8")
    (shots / "snake-initial.png").write_bytes(b"PNG")
    (pair_dir / ".fair-eval" / "verify.json").write_text(
        _sample_verify().model_dump_json(), encoding="utf-8"
    )

    calls_file = tmp_path / "calls.jsonl"
    mode_file = tmp_path / "mode.txt"
    mode_file.write_text("fail_jb", encoding="utf-8")

    fake_omp = tmp_path / "omp"
    fake_omp.write_text(
        f"""#!/usr/bin/env python3
import json, pathlib, sys
args = sys.argv[1:]
model = next(a.split("=", 1)[1] for a in args if a.startswith("--model="))
thinking = next((a.split("=", 1)[1] for a in args if a.startswith("--thinking=")), None)
with open({str(calls_file)!r}, "a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"model": model, "thinking": thinking}}) + "\\n")

mode = pathlib.Path({str(mode_file)!r}).read_text(encoding="utf-8").strip()
if model == "prov/jb" and mode == "fail_jb":
    sys.stderr.write("temporary provider error")
    sys.exit(1)

prompt = args[-1]
cid = "Candidate-" + prompt.split("Candidate-")[1].split()[0].strip(".,:")
score_map = {{"prov/ja": 7.0, "prov/jb": 8.0, "prov/jc": 9.0, "prov/jd": 10.0}}
val = score_map[model]
out = {{
    "candidate_id": cid,
    "scores": [
        {{"criterion_id": "comp", "score": val, "evidence": f"from {{model}}"}},
        {{"criterion_id": "fun", "score": val, "evidence": f"from {{model}}"}},
    ],
    "strengths": [model],
    "weaknesses": [],
    "overall_comment": f"comment {{model}}",
}}
print(json.dumps({{"type": "yield", "data": out, "cost_usd": 0.01}}))
sys.exit(0)
""",
        encoding="utf-8",
    )
    fake_omp.chmod(fake_omp.stat().st_mode | stat.S_IEXEC)

    judges_v1 = [
        JudgeConfig(slug="ja", model="prov/ja", thinking="high"),
        JudgeConfig(slug="jb", model="prov/jb", thinking="medium"),
        JudgeConfig(slug="jc", model="prov/jc", thinking="high"),
    ]

    # Run 1: jb fails twice -> ja & jc cached, aggregated weighted_total is None
    res1, skipped1 = await judge_candidate(
        model_spec=model_spec,
        eval_cfg=ev,
        judge_cfg=judges_v1,
        output_dir=out_dir,
        omp_bin=str(fake_omp),
        sandbox=NoopSandbox(),
    )
    assert not skipped1
    assert res1.weighted_total is None
    assert res1.error is not None and "1/3 judge(s) failed" in res1.error
    assert (pair_dir / ".fair-eval" / "judges" / "ja.json").exists()
    assert (pair_dir / ".fair-eval" / "judges" / "jb.json").exists()
    assert (pair_dir / ".fair-eval" / "judges" / "jc.json").exists()

    # Run 2: jb fixed -> ONLY jb runs (1 call), ja & jc hit cache, aggregated total = 80.0
    calls_file.unlink()
    mode_file.write_text("ok", encoding="utf-8")
    res2, skipped2 = await judge_candidate(
        model_spec=model_spec,
        eval_cfg=ev,
        judge_cfg=judges_v1,
        output_dir=out_dir,
        omp_bin=str(fake_omp),
        sandbox=NoopSandbox(),
    )
    assert not skipped2
    assert res2.error is None
    assert res2.weighted_total == 80.0
    assert res2.score_std == 8.16
    assert res2.score_spread == 20.0
    calls2 = [json.loads(line) for line in calls_file.read_text(encoding="utf-8").splitlines()]
    assert calls2 == [{"model": "prov/jb", "thinking": "medium"}]

    # Run 3: unchanged config -> full cache hit (0 calls)
    calls_file.unlink()
    res3, skipped3 = await judge_candidate(
        model_spec=model_spec,
        eval_cfg=ev,
        judge_cfg=judges_v1,
        output_dir=out_dir,
        omp_bin=str(fake_omp),
        sandbox=NoopSandbox(),
    )
    assert skipped3
    assert res3.weighted_total == 80.0
    assert not calls_file.exists()

    # Run 4: change jb thinking only -> ONLY jb re-runs
    judges_v2 = [
        JudgeConfig(slug="ja", model="prov/ja", thinking="high"),
        JudgeConfig(slug="jb", model="prov/jb", thinking="high"),
        JudgeConfig(slug="jc", model="prov/jc", thinking="high"),
    ]
    res4, skipped4 = await judge_candidate(
        model_spec=model_spec,
        eval_cfg=ev,
        judge_cfg=judges_v2,
        output_dir=out_dir,
        omp_bin=str(fake_omp),
        sandbox=NoopSandbox(),
    )
    assert not skipped4
    assert res4.weighted_total == 80.0
    calls4 = [json.loads(line) for line in calls_file.read_text(encoding="utf-8").splitlines()]
    assert calls4 == [{"model": "prov/jb", "thinking": "high"}]

    # Run 5: remove jb from panel -> rebuilds judge.json from ja & jc caches with 0 omp calls
    calls_file.unlink()
    judges_v3 = [
        JudgeConfig(slug="ja", model="prov/ja", thinking="high"),
        JudgeConfig(slug="jc", model="prov/jc", thinking="high"),
    ]
    res5, skipped5 = await judge_candidate(
        model_spec=model_spec,
        eval_cfg=ev,
        judge_cfg=judges_v3,
        output_dir=out_dir,
        omp_bin=str(fake_omp),
        sandbox=NoopSandbox(),
    )
    assert not skipped5
    assert res5.judge_count == 2
    assert res5.weighted_total == 80.0  # (70 + 90) / 2
    assert res5.score_std == 10.0
    assert not calls_file.exists()


async def test_judge_candidate_legacy_v1_cache_compatibility(tmp_path: Path):
    out_dir = tmp_path / "output"
    ev = _sample_eval()
    model_spec = ModelSpec(slug="m1", model="prov/m1")
    meta_dir = out_dir / model_spec.slug / ev.slug / ".fair-eval"
    meta_dir.mkdir(parents=True)
    (out_dir / model_spec.slug / ev.slug / "index.html").write_text("<h1>Hi</h1>", encoding="utf-8")
    (meta_dir / "verify.json").write_text(_sample_verify().model_dump_json(), encoding="utf-8")
    (meta_dir / "judge.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "judge_model": "prov/judge",
                "judge_thinking": "high",
                "candidate_id": "Candidate-old1",
                "judged_at": "2026-12-14T21:05:00+08:00",
                "judge_cost_usd": 0.05,
                "skipped": False,
                "skip_reason": None,
                "scores": [
                    {"criterion_id": "comp", "weight": 40, "score": 8.0, "evidence": "good"},
                    {"criterion_id": "fun", "weight": 60, "score": 9.0, "evidence": "great"},
                ],
                "weighted_total": 86.0,
                "strengths": ["clean"],
                "weaknesses": [],
                "overall_comment": "v1 comment",
                "error": None,
                "sandbox_backend": "seatbelt",
            }
        ),
        encoding="utf-8",
    )

    # Matching single judge hits legacy v1 cache without invoking omp or overwriting judge.json
    res, skipped = await judge_candidate(
        model_spec=model_spec,
        eval_cfg=ev,
        judge_cfg=JudgeConfig(model="prov/judge", thinking="high"),
        output_dir=out_dir,
        omp_bin="nonexistent-omp",
        sandbox=NoopSandbox(),
    )
    assert skipped
    assert res.weighted_total == 86.0
    assert res.judge_count == 1
    assert res.overall_comment == "v1 comment"
    assert json.loads((meta_dir / "judge.json").read_text(encoding="utf-8"))["schema_version"] == 1


def test_aggregate_judge_results_edge_cases():
    ev = _sample_eval()
    with pytest.raises(ValueError, match="empty"):
        aggregate_judge_results([], ev.rubric)

    incomplete = SingleJudgeResult(
        judge_slug="ja",
        judge_model="prov/ja",
        judge_thinking="high",
        candidate_id="Candidate-1",
        judged_at="2026-12-15T10:00:00+08:00",
        judge_cost_usd=None,
        scores=[CriterionScore(criterion_id="comp", weight=40, score=7.0, evidence="e1c")],
        weighted_total=70.0,
        strengths=["s1"],
        weaknesses=[],
        overall_comment="c1",
    )
    with pytest.raises(ValueError, match="missing rubric criteria"):
        aggregate_judge_results([incomplete], ev.rubric)

    r1 = SingleJudgeResult(
        judge_slug="ja",
        judge_model="prov/ja",
        judge_thinking="high",
        candidate_id="Candidate-1",
        judged_at="2026-12-15T10:00:00+08:00",
        judge_cost_usd=None,
        scores=[
            CriterionScore(criterion_id="comp", weight=40, score=7.0, evidence="e1c"),
            CriterionScore(criterion_id="fun", weight=60, score=7.0, evidence="e1f"),
        ],
        weighted_total=70.0,
        strengths=["s1"],
        weaknesses=[],
        overall_comment="c1",
    )
    r2 = r1.model_copy(update={"judge_slug": "jb", "judge_model": "prov/jb", "weighted_total": 80.0})
    agg = aggregate_judge_results([r1, r2], ev.rubric)
    assert agg.judge_cost_usd is None
    assert agg.weighted_total == 75.0


async def test_judge_candidate_semaphore_serializes_concurrent_judges(tmp_path: Path):
    out_dir = tmp_path / "output"
    ev = _sample_eval()
    model_spec = ModelSpec(slug="m1", model="prov/m1", thinking="high")
    pair_dir = out_dir / model_spec.slug / ev.slug
    shots = pair_dir / ".fair-eval" / "screenshots"
    shots.mkdir(parents=True)
    (pair_dir / "snake.html").write_text("<h1>Snake</h1>", encoding="utf-8")
    (shots / "snake-initial.png").write_bytes(b"PNG")
    (pair_dir / ".fair-eval" / "verify.json").write_text(
        _sample_verify().model_dump_json(), encoding="utf-8"
    )

    active_dir = tmp_path / "active"
    active_dir.mkdir()
    lock_file = tmp_path / "peak.lock"
    peak_file = tmp_path / "peak.txt"
    peak_file.write_text("0", encoding="utf-8")

    fake_omp = tmp_path / "omp"
    fake_omp.write_text(
        f"""#!/usr/bin/env python3
import fcntl, json, os, pathlib, sys, time
active_dir = pathlib.Path({str(active_dir)!r})
lock_path = pathlib.Path({str(lock_file)!r})
peak_path = pathlib.Path({str(peak_file)!r})
marker = active_dir / str(os.getpid())
marker.write_text("1", encoding="utf-8")
try:
    with open(lock_path, "a+", encoding="utf-8") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        cur = len(list(active_dir.iterdir()))
        prev = int(peak_path.read_text(encoding="utf-8"))
        if cur > prev:
            peak_path.write_text(str(cur), encoding="utf-8")
        fcntl.flock(lf, fcntl.LOCK_UN)
    time.sleep(0.05)
finally:
    marker.unlink(missing_ok=True)

args = sys.argv[1:]
model = next(a.split("=", 1)[1] for a in args if a.startswith("--model="))
prompt = args[-1]
cid = "Candidate-" + prompt.split("Candidate-")[1].split()[0].strip(".,:")
score_map = {{"prov/ja": 7.0, "prov/jb": 8.0, "prov/jc": 9.0}}
val = score_map[model]
out = {{
    "candidate_id": cid,
    "scores": [
        {{"criterion_id": "comp", "score": val, "evidence": "ok"}},
        {{"criterion_id": "fun", "score": val, "evidence": "ok"}},
    ],
    "strengths": [],
    "weaknesses": [],
    "overall_comment": "ok",
}}
print(json.dumps({{"type": "yield", "data": out, "cost_usd": 0.01}}))
sys.exit(0)
""",
        encoding="utf-8",
    )
    fake_omp.chmod(fake_omp.stat().st_mode | stat.S_IEXEC)

    judges = [
        JudgeConfig(slug="ja", model="prov/ja", thinking="high"),
        JudgeConfig(slug="jb", model="prov/jb", thinking="high"),
        JudgeConfig(slug="jc", model="prov/jc", thinking="high"),
    ]
    res, skipped = await judge_candidate(
        model_spec=model_spec,
        eval_cfg=ev,
        judge_cfg=judges,
        output_dir=out_dir,
        omp_bin=str(fake_omp),
        semaphore=asyncio.Semaphore(1),
        sandbox=NoopSandbox(),
    )
    assert not skipped
    assert res.error is None
    assert res.weighted_total == 80.0
    assert int(peak_file.read_text(encoding="utf-8")) == 1


async def test_judge_candidate_invalidation_by_verify_mtime_model_change_and_rubric_drift(
    tmp_path: Path,
):
    out_dir = tmp_path / "output"
    ev = _sample_eval()
    model_spec = ModelSpec(slug="m1", model="prov/m1", thinking="high")
    pair_dir = out_dir / model_spec.slug / ev.slug
    meta_dir = pair_dir / ".fair-eval"
    shots = meta_dir / "screenshots"
    shots.mkdir(parents=True)
    (pair_dir / "snake.html").write_text("<h1>Snake</h1>", encoding="utf-8")
    (shots / "snake-initial.png").write_bytes(b"PNG")
    verify_json = meta_dir / "verify.json"
    verify_json.write_text(_sample_verify().model_dump_json(), encoding="utf-8")

    calls_file = tmp_path / "calls.jsonl"
    rubric_mode_file = tmp_path / "rubric_mode.txt"
    rubric_mode_file.write_text("base", encoding="utf-8")

    fake_omp = tmp_path / "omp"
    fake_omp.write_text(
        f"""#!/usr/bin/env python3
import json, pathlib, sys
args = sys.argv[1:]
model = next(a.split("=", 1)[1] for a in args if a.startswith("--model="))
with open({str(calls_file)!r}, "a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"model": model}}) + "\\n")

prompt = args[-1]
cid = "Candidate-" + prompt.split("Candidate-")[1].split()[0].strip(".,:")
score_map = {{"prov/ja": 7.0, "prov/jb": 8.0, "prov/jc": 9.0, "prov/jd": 10.0}}
val = score_map[model]
rubric_mode = pathlib.Path({str(rubric_mode_file)!r}).read_text(encoding="utf-8").strip()
if rubric_mode == "drifted":
    scores = [
        {{"criterion_id": "comp", "score": val, "evidence": "ok"}},
        {{"criterion_id": "clarity", "score": val, "evidence": "ok"}},
        {{"criterion_id": "polish", "score": val, "evidence": "ok"}},
    ]
else:
    scores = [
        {{"criterion_id": "comp", "score": val, "evidence": "ok"}},
        {{"criterion_id": "fun", "score": val, "evidence": "ok"}},
    ]
out = {{
    "candidate_id": cid,
    "scores": scores,
    "strengths": [],
    "weaknesses": [],
    "overall_comment": "ok",
}}
print(json.dumps({{"type": "yield", "data": out, "cost_usd": 0.01}}))
sys.exit(0)
""",
        encoding="utf-8",
    )
    fake_omp.chmod(fake_omp.stat().st_mode | stat.S_IEXEC)

    judges_v1 = [
        JudgeConfig(slug="ja", model="prov/ja", thinking="high"),
        JudgeConfig(slug="jb", model="prov/jb", thinking="medium"),
        JudgeConfig(slug="jc", model="prov/jc", thinking="high"),
    ]
    res1, skipped1 = await judge_candidate(
        model_spec=model_spec,
        eval_cfg=ev,
        judge_cfg=judges_v1,
        output_dir=out_dir,
        omp_bin=str(fake_omp),
        sandbox=NoopSandbox(),
    )
    assert not skipped1
    assert res1.weighted_total == 80.0
    assert len(calls_file.read_text(encoding="utf-8").splitlines()) == 3

    # 1) Change judge_model on same slug 'jb' -> invalidates ONLY jb
    calls_file.unlink()
    judges_model_swap = [
        JudgeConfig(slug="ja", model="prov/ja", thinking="high"),
        JudgeConfig(slug="jb", model="prov/jd", thinking="medium"),
        JudgeConfig(slug="jc", model="prov/jc", thinking="high"),
    ]
    res2, skipped2 = await judge_candidate(
        model_spec=model_spec,
        eval_cfg=ev,
        judge_cfg=judges_model_swap,
        output_dir=out_dir,
        omp_bin=str(fake_omp),
        sandbox=NoopSandbox(),
    )
    assert not skipped2
    assert res2.weighted_total == 86.67
    calls2 = [json.loads(line) for line in calls_file.read_text(encoding="utf-8").splitlines()]
    assert calls2 == [{"model": "prov/jd"}]

    # 2) Bump verify.json mtime newer than per-judge caches -> invalidates all per-judge caches
    calls_file.unlink()
    verify_mtime = verify_json.stat().st_mtime
    for p in [*((meta_dir / "judges").glob("*.json")), meta_dir / "judge.json"]:
        os.utime(p, (verify_mtime - 5.0, verify_mtime - 5.0))
    os.utime(verify_json, (verify_mtime, verify_mtime))
    res3, skipped3 = await judge_candidate(
        model_spec=model_spec,
        eval_cfg=ev,
        judge_cfg=judges_model_swap,
        output_dir=out_dir,
        omp_bin=str(fake_omp),
        sandbox=NoopSandbox(),
    )
    assert not skipped3
    assert res3.weighted_total == 86.67
    assert len(calls_file.read_text(encoding="utf-8").splitlines()) == 3

    # 3) Independently update per-judge cache file -> triggers re-aggregation without omp calls
    calls_file.unlink()
    ja_path = meta_dir / "judges" / "ja.json"
    ja_cached = SingleJudgeResult.model_validate_json(ja_path.read_text(encoding="utf-8"))
    ja_updated = ja_cached.model_copy(update={"weighted_total": 100.0})
    ja_path.write_text(ja_updated.model_dump_json(), encoding="utf-8")
    res4, skipped4 = await judge_candidate(
        model_spec=model_spec,
        eval_cfg=ev,
        judge_cfg=judges_model_swap,
        output_dir=out_dir,
        omp_bin=str(fake_omp),
        sandbox=NoopSandbox(),
    )
    assert not skipped4
    assert res4.weighted_total == 96.67  # (100 + 100 + 90) / 3
    assert not calls_file.exists()

    # 4) Rubric drift (renamed + added criteria) -> invalidates cached single-judge files
    rubric_mode_file.write_text("drifted", encoding="utf-8")
    drifted_ev = ev.model_copy(
        update={
            "rubric": [
                RubricItem(id="comp", name="Comp", weight=40, description="Complete"),
                RubricItem(id="clarity", name="Clarity", weight=40, description="Clear"),
                RubricItem(id="polish", name="Polish", weight=20, description="Polished"),
            ]
        }
    )
    res5, skipped5 = await judge_candidate(
        model_spec=model_spec,
        eval_cfg=drifted_ev,
        judge_cfg=judges_model_swap,
        output_dir=out_dir,
        omp_bin=str(fake_omp),
        sandbox=NoopSandbox(),
    )
    assert not skipped5
    assert res5.error is None
    assert [s.criterion_id for s in res5.scores] == ["comp", "clarity", "polish"]
    assert len(calls_file.read_text(encoding="utf-8").splitlines()) == 3


async def test_judge_candidate_skipped_idempotency_v2_and_legacy_v1(tmp_path: Path):
    out_dir = tmp_path / "output"
    ev = _sample_eval()
    model_spec = ModelSpec(slug="m1", model="prov/m1")
    meta_dir = out_dir / model_spec.slug / ev.slug / ".fair-eval"
    meta_dir.mkdir(parents=True)
    verify_json = meta_dir / "verify.json"
    verify_json.write_text(
        _sample_verify(passed=False, skipped=True, skip_reason="No HTML", found_html_count=0)
        .model_dump_json(),
        encoding="utf-8",
    )

    judges = [
        JudgeConfig(slug="ja", model="prov/ja"),
        JudgeConfig(slug="jb", model="prov/jb"),
    ]
    res1, skipped1 = await judge_candidate(
        model_spec=model_spec,
        eval_cfg=ev,
        judge_cfg=judges,
        output_dir=out_dir,
        omp_bin="nonexistent-omp",
    )
    assert not skipped1
    assert res1.skipped
    assert res1.judge_count == 2
    assert res1.weighted_total == 0.0

    judge_json = meta_dir / "judge.json"
    orig_stat = judge_json.stat()
    orig_bytes = judge_json.read_bytes()

    # Second non-forced call hits v2 skipped cache without rewriting judge.json
    res2, skipped2 = await judge_candidate(
        model_spec=model_spec,
        eval_cfg=ev,
        judge_cfg=judges,
        output_dir=out_dir,
        omp_bin="nonexistent-omp",
    )
    assert skipped2
    assert res2 == res1
    assert judge_json.stat().st_ino == orig_stat.st_ino
    assert judge_json.read_bytes() == orig_bytes

    # force=True rewrites skipped judge.json
    res3, skipped3 = await judge_candidate(
        model_spec=model_spec,
        eval_cfg=ev,
        judge_cfg=judges,
        output_dir=out_dir,
        omp_bin="nonexistent-omp",
        force=True,
    )
    assert not skipped3
    assert res3.skipped

    # Changing judge panel size invalidates skipped v2 cache
    res4, skipped4 = await judge_candidate(
        model_spec=model_spec,
        eval_cfg=ev,
        judge_cfg=[*judges, JudgeConfig(slug="jc", model="prov/jc")],
        output_dir=out_dir,
        omp_bin="nonexistent-omp",
    )
    assert not skipped4
    assert res4.skipped
    assert res4.judge_count == 3

    # Legacy v1 skipped judge.json is wrapped without overwriting disk
    legacy_dir = out_dir / "m2" / ev.slug / ".fair-eval"
    legacy_dir.mkdir(parents=True)
    legacy_verify = legacy_dir / "verify.json"
    legacy_verify.write_text(
        _sample_verify(passed=False, skipped=True, skip_reason="No HTML", found_html_count=0)
        .model_dump_json(),
        encoding="utf-8",
    )
    legacy_judge = legacy_dir / "judge.json"
    legacy_judge.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "judge_model": "prov/judge",
                "judge_thinking": "high",
                "candidate_id": "Candidate-skip1",
                "judged_at": "2026-12-14T21:05:00+08:00",
                "judge_cost_usd": None,
                "skipped": True,
                "skip_reason": "No HTML",
                "scores": [],
                "weighted_total": 0.0,
                "strengths": [],
                "weaknesses": ["No HTML artifacts produced"],
                "overall_comment": "Candidate produced no verifiable HTML output.",
                "error": None,
                "sandbox_backend": None,
            }
        ),
        encoding="utf-8",
    )
    v1_stat = legacy_judge.stat()
    v1_bytes = legacy_judge.read_bytes()

    wrapped, v1_skipped = await judge_candidate(
        model_spec=ModelSpec(slug="m2", model="prov/m2"),
        eval_cfg=ev,
        judge_cfg=JudgeConfig(model="prov/judge", thinking="high"),
        output_dir=out_dir,
        omp_bin="nonexistent-omp",
    )
    assert v1_skipped
    assert wrapped.schema_version == 2
    assert wrapped.skipped is True
    assert wrapped.judge_count == 1
    assert wrapped.weighted_total == 0.0
    assert wrapped.skip_reason == "No HTML"
    assert legacy_judge.stat().st_ino == v1_stat.st_ino
    assert legacy_judge.read_bytes() == v1_bytes
    assert json.loads(legacy_judge.read_text(encoding="utf-8"))["schema_version"] == 1


async def test_judge_matrix_respects_semaphore_concurrency_and_order(tmp_path: Path):
    from fair_eval.config import DefaultsConfig

    out_dir = tmp_path / "output"
    ev = _sample_eval()
    models = [
        ModelSpec(slug="m1", model="prov/m1"),
        ModelSpec(slug="m2", model="prov/m2"),
    ]
    for m in models:
        pair_dir = out_dir / m.slug / ev.slug
        shots = pair_dir / ".fair-eval" / "screenshots"
        shots.mkdir(parents=True)
        (pair_dir / "snake.html").write_text("<h1>Snake</h1>", encoding="utf-8")
        (shots / "snake-initial.png").write_bytes(b"PNG")
        (pair_dir / ".fair-eval" / "verify.json").write_text(
            _sample_verify().model_dump_json(), encoding="utf-8"
        )

    active_file = tmp_path / "active.txt"
    peak_file = tmp_path / "peak.txt"
    lock_file = tmp_path / "lock.txt"
    active_file.write_text("0", encoding="utf-8")
    peak_file.write_text("0", encoding="utf-8")

    fake_omp = tmp_path / "omp"
    fake_omp.write_text(
        f"""#!/usr/bin/env python3
import fcntl, json, pathlib, sys, time
lock_p = pathlib.Path({str(lock_file)!r})
active_p = pathlib.Path({str(active_file)!r})
peak_p = pathlib.Path({str(peak_file)!r})
with open(lock_p, "w") as lf:
    fcntl.flock(lf, fcntl.LOCK_EX)
    cur = int(active_p.read_text()) + 1
    active_p.write_text(str(cur))
    peak = max(int(peak_p.read_text()), cur)
    peak_p.write_text(str(peak))
time.sleep(0.12)
with open(lock_p, "w") as lf:
    fcntl.flock(lf, fcntl.LOCK_EX)
    cur = int(active_p.read_text()) - 1
    active_p.write_text(str(cur))

prompt = sys.argv[-1]
cid = "Candidate-" + prompt.split("Candidate-")[1].split()[0].strip(".,:")
model = next(a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--model="))
val = 8.0 if model == "prov/ja" else 9.0
out = {{
    "candidate_id": cid,
    "scores": [
        {{"criterion_id": "comp", "score": val, "evidence": "ok"}},
        {{"criterion_id": "fun", "score": val, "evidence": "ok"}},
    ],
    "strengths": ["ok"],
    "weaknesses": [],
    "overall_comment": "ok",
}}
print(json.dumps({{"type": "yield", "data": out, "cost_usd": 0.01}}))
sys.exit(0)
""",
        encoding="utf-8",
    )
    fake_omp.chmod(fake_omp.stat().st_mode | stat.S_IEXEC)

    cfg = BenchmarkConfig(
        defaults=DefaultsConfig(concurrency=1, judge_concurrency=2),
        judges=[
            JudgeConfig(slug="ja", model="prov/ja"),
            JudgeConfig(slug="jb", model="prov/jb"),
            JudgeConfig(slug="jc", model="prov/jc"),
        ],
        models=models,
    )
    # Override concurrency=3 over defaults.judge_concurrency=2 -> 2 models * 3 judges = 6 jobs, peak <= 3 and >= 2
    res = await judge_matrix(
        cfg,
        models,
        [ev],
        out_dir,
        omp_bin=str(fake_omp),
        concurrency=3,
        sandbox=NoopSandbox(),
    )
    assert [(m, e) for m, e, _, _ in res] == [("m1", "arcade-games"), ("m2", "arcade-games")]
    assert all(r.weighted_total == pytest.approx(86.67) and not sk for _, _, r, sk in res)
    peak = int(peak_file.read_text())
    assert 2 <= peak <= 3
