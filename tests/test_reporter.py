import json
from pathlib import Path

from fair_eval.config import BenchmarkConfig, EvalConfig, JudgeConfig, ModelSpec, RubricItem
from fair_eval.reporter import generate_reports


def _seed_pair(
    output_dir: Path,
    model_slug: str,
    eval_slug: str,
    score: float | None,
    cost: float | None,
    passed: bool,
    status: str = "ok",
    comment: str = "Good work",
) -> None:
    pair = output_dir / model_slug / eval_slug
    meta = pair / ".fair-eval"
    shots = meta / "screenshots"
    shots.mkdir(parents=True, exist_ok=True)
    (pair / "index.html").write_text("<h1>Demo</h1>", encoding="utf-8")
    (shots / "index-initial.png").write_bytes(b"PNG")

    (meta / "run.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "model_slug": model_slug,
                "model_id": "prov/mod",
                "thinking": "high",
                "eval_slug": eval_slug,
                "status": status,
                "exit_code": 0 if status == "ok" else 1,
                "started_at": "2026-12-14T21:00:00+08:00",
                "finished_at": "2026-12-14T21:01:00+08:00",
                "duration_sec": 42.5,
                "usage": {"total_tokens": 1000},
                "cost_usd": cost,
                "files_created": ["index.html"],
                "command_args": [],
                "error": None if status == "ok" else "boom",
            }
        ),
        encoding="utf-8",
    )
    (meta / "verify.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "profile": "generic",
                "verified_at": "2026-12-14T21:01:30+08:00",
                "expected_html_count": 1,
                "found_html_count": 1,
                "keyword_matches": {},
                "passed": passed,
                "summary_errors": [] if passed else ["<script>alert(1)</script>"],
                "pages": [
                    {
                        "path": "index.html",
                        "title": "Demo",
                        "console_errors": [],
                        "page_errors": [],
                        "failed_requests": [],
                        "blank_screen": False,
                        "dom_metrics": {},
                        "screenshots": {"initial": ".fair-eval/screenshots/index-initial.png"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    if score is not None:
        (meta / "judge.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "judge_model": "prov/judge",
                    "judge_thinking": "high",
                    "candidate_id": "Candidate-1",
                    "judged_at": "2026-12-14T21:02:00+08:00",
                    "judge_cost_usd": 0.02,
                    "scores": [
                        {
                            "criterion_id": "q",
                            "weight": 100,
                            "score": score / 10.0,
                            "evidence": "ev",
                        }
                    ],
                    "weighted_total": score,
                    "strengths": ["clean"],
                    "weaknesses": [],
                    "overall_comment": comment,
                }
            ),
            encoding="utf-8",
        )


def test_generate_reports_ranking_links_and_xss_escaping(tmp_path: Path):
    out_dir = tmp_path / "output"
    cfg = BenchmarkConfig(
        judge=JudgeConfig(model="prov/judge"),
        models=[
            ModelSpec(slug="m-alpha", model="prov/alpha", thinking="high"),
            ModelSpec(slug="m-beta", model="prov/beta", thinking="low"),
        ],
    )
    ev = EvalConfig(
        slug="arcade-games",
        title="Arcade",
        tools=["read", "write"],
        rubric=[RubricItem(id="q", name="Quality", weight=100, description="Q")],
        prompt="games",
    )
    _seed_pair(
        out_dir,
        "m-alpha",
        "arcade-games",
        score=88.0,
        cost=0.20,
        passed=True,
        comment="Nice <script>alert(9)</script>",
    )
    _seed_pair(
        out_dir,
        "m-beta",
        "arcade-games",
        score=65.0,
        cost=0.05,
        passed=False,
        status="error",
    )

    summary_p, md_p, html_p = generate_reports(cfg, [ev], out_dir)
    assert summary_p.exists() and md_p.exists() and html_p.exists()

    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    assert summary["leaderboard"][0]["model_slug"] == "m-alpha"

    md_text = md_p.read_text(encoding="utf-8")
    assert "m-alpha" in md_text and "m-beta" in md_text
    assert md_text.index("m-alpha") < md_text.index("m-beta")

    html_text = html_p.read_text(encoding="utf-8")
    assert "../m-alpha/arcade-games/index.html" in html_text
    assert "../m-alpha/arcade-games/.fair-eval/screenshots/index-initial.png" in html_text
    assert "<script>alert(1)</script>" not in html_text
    assert "<script>alert(9)</script>" not in html_text
    assert "&lt;script&gt;alert(9)&lt;/script&gt;" in html_text
    assert "http://" not in html_text
    assert "https://" not in html_text
    assert 'text-anchor="end"' in html_text
    assert 'x="711.0"' in html_text
    assert 'text-anchor="end" font-size="11" fill="#0f172a">m-alpha</text>' in html_text
    assert 'text-anchor="start" font-size="11" fill="#0f172a">m-beta</text>' in html_text


def test_generate_reports_missing_artifacts_subset_and_ties(tmp_path: Path):
    from fair_eval.config import DefaultsConfig

    out_dir = tmp_path / "output"
    cfg = BenchmarkConfig(
        defaults=DefaultsConfig(thinking="medium"),
        judge=JudgeConfig(model="prov/judge"),
        models=[
            ModelSpec(slug="m-missing", model="prov/missing"),
            ModelSpec(slug="m-zero-cost", model="prov/zero", thinking="low"),
            ModelSpec(slug="m-tie-fail", model="prov/tie", thinking="high"),
        ],
    )
    ev = EvalConfig(
        slug="data-chart",
        title="Chart <script>alert(2)</script>",
        tools=["read", "write"],
        rubric=[RubricItem(id="q", name="Quality", weight=100, description="Q")],
        prompt="charts",
    )

    # Corrupt json + missing judge for m-missing
    bad_meta = out_dir / "m-missing" / "data-chart" / ".fair-eval"
    bad_meta.mkdir(parents=True, exist_ok=True)
    (bad_meta / "run.json").write_text("{not-json", encoding="utf-8")

    # Zero cost + passed=True for m-zero-cost
    _seed_pair(out_dir, "m-zero-cost", "data-chart", score=80.0, cost=0.0, passed=True)
    # Same score=80.0 but passed=False for m-tie-fail
    _seed_pair(out_dir, "m-tie-fail", "data-chart", score=80.0, cost=0.10, passed=False)

    summary_p, md_p, html_p = generate_reports(cfg, [ev], out_dir)
    md_text = md_p.read_text(encoding="utf-8")
    assert "m-zero-cost" in md_text
    summary = json.loads(summary_p.read_text(encoding="utf-8"))

    # m-zero-cost beats m-tie-fail on verify_passed tie-breaker; m-missing (None) is last
    assert [r["model_slug"] for r in summary["leaderboard"]] == [
        "m-zero-cost",
        "m-tie-fail",
        "m-missing",
    ]
    assert summary["leaderboard"][0]["score_per_dollar"] is None
    assert summary["leaderboard"][2]["thinking"] == "medium"
    assert summary["by_eval"]["data-chart"][2]["run_status"] == "missing"

    html_text = html_p.read_text(encoding="utf-8")
    assert "<script>alert(2)</script>" not in html_text
    assert "&lt;script&gt;alert(2)&lt;/script&gt;" in html_text

    # Test models subset parameter
    sub_summary_p, _, _ = generate_reports(cfg, [ev], out_dir, models=[cfg.models[0]])
    sub_summary = json.loads(sub_summary_p.read_text(encoding="utf-8"))
    assert [r["model_slug"] for r in sub_summary["leaderboard"]] == ["m-missing"]


def test_generate_reports_surfaces_judge_error_and_omits_pass_badge(tmp_path: Path):
    out_dir = tmp_path / "output"
    cfg = BenchmarkConfig(
        judge=JudgeConfig(model="prov/judge"),
        models=[ModelSpec(slug="m-jerr", model="prov/jerr", thinking="high")],
    )
    ev = EvalConfig(
        slug="arcade-games",
        title="Arcade",
        tools=["read", "write"],
        rubric=[RubricItem(id="q", name="Quality", weight=100, description="Q")],
        prompt="games",
    )
    _seed_pair(out_dir, "m-jerr", "arcade-games", score=None, cost=0.12, passed=True, status="ok")
    judge_json = out_dir / "m-jerr" / "arcade-games" / ".fair-eval" / "judge.json"
    judge_json.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "judge_model": "prov/judge",
                "judge_thinking": "high",
                "candidate_id": "Candidate-err",
                "judged_at": "2026-12-14T21:02:00+08:00",
                "judge_cost_usd": 0.01,
                "scores": [],
                "weighted_total": None,
                "strengths": [],
                "weaknesses": [],
                "overall_comment": "Judge evaluation failed after retry.",
                "error": "Judge exited with code 1 <script>alert(7)</script>",
            }
        ),
        encoding="utf-8",
    )

    summary_p, md_p, html_p = generate_reports(cfg, [ev], out_dir)
    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    entry = summary["by_eval"]["arcade-games"][0]
    assert entry["judge_error"] == "Judge exited with code 1 <script>alert(7)</script>"

    md_text = md_p.read_text(encoding="utf-8")
    assert "## Failures & Anomalies" in md_text
    assert "m-jerr" in md_text.split("## Failures & Anomalies", 1)[1]
    assert "Judge exited with code 1" in md_text

    html_text = html_p.read_text(encoding="utf-8")
    assert '<span class="badge badge-ok">PASS</span>' not in html_text
    assert "JUDGE ERR" in html_text
    assert "Judge error:" in html_text
    assert "<script>alert(7)</script>" not in html_text
    assert "&lt;script&gt;alert(7)&lt;/script&gt;" in html_text


def test_generate_reports_inside_trial_dir_includes_trial_id(tmp_path: Path):
    trial_dir = tmp_path / "output" / "001"
    cfg = BenchmarkConfig(
        judge=JudgeConfig(model="prov/judge"),
        models=[ModelSpec(slug="m-alpha", model="prov/alpha", thinking="high")],
    )
    ev = EvalConfig(
        slug="arcade-games",
        title="Arcade",
        tools=["read", "write"],
        rubric=[RubricItem(id="q", name="Quality", weight=100, description="Q")],
        prompt="games",
    )
    _seed_pair(trial_dir, "m-alpha", "arcade-games", score=92.0, cost=0.10, passed=True)

    summary_p, md_p, html_p = generate_reports(cfg, [ev], trial_dir, trial_id="001")
    assert summary_p == trial_dir / "_reports" / "summary.json"
    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    assert summary["trial_id"] == "001"
    assert "- Trial: `001`" in md_p.read_text(encoding="utf-8")

    html_text = html_p.read_text(encoding="utf-8")
    assert "(Trial 001)" in html_text
    assert "Trial 001 · Generated at" in html_text
    assert "../m-alpha/arcade-games/index.html" in html_text
    assert "../m-alpha/arcade-games/.fair-eval/screenshots/index-initial.png" in html_text


def test_generate_reports_multi_judge_minimalist_and_summary_v2(tmp_path: Path):
    out_dir = tmp_path / "output"
    cfg = BenchmarkConfig(
        judges=[
            JudgeConfig(slug="ja", model="prov/ja", thinking="high"),
            JudgeConfig(slug="jb", model="prov/jb", thinking="medium"),
            JudgeConfig(slug="jc", model="prov/jc", thinking="high"),
        ],
        models=[
            ModelSpec(slug="m-alpha", model="prov/alpha", thinking="high"),
        ],
    )
    ev1 = EvalConfig(
        slug="eval-one",
        title="Eval One",
        tools=["read"],
        rubric=[RubricItem(id="q", name="Quality", weight=100, description="Q")],
        prompt="p1",
    )
    ev2 = EvalConfig(
        slug="eval-two",
        title="Eval Two",
        tools=["read"],
        rubric=[RubricItem(id="q", name="Quality", weight=100, description="Q")],
        prompt="p2",
    )

    for ev_slug, total, std, spread in (
        ("eval-one", 84.5, 3.2, 7.5),
        ("eval-two", 85.9, 2.4, 5.0),
    ):
        _seed_pair(out_dir, "m-alpha", ev_slug, score=None, cost=0.10, passed=True)
        meta = out_dir / "m-alpha" / ev_slug / ".fair-eval"
        (meta / "judge.json").write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "judged_at": "2026-12-15T12:00:00+08:00",
                    "judge_count": 3,
                    "judges": [
                        {
                            "schema_version": 1,
                            "judge_slug": "ja",
                            "judge_model": "prov/ja",
                            "judge_thinking": "high",
                            "candidate_id": "Candidate-a",
                            "judged_at": "2026-12-15T12:00:00+08:00",
                            "judge_cost_usd": 0.01,
                            "scores": [
                                {
                                    "criterion_id": "q",
                                    "weight": 100,
                                    "score": 8.0,
                                    "evidence": "SECRET_EVIDENCE_SHOULD_NOT_BE_IN_HTML",
                                }
                            ],
                            "weighted_total": 80.0,
                            "strengths": ["ok"],
                            "weaknesses": [],
                            "overall_comment": "SECRET_COMMENT_SHOULD_NOT_BE_IN_HTML",
                        }
                    ],
                    "judge_cost_usd": 0.03,
                    "skipped": False,
                    "skip_reason": None,
                    "scores": [
                        {
                            "criterion_id": "q",
                            "weight": 100,
                            "score": total / 10.0,
                            "score_std": std / 10.0,
                            "score_spread": spread / 10.0,
                            "evidence": "",
                        }
                    ],
                    "weighted_total": total,
                    "score_std": std,
                    "score_spread": spread,
                    "strengths": [],
                    "weaknesses": [],
                    "overall_comment": "",
                    "error": None,
                }
            ),
            encoding="utf-8",
        )

    summary_p, md_p, html_p = generate_reports(cfg, [ev1, ev2], out_dir)
    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    assert summary["schema_version"] == 2
    assert summary["judge"] is None
    assert len(summary["judges"]) == 3
    row = summary["leaderboard"][0]
    assert row["avg_score"] == 85.2
    assert row["avg_score_std"] == 2.8
    assert row["eval_score_stds"] == {"eval-one": 3.2, "eval-two": 2.4}
    entry1 = summary["by_eval"]["eval-one"][0]
    assert entry1["score_std"] == 3.2
    assert entry1["score_spread"] == 7.5
    assert entry1["judge_count"] == 3
    assert len(entry1["judges"]) == 1

    md_text = md_p.read_text(encoding="utf-8")
    assert "Judges (3):" in md_text
    assert "85.20 (±2.8)" in md_text
    assert "84.5 (±3.2)" in md_text

    html_text = html_p.read_text(encoding="utf-8")
    assert "Judges (3):" in html_text
    assert "85.20 (±2.8)" in html_text
    assert "84.5/100 (±3.2)" in html_text
    assert "Spread: 7.5 · 3 judges" in html_text
    assert "SECRET_EVIDENCE_SHOULD_NOT_BE_IN_HTML" not in html_text
    assert "SECRET_COMMENT_SHOULD_NOT_BE_IN_HTML" not in html_text
