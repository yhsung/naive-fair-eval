from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from fair_eval.config import (
    BenchmarkConfig,
    EvalConfig,
    JudgeConfig,
    ModelSpec,
    effective_thinking,
)
from fair_eval.io_utils import atomic_write_json, atomic_write_text

_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


def _read_json_optional(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None


def _as_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _format_judges_summary(judges: list[JudgeConfig], *, markdown: bool = False) -> str:
    """Format single or multi-judge header summary for Markdown or HTML."""
    if len(judges) == 1:
        j = judges[0]
        if markdown:
            return f"Judge: `{j.model}` (thinking: `{j.thinking}`)"
        return f"Judge: {j.model} (thinking: {j.thinking or 'default'})"
    joined = ", ".join(f"{j.model} ({j.thinking or 'default'})" for j in judges)
    return f"Judges ({len(judges)}): {joined}"


def _collect_pair_artifacts(
    model_spec: ModelSpec,
    thinking: str | None,
    eval_cfg: EvalConfig,
    output_dir: Path,
) -> tuple[dict[str, Any], float | None, float | None, bool, float | None]:
    """Read run, verify, and judge artifacts for a single (model, eval) pair."""
    meta_dir = output_dir / model_spec.slug / eval_cfg.slug / ".fair-eval"
    run_data = _read_json_optional(meta_dir / "run.json")
    verify_data = _read_json_optional(meta_dir / "verify.json")
    judge_data = _read_json_optional(meta_dir / "judge.json")

    run_status = str(run_data.get("status", "missing")) if run_data else "missing"
    run_error = run_data.get("error") if run_data else None
    duration = _as_float(run_data.get("duration_sec")) if run_data else None
    cost = _as_float(run_data.get("cost_usd")) if run_data else None

    v_passed = bool(verify_data and verify_data.get("passed"))
    verify_errors = (verify_data.get("summary_errors") or []) if verify_data else []
    j_score = _as_float(judge_data.get("weighted_total")) if judge_data else None
    judge_error = judge_data.get("error") if judge_data else None

    if judge_data and judge_data.get("schema_version", 1) >= 2:
        judge_count = int(judge_data.get("judge_count") or 1)
        score_std = _as_float(judge_data.get("score_std")) if judge_count > 1 else None
        score_spread = _as_float(judge_data.get("score_spread")) if judge_count > 1 else None
        raw_judges = judge_data.get("judges") or []
    else:
        judge_count = 1
        score_std = None
        score_spread = None
        raw_judges = [judge_data] if judge_data else []

    html_links: list[dict[str, str]] = []
    screenshots: list[dict[str, str]] = []
    if verify_data:
        for page in verify_data.get("pages") or []:
            rel_html = page.get("path")
            if rel_html:
                html_links.append(
                    {
                        "label": rel_html,
                        "href": f"../{model_spec.slug}/{eval_cfg.slug}/{rel_html}",
                    }
                )
            for kind, shot_rel in (page.get("screenshots") or {}).items():
                screenshots.append(
                    {
                        "label": f"{rel_html} ({kind})",
                        "href": f"../{model_spec.slug}/{eval_cfg.slug}/{shot_rel}",
                    }
                )

    entry = {
        "model_slug": model_spec.slug,
        "model_id": model_spec.model,
        "thinking": thinking,
        "run_status": run_status,
        "run_error": run_error,
        "verify_passed": v_passed,
        "verify_errors": verify_errors,
        "judge_score": j_score,
        "score_std": score_std,
        "score_spread": score_spread,
        "judge_count": judge_count,
        "judge_error": judge_error,
        "scores": (judge_data.get("scores") or []) if judge_data else [],
        "judges": raw_judges,
        "overall_comment": (judge_data.get("overall_comment") or "") if judge_data else "",
        "html_links": html_links,
        "screenshots": screenshots,
        "suite_summary": judge_data.get("suite_summary") if judge_data else None,
    }
    return entry, duration, cost, v_passed, j_score


def _aggregate_results(
    config: BenchmarkConfig,
    selected_models: list[ModelSpec],
    evals: list[EvalConfig],
    output_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Aggregate per-model leaderboard rows and per-eval comparison entries."""
    leaderboard: list[dict[str, Any]] = []
    by_eval: dict[str, list[dict[str, Any]]] = {ev.slug: [] for ev in evals}

    for model_spec in selected_models:
        thinking = effective_thinking(model_spec, config.defaults)
        eval_scores: dict[str, float | None] = {}
        eval_score_stds: dict[str, float | None] = {}
        valid_scores: list[float] = []
        valid_stds: list[float] = []
        verify_passed = 0
        total_duration = 0.0
        total_cost: float | None = None

        for ev in evals:
            entry, duration, cost, v_passed, j_score = _collect_pair_artifacts(
                model_spec, thinking, ev, output_dir
            )
            if duration is not None:
                total_duration += duration
            if cost is not None:
                total_cost = (total_cost or 0.0) + cost
            if v_passed:
                verify_passed += 1
            eval_scores[ev.slug] = j_score
            e_std = entry["score_std"]
            eval_score_stds[ev.slug] = (
                e_std if j_score is not None and entry["judge_count"] > 1 else None
            )
            if j_score is not None:
                valid_scores.append(j_score)
                if eval_score_stds[ev.slug] is not None:
                    valid_stds.append(float(eval_score_stds[ev.slug]))
            by_eval[ev.slug].append(entry)

        avg_score = round(sum(valid_scores) / len(valid_scores), 2) if valid_scores else None
        avg_score_std = round(sum(valid_stds) / len(valid_stds), 2) if valid_stds else None
        score_per_dollar = (
            round(avg_score / total_cost, 2)
            if avg_score is not None and total_cost is not None and total_cost > 0
            else None
        )
        leaderboard.append(
            {
                "model_slug": model_spec.slug,
                "model_id": model_spec.model,
                "thinking": thinking,
                "avg_score": avg_score,
                "avg_score_std": avg_score_std,
                "eval_scores": eval_scores,
                "eval_score_stds": eval_score_stds,
                "verify_passed": verify_passed,
                "eval_total": len(evals),
                "total_duration_sec": round(total_duration, 2),
                "total_cost_usd": round(total_cost, 6) if total_cost is not None else None,
                "score_per_dollar": score_per_dollar,
            }
        )

    leaderboard.sort(
        key=lambda r: (
            r["avg_score"] is not None,
            r["avg_score"] if r["avg_score"] is not None else -1.0,
            r["verify_passed"],
        ),
        reverse=True,
    )
    for items in by_eval.values():
        items.sort(
            key=lambda x: (
                x["judge_score"] is not None,
                x["judge_score"] if x["judge_score"] is not None else -1.0,
            ),
            reverse=True,
        )
    return leaderboard, by_eval


def _build_markdown(
    generated_at: str,
    config: BenchmarkConfig,
    evals: list[EvalConfig],
    leaderboard: list[dict[str, Any]],
    by_eval: dict[str, list[dict[str, Any]]],
    trial_id: str | None = None,
) -> str:
    """Render the Markdown leaderboard and failure/anomaly summary."""
    headers = [
        "Rank",
        "Model",
        "Thinking",
        "Avg Score",
        *[e.slug for e in evals],
        "Verify",
        "Time (s)",
        "Cost ($)",
        "Score/$",
    ]
    judges = config.effective_judges
    md_lines = [
        "# fair-eval Leaderboard",
        "",
        *([f"- Trial: `{trial_id}`"] if trial_id is not None else []),
        f"- Generated: `{generated_at}`",
        f"- {_format_judges_summary(judges, markdown=True)}",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for idx, row in enumerate(leaderboard, start=1):
        if row["avg_score"] is not None:
            avg_s = (
                f"{row['avg_score']:.2f} (±{row['avg_score_std']:.1f})"
                if row.get("avg_score_std") is not None
                else f"{row['avg_score']:.2f}"
            )
        else:
            avg_s = "N/A"
        cost_s = f"${row['total_cost_usd']:.4f}" if row["total_cost_usd"] is not None else "N/A"
        spd_s = f"{row['score_per_dollar']:.1f}" if row["score_per_dollar"] is not None else "N/A"
        ev_cells = []
        for e in evals:
            sc = row["eval_scores"].get(e.slug)
            st = (row.get("eval_score_stds") or {}).get(e.slug)
            if sc is None:
                ev_cells.append("N/A")
            elif st is not None:
                ev_cells.append(f"{sc:.1f} (±{st:.1f})")
            else:
                ev_cells.append(f"{sc:.1f}")
        cols = [
            str(idx),
            row["model_slug"],
            str(row["thinking"] or "default"),
            avg_s,
            *ev_cells,
            f"{row['verify_passed']}/{row['eval_total']}",
            f"{row['total_duration_sec']:.1f}",
            cost_s,
            spd_s,
        ]
        md_lines.append("| " + " | ".join(cols) + " |")

    for ev in evals:
        items = by_eval.get(ev.slug, [])
        suite_entries = [it for it in items if isinstance(it.get("suite_summary"), dict)]
        if not suite_entries:
            continue
        sectors = sorted(
            {
                sec
                for it in suite_entries
                for sec in (it["suite_summary"].get("by_sector") or {})
            }
        )
        if not sectors:
            continue
        md_lines.extend(["", f"## Suite Breakdown: {ev.slug}", ""])
        s_headers = ["Model", *sectors, "Zero-Deliv"]
        md_lines.append("| " + " | ".join(s_headers) + " |")
        md_lines.append("| " + " | ".join(["---"] * len(s_headers)) + " |")
        for it in suite_entries:
            ss = it["suite_summary"]
            by_sec = ss.get("by_sector") or {}
            cells = [it["model_slug"]]
            for sec in sectors:
                sec_info = by_sec.get(sec) or {}
                m_sc = _as_float(sec_info.get("mean_score"))
                comp = sec_info.get("completed_tasks", 0)
                tot = sec_info.get("task_count", 0)
                cells.append(
                    f"{m_sc:.1f} ({comp}/{tot})" if m_sc is not None else f"N/A ({comp}/{tot})"
                )
            cells.append(str(ss.get("zero_deliverable_tasks", 0)))
            md_lines.append("| " + " | ".join(cells) + " |")

    md_lines.extend(["", "## Failures & Anomalies", ""])
    anomalies: list[str] = []
    for ev_slug, items in by_eval.items():
        for item in items:
            if (
                item["run_status"] != "ok"
                or not item["verify_passed"]
                or item.get("judge_error")
            ):
                errors = list(item["verify_errors"])
                if item["run_error"] and item["run_error"] not in errors:
                    errors.append(item["run_error"])
                if item.get("judge_error"):
                    errors.append(f"Judge error: {item['judge_error']}")
                anomalies.append(
                    f"- `{item['model_slug']}` / `{ev_slug}`: run=`{item['run_status']}` "
                    f"verify_passed=`{item['verify_passed']}` "
                    f"errors={errors}"
                )
    md_lines.extend(anomalies if anomalies else ["- None"])
    return "\n".join(md_lines) + "\n"


def _compute_chart_points(
    leaderboard: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], float]:
    """Compute Quality vs. Cost SVG scatter coordinates."""
    costs = [
        r["total_cost_usd"]
        for r in leaderboard
        if r["total_cost_usd"] is not None and r["avg_score"] is not None
    ]
    max_cost = max(costs) if costs and max(costs) > 0 else 1.0
    chart_points: list[dict[str, Any]] = []
    for r in leaderboard:
        if r["avg_score"] is not None and r["total_cost_usd"] is not None:
            px = 60.0 + (r["total_cost_usd"] / max_cost) * 660.0
            py = 250.0 - (r["avg_score"] / 100.0) * 230.0
            pt_x = round(px, 1)
            anchor = "end" if pt_x > 540 else "start"
            label_x = round(pt_x - 9, 1) if pt_x > 540 else round(pt_x + 9, 1)
            chart_points.append(
                {
                    "label": r["model_slug"],
                    "score": r["avg_score"],
                    "cost": r["total_cost_usd"],
                    "x": pt_x,
                    "y": round(py, 1),
                    "anchor": anchor,
                    "label_x": label_x,
                }
            )
    return chart_points, max_cost


def generate_reports(
    config: BenchmarkConfig,
    evals: list[EvalConfig],
    output_dir: Path,
    models: list[ModelSpec] | None = None,
    trial_id: str | None = None,
) -> tuple[Path, Path, Path]:
    """Aggregate run/verify/judge artifacts into summary.json, leaderboard.md, and report.html."""
    reports_dir = output_dir / "_reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    selected_models = models if models is not None else config.models

    leaderboard, by_eval = _aggregate_results(config, selected_models, evals, output_dir)
    generated_at = datetime.now(UTC).astimezone().isoformat()

    effective_judges = config.effective_judges
    summary = {
        "schema_version": 2,
        "trial_id": trial_id,
        "generated_at": generated_at,
        "judge": effective_judges[0].model_dump() if len(effective_judges) == 1 else None,
        "judges": [j.model_dump() for j in effective_judges],
        "evals": [ev.slug for ev in evals],
        "leaderboard": leaderboard,
        "by_eval": by_eval,
    }
    summary_path = reports_dir / "summary.json"
    atomic_write_json(summary_path, summary)

    md_path = reports_dir / "leaderboard.md"
    atomic_write_text(
        md_path,
        _build_markdown(generated_at, config, evals, leaderboard, by_eval, trial_id=trial_id),
    )

    chart_points, max_cost = _compute_chart_points(leaderboard)
    env = Environment(
        loader=FileSystemLoader(str(_TEMPLATES_DIR)),
        autoescape=select_autoescape(["html", "j2"]),
    )
    template = env.get_template("report.html.j2")
    html_content = template.render(
        trial_id=trial_id,
        generated_at=generated_at,
        judge_summary=_format_judges_summary(effective_judges, markdown=False),
        evals=evals,
        leaderboard=leaderboard,
        by_eval=by_eval,
        chart_points=chart_points,
        chart_max_cost=max_cost,
    )
    html_path = reports_dir / "report.html"
    atomic_write_text(html_path, html_content)
    return summary_path, md_path, html_path
