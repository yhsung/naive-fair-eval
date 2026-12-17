from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import openpyxl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fair_eval.adapters.base import AdapterContext, TaskFilter
from fair_eval.config import BenchmarkConfig, EvalConfig, GdpvalConfig, JudgeConfig, ModelSpec


def _create_mock_hf_snapshot(snapshot_dir: Path) -> Path:
    data_dir = snapshot_dir / "data"
    ref_dir = snapshot_dir / "reference_files" / "t1"
    ref_dup_dir = snapshot_dir / "reference_files" / "t1_extra"
    gold_dir = snapshot_dir / "deliverable_files"
    for d in (data_dir, ref_dir, ref_dup_dir, gold_dir):
        d.mkdir(parents=True, exist_ok=True)

    wb_ref = openpyxl.Workbook()
    ws_ref = wb_ref.active
    ws_ref["A1"] = "Quarter"
    ws_ref["B1"] = "Revenue"
    ws_ref["A2"] = "Q1"
    ws_ref["B2"] = 1200
    wb_ref.save(ref_dir / "input.xlsx")

    (ref_dup_dir / "input.xlsx").write_text("secondary input copy", encoding="utf-8")

    wb_gold = openpyxl.Workbook()
    ws_gold = wb_gold.active
    ws_gold["A1"] = "Total"
    ws_gold["A2"] = 1200
    wb_gold.save(gold_dir / "gold_t1.xlsx")

    (gold_dir / "gold_t2.txt").write_text("Gold summary for task 2", encoding="utf-8")

    rows = [
        {
            "task_id": "task-fin-001",
            "sector": "Finance and Insurance",
            "occupation": "Financial Analysts",
            "prompt": "Analyze Q1 revenue from the attached spreadsheet and save deliverables/report.xlsx.",
            "reference_files": [
                "reference_files/t1/input.xlsx",
                "reference_files/t1_extra/input.xlsx",
            ],
            "deliverable_files": ["deliverable_files/gold_t1.xlsx"],
            "rubric_pretty": "[+2] Contains Q1 revenue\n[-1] Uses wrong currency",
            "rubric_json": json.dumps(
                [
                    {
                        "rubric_item_id": "r-fin-1",
                        "score": 2,
                        "criterion": "Contains Q1 revenue 1200",
                    },
                    {
                        "rubric_item_id": "r-fin-2",
                        "score": -1,
                        "criterion": "Uses wrong currency",
                    },
                ]
            ),
        },
        {
            "task_id": "task-mfg-002",
            "sector": "Manufacturing",
            "occupation": "Operations Managers",
            "prompt": "Write an executive memo into deliverables/memo.txt.",
            "reference_files": [],
            "deliverable_files": ["deliverable_files/gold_t2.txt"],
            "rubric_pretty": "[+3] Clear memo",
            "rubric_json": json.dumps(
                [
                    {
                        "rubric_item_id": "r-mfg-1",
                        "score": 3,
                        "criterion": "Clear executive memo",
                    }
                ]
            ),
        },
    ]
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, data_dir / "train-00000-of-00001.parquet")
    return snapshot_dir


def test_parse_rubric_json_and_validation():
    from fair_eval.adapters.gdpval import parse_rubric_json

    items, r_hash = parse_rubric_json(
        json.dumps(
            [
                {"rubric_item_id": "a", "score": 3, "criterion": "Good"},
                {"score": -1, "criterion": "Bad"},
            ]
        )
    )
    assert [i.item_id for i in items] == ["a", "item-02"]
    assert [i.score for i in items] == [3.0, -1.0]
    assert len(r_hash) == 64

    with pytest.raises(ValueError, match="max_positive_points"):
        parse_rubric_json(json.dumps([{"rubric_item_id": "neg", "score": -2, "criterion": "Only neg"}]))

    with pytest.raises(ValueError, match="Duplicate"):
        parse_rubric_json(
            json.dumps(
                [
                    {"rubric_item_id": "dup", "score": 1, "criterion": "1"},
                    {"rubric_item_id": "dup", "score": 2, "criterion": "2"},
                ]
            )
        )


def test_manifest_build_cache_and_task_selection_priority(tmp_path: Path):
    from fair_eval.adapters.gdpval import load_or_build_manifest, resolve_selected_tasks

    snap_dir = _create_mock_hf_snapshot(tmp_path / "hf-snap")
    evals_dir = tmp_path / "evals" / "gdpval"
    (evals_dir / "subsets").mkdir(parents=True)
    (evals_dir / "subsets" / "smoke-1.yaml").write_text(
        """
name: "smoke-1"
dataset_repo: "openai/gdpval"
task_ids:
  - "task-mfg-002"
""",
        encoding="utf-8",
    )
    eval_cfg = EvalConfig(
        kind="gdpval",
        slug="gdpval",
        title="GDPval",
        tools=["read", "write", "bash"],
        gdpval=GdpvalConfig(default_subset="smoke-1"),
        eval_dir=evals_dir,
    )
    ref_root = tmp_path / "output"
    calls = 0

    def _mock_download(**kwargs):
        nonlocal calls
        calls += 1
        return str(snap_dir)

    m1 = load_or_build_manifest(eval_cfg, ref_root, download_fn=_mock_download)
    assert calls == 1
    assert len(m1.tasks) == 2
    assert (ref_root / "_datasets" / "gdpval" / "manifest.json").exists()

    # Cache hit skips download_fn
    m2 = load_or_build_manifest(eval_cfg, ref_root, download_fn=_mock_download)
    assert calls == 1
    assert m2.tasks[0].task_id == m1.tasks[0].task_id

    # Force rebuild calls download_fn again
    load_or_build_manifest(eval_cfg, ref_root, force=True, download_fn=_mock_download)
    assert calls == 2

    # Priority: default_subset < --subset < --sectors < --tasks
    lbl, sel = resolve_selected_tasks(m1, eval_cfg, TaskFilter(), evals_dir=evals_dir)
    assert lbl == "smoke-1"
    assert [t.task_id for t in sel] == ["task-mfg-002"]

    lbl, sel = resolve_selected_tasks(m1, eval_cfg, TaskFilter(subset="full"), evals_dir=evals_dir)
    assert lbl == "full"
    assert [t.task_id for t in sel] == ["task-fin-001", "task-mfg-002"]

    lbl, sel = resolve_selected_tasks(
        m1,
        eval_cfg,
        TaskFilter(subset="smoke-1", sectors=("finance and insurance",)),
        evals_dir=evals_dir,
    )
    assert [t.task_id for t in sel] == ["task-fin-001"]

    lbl, sel = resolve_selected_tasks(
        m1,
        eval_cfg,
        TaskFilter(subset="full", sectors=("Manufacturing",), tasks=("task-fin-001",)),
        evals_dir=evals_dir,
    )
    assert [t.task_id for t in sel] == ["task-fin-001"]

    with pytest.raises(ValueError, match="Unknown task_id"):
        resolve_selected_tasks(m1, eval_cfg, TaskFilter(tasks=("missing-id",)), evals_dir=evals_dir)

    with pytest.raises(ValueError, match="Finance and Insurance"):
        resolve_selected_tasks(m1, eval_cfg, TaskFilter(sectors=("Aerospace",)), evals_dir=evals_dir)


def test_stage_reference_files_physical_copy_and_collision_prefix(tmp_path: Path):
    from fair_eval.adapters.gdpval import (
        load_or_build_manifest,
        stage_gdpval_reference_files,
    )

    snap_dir = _create_mock_hf_snapshot(tmp_path / "hf-snap")
    eval_cfg = EvalConfig(kind="gdpval", slug="gdpval", title="GDPval", tools=["read"])
    manifest = load_or_build_manifest(
        eval_cfg, tmp_path / "out", download_fn=lambda **_: str(snap_dir)
    )
    fin_task = next(t for t in manifest.tasks if t.task_id == "task-fin-001")

    work_dir = tmp_path / "work"
    work_dir.mkdir()
    staged_names, hashes = stage_gdpval_reference_files(fin_task, snap_dir, work_dir)
    assert staged_names == ["01_input.xlsx", "02_input.xlsx"]
    assert (work_dir / "deliverables").is_dir()
    for name in staged_names:
        p = work_dir / "reference_files" / name
        assert p.is_file() and not p.is_symlink()
        assert f"reference_files/{name}" in hashes


def test_stage_reference_files_accepts_hf_cache_symlinks_and_rejects_escape(tmp_path: Path):
    from fair_eval.adapters.gdpval import (
        load_or_build_manifest,
        stage_gdpval_reference_files,
    )

    dataset_root = tmp_path / "hf" / "datasets--openai--gdpval"
    snap_dir = _create_mock_hf_snapshot(dataset_root / "snapshots" / "rev123")
    blobs_dir = dataset_root / "blobs"
    blobs_dir.mkdir(parents=True)
    original = snap_dir / "reference_files" / "t1" / "input.xlsx"
    blob = blobs_dir / "input-blob.xlsx"
    original.rename(blob)
    original.symlink_to(blob)

    eval_cfg = EvalConfig(kind="gdpval", slug="gdpval", title="GDPval", tools=["read"])
    manifest = load_or_build_manifest(
        eval_cfg, tmp_path / "out", download_fn=lambda **_: str(snap_dir)
    )
    fin_task = next(t for t in manifest.tasks if t.task_id == "task-fin-001")
    work_dir = tmp_path / "work"
    work_dir.mkdir()

    staged, _ = stage_gdpval_reference_files(fin_task, snap_dir, work_dir)
    assert (work_dir / "reference_files" / staged[0]).read_bytes() == blob.read_bytes()

    outside = tmp_path / "outside.xlsx"
    outside.write_bytes(blob.read_bytes())
    escaping = snap_dir / "reference_files" / "t1_extra" / "input.xlsx"
    escaping.unlink()
    escaping.symlink_to(outside)
    fin_task.reference_files = ["reference_files/t1_extra/input.xlsx"]
    with pytest.raises(ValueError, match="escapes allowed root"):
        stage_gdpval_reference_files(fin_task, snap_dir, work_dir)


def test_stage_reference_files_accepts_shared_hf_hub_blobs(tmp_path: Path):
    from fair_eval.adapters.gdpval import (
        load_or_build_manifest,
        stage_gdpval_reference_files,
    )

    dataset_root = tmp_path / "hf" / "datasets--openai--gdpval"
    snap_dir = _create_mock_hf_snapshot(dataset_root / "snapshots" / "rev123")
    shared_blobs = tmp_path / "hf" / "blobs"
    shared_blobs.mkdir(parents=True)
    blob = shared_blobs / "shared-input.xlsx"
    original = snap_dir / "reference_files" / "t1" / "input.xlsx"
    original.rename(blob)
    original.symlink_to(blob)

    eval_cfg = EvalConfig(kind="gdpval", slug="gdpval", title="GDPval", tools=["read"])
    manifest = load_or_build_manifest(
        eval_cfg, tmp_path / "out", download_fn=lambda **_: str(snap_dir)
    )
    fin_task = next(t for t in manifest.tasks if t.task_id == "task-fin-001")
    work_dir = tmp_path / "work"
    work_dir.mkdir()

    staged, _ = stage_gdpval_reference_files(fin_task, snap_dir, work_dir)
    assert (work_dir / "reference_files" / staged[0]).read_bytes() == blob.read_bytes()


async def test_gdpval_run_matrix_excludes_unmodified_refs_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from fair_eval.adapters.gdpval import GdpvalAdapter

    snap_dir = _create_mock_hf_snapshot(tmp_path / "hf-snap")
    evals_dir = tmp_path / "evals" / "gdpval"
    evals_dir.mkdir(parents=True)
    eval_cfg = EvalConfig(
        kind="gdpval",
        slug="gdpval",
        title="GDPval",
        tools=["read", "write", "bash"],
        gdpval=GdpvalConfig(
            default_subset="full",
            include_gold_deliverables=True,
            candidate_venv_dir=str(tmp_path / "cand-venv"),
        ),
        eval_dir=evals_dir,
    )
    cfg = BenchmarkConfig(
        judge=JudgeConfig(model="mock/judge"),
        models=[ModelSpec(slug="m1", model="mock/m1")],
    )

    # Create a minimal fake candidate-venv so prepare skips real uv pip downloads
    venv_dir = tmp_path / "cand-venv"
    (venv_dir / "bin").mkdir(parents=True)
    (venv_dir / "bin" / "python3").write_text("#!/bin/sh\n", encoding="utf-8")
    (venv_dir / ".fair-eval-venv.json").write_text(
        json.dumps(
            {
                "packages": [
                    "openpyxl",
                    "python-docx",
                    "python-pptx",
                    "pypdf",
                    "reportlab",
                    "pandas",
                    "matplotlib",
                    "pillow",
                ]
            }
        ),
        encoding="utf-8",
    )

    # Mock omp executable: fails task-mfg-002 on first call, succeeds on second call
    state_file = tmp_path / "omp_state.txt"
    mock_omp = tmp_path / "omp"
    mock_omp.write_text(
        f"""#!/usr/bin/env python3
import json, pathlib, sys
args = sys.argv[1:]
if args[:1] == ["--version"]:
    print("omp/test-1.0")
    sys.exit(0)
cwd = pathlib.Path(next(a.split("=", 1)[1] for a in args if a.startswith("--cwd=")))
sess = pathlib.Path(next(a.split("=", 1)[1] for a in args if a.startswith("--session-dir=")))
sess.mkdir(parents=True, exist_ok=True)
(sess / "s.jsonl").write_text("{{}}\\n", encoding="utf-8")
prompt = args[-1]
if "task-fin-001" in prompt:
    # Verify reference files are physical and readable
    ref = cwd / "reference_files" / "01_input.xlsx"
    assert ref.exists() and not ref.is_symlink()
    (cwd / "deliverables" / "report.txt").write_text("Q1 revenue 1200", encoding="utf-8")
    print(json.dumps({{"type": "result", "cost_usd": 0.12, "usage": {{"total_tokens": 100}}}}))
    sys.exit(0)
state = pathlib.Path({str(state_file)!r})
if not state.exists():
    state.write_text("ran_once", encoding="utf-8")
    print("boom on task 2", file=sys.stderr)
    sys.exit(1)
(cwd / "deliverables" / "memo.txt").write_text("Executive memo", encoding="utf-8")
print(json.dumps({{"type": "result", "cost_usd": 0.08, "usage": {{"total_tokens": 80}}}}))
sys.exit(0)
""",
        encoding="utf-8",
    )
    mock_omp.chmod(mock_omp.stat().st_mode | stat.S_IEXEC)

    monkeypatch.setattr(
        "fair_eval.adapters.gdpval._snapshot_download",
        lambda **kwargs: str(snap_dir),
    )

    adapter = GdpvalAdapter()
    ref_root = tmp_path / "output"
    trial_dir = ref_root / "001"
    trial_dir.mkdir(parents=True)

    prep_ctx = AdapterContext(
        config=cfg,
        output_dir=ref_root,
        references_root=ref_root,
        evals_dir=tmp_path / "evals",
    )
    prep = await adapter.prepare(eval_cfg, prep_ctx)
    assert prep.item_count == 2
    assert (ref_root / "_references" / "gdpval" / "task-fin-001" / "gold" / "meta.json").exists()
    assert (
        ref_root / "_references" / "gdpval" / "task-fin-001" / "inputs"
    ).is_dir()

    from fair_eval.sandbox import NoopSandbox

    run_ctx = AdapterContext(
        config=cfg,
        output_dir=trial_dir,
        references_root=ref_root,
        evals_dir=tmp_path / "evals",
        trial_id="001",
        omp_bin=str(mock_omp),
        concurrency=2,
        sandbox=NoopSandbox(),
    )
    res1 = await adapter.run_matrix([eval_cfg], cfg.models, run_ctx)
    assert len(res1) == 1
    suite_run_1, skipped_1 = res1[0]
    assert skipped_1 is False
    assert suite_run_1.status == "error"
    assert suite_run_1.suite_run["ok_count"] == 1
    assert suite_run_1.suite_run["error_count"] == 1

    # Unmodified reference_files must NOT be copied to tasks/task-fin-001/
    t1_dir = trial_dir / "m1" / "gdpval" / "tasks" / "task-fin-001"
    assert (t1_dir / "deliverables" / "report.txt").exists()
    assert not (t1_dir / "reference_files").exists()

    # Re-run resumes task-fin-001 (cached ok) and fixes task-mfg-002
    res2 = await adapter.run_matrix([eval_cfg], cfg.models, run_ctx)
    suite_run_2, _ = res2[0]
    assert suite_run_2.status == "ok"
    assert suite_run_2.suite_run["ok_count"] == 2
    assert suite_run_2.suite_run["error_count"] == 0
    assert suite_run_2.cost_usd == pytest.approx(0.20)
    assert os.path.exists(trial_dir / "m1" / "gdpval" / ".fair-eval" / "run.json")


@pytest.mark.parametrize("bad_task_id", ["..", ".", "", "a/b", "a\\b"])
def test_unsafe_task_id_rejected(tmp_path: Path, bad_task_id: str):
    from pydantic import ValidationError

    from fair_eval.adapters.gdpval import GdpvalRubricItem, GdpvalTask, load_or_build_manifest

    with pytest.raises(ValidationError, match="task_id"):
        GdpvalTask(
            task_id=bad_task_id,
            sector="Manufacturing",
            occupation="Managers",
            prompt="Write memo.",
            rubric_items=[GdpvalRubricItem(item_id="r1", score=1.0, criterion="Good")],
            rubric_hash="a" * 64,
        )

    snap_dir = tmp_path / f"snap-{abs(hash(bad_task_id))}"
    (snap_dir / "data").mkdir(parents=True)
    table = pa.Table.from_pylist(
        [
            {
                "task_id": bad_task_id,
                "sector": "Manufacturing",
                "occupation": "Managers",
                "prompt": "Write memo.",
                "reference_files": [],
                "deliverable_files": [],
                "rubric_pretty": "[+1] Good",
                "rubric_json": json.dumps(
                    [{"rubric_item_id": "r1", "score": 1, "criterion": "Good"}]
                ),
            }
        ]
    )
    pq.write_table(table, snap_dir / "data" / "train.parquet")
    eval_cfg = EvalConfig(kind="gdpval", slug="gdpval", title="GDPval", tools=["read"])
    with pytest.raises(ValidationError, match="task_id"):
        load_or_build_manifest(eval_cfg, tmp_path / "out", download_fn=lambda **_: str(snap_dir))


async def test_prepare_inputs_cache_invalidation_and_missing_ref_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from fair_eval.adapters.gdpval import GdpvalAdapter

    snap_1 = _create_mock_hf_snapshot(tmp_path / "snapshots" / "sha-1111")
    # Add a missing reference file entry to test warning emission
    table_path = snap_1 / "data" / "train-00000-of-00001.parquet"
    rows = pq.read_table(table_path).to_pylist()
    rows[0]["reference_files"].append("reference_files/t1/missing.csv")
    pq.write_table(pa.Table.from_pylist(rows), table_path)

    evals_dir = tmp_path / "evals" / "gdpval"
    evals_dir.mkdir(parents=True)
    eval_cfg = EvalConfig(
        kind="gdpval",
        slug="gdpval",
        title="GDPval",
        tools=["read"],
        gdpval=GdpvalConfig(
            default_subset="full",
            include_gold_deliverables=False,
            candidate_venv_dir=str(tmp_path / "cand-venv"),
        ),
        eval_dir=evals_dir,
    )
    venv_dir = tmp_path / "cand-venv"
    (venv_dir / "bin").mkdir(parents=True)
    (venv_dir / "bin" / "python3").write_text("#!/bin/sh\n", encoding="utf-8")
    (venv_dir / ".fair-eval-venv.json").write_text(
        json.dumps(
            {
                "packages": [
                    "openpyxl",
                    "python-docx",
                    "python-pptx",
                    "pypdf",
                    "reportlab",
                    "pandas",
                    "matplotlib",
                    "pillow",
                ]
            }
        ),
        encoding="utf-8",
    )

    cfg = BenchmarkConfig(
        judge=JudgeConfig(model="mock/judge"),
        models=[ModelSpec(slug="m1", model="mock/m1")],
    )
    ref_root = tmp_path / "output"
    prep_ctx = AdapterContext(
        config=cfg,
        output_dir=ref_root,
        references_root=ref_root,
        evals_dir=tmp_path / "evals",
    )

    current_snap = snap_1
    monkeypatch.setattr(
        "fair_eval.adapters.gdpval._snapshot_download",
        lambda **kwargs: str(current_snap),
    )

    adapter = GdpvalAdapter()
    prep1 = await adapter.prepare(eval_cfg, prep_ctx)
    assert any("missing reference file" in w and "missing.csv" in w for w in prep1.warnings)

    inputs_dir = ref_root / "_references" / "gdpval" / "task-fin-001" / "inputs"
    inputs_meta_path = inputs_dir / "meta.json"
    assert inputs_meta_path.exists()
    meta1 = json.loads(inputs_meta_path.read_text(encoding="utf-8"))
    assert meta1["commit_sha"] == "sha-1111"
    assert meta1["extracted_files"] == ["reference_files__t1__input.xlsx.extracted.md"]
    for rel in meta1["extracted_files"]:
        assert (inputs_dir / rel).is_file()

    # Cache hit preserves inputs_dir without rebuilding
    sentinel = inputs_dir / "sentinel.txt"
    sentinel.write_text("keep", encoding="utf-8")
    await adapter.prepare(eval_cfg, prep_ctx)
    assert sentinel.exists()

    # Missing meta.json (interrupted prepare) invalidates cache without --force
    inputs_meta_path.unlink()
    await adapter.prepare(eval_cfg, prep_ctx)
    assert not sentinel.exists()
    assert inputs_meta_path.exists()

    # commit_sha change invalidates inputs/ cache without --force
    snap_2 = _create_mock_hf_snapshot(tmp_path / "snapshots" / "sha-2222")
    current_snap = snap_2
    # Simulate updated manifest pointing to new commit_sha (e.g., revision rebuild)
    manifest_path = ref_root / "_datasets" / "gdpval" / "manifest.json"
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_data["commit_sha"] = "sha-2222"
    manifest_data["snapshot_dir"] = str(snap_2.resolve())
    manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")

    sentinel.write_text("stale", encoding="utf-8")
    await adapter.prepare(eval_cfg, prep_ctx)
    assert not sentinel.exists()
    meta2 = json.loads(inputs_meta_path.read_text(encoding="utf-8"))
    assert meta2["commit_sha"] == "sha-2222"


def test_compute_gdpval_score_positive_negative_clamping_and_validation():
    from fair_eval.adapters.gdpval import GdpvalRubricItem, compute_gdpval_score
    from fair_eval.judge import GdpvalCriterionVerdict

    rubric = [
        GdpvalRubricItem(item_id="pos1", score=3.0, criterion="Accuracy"),
        GdpvalRubricItem(item_id="pos2", score=2.0, criterion="Completeness"),
        GdpvalRubricItem(item_id="neg1", score=-4.0, criterion="Hallucination penalty"),
    ]
    # pos1 met (+3), pos2 not met (+0), neg1 not triggered (False) => 3/5 = 60.0
    score_1 = compute_gdpval_score(
        [
            GdpvalCriterionVerdict(item_id="pos1", score_weight=3.0, met=True, evidence="ok"),
            GdpvalCriterionVerdict(item_id="pos2", score_weight=2.0, met=False, evidence="miss"),
            GdpvalCriterionVerdict(item_id="neg1", score_weight=-4.0, met=False, evidence="clean"),
        ],
        rubric,
    )
    assert score_1 == 60.0

    # pos1 not met (0), pos2 met (+2), neg1 triggered (-4) => earned -2 clamped to 0.0
    score_floor = compute_gdpval_score(
        [
            GdpvalCriterionVerdict(item_id="pos1", score_weight=3.0, met=False, evidence="no"),
            GdpvalCriterionVerdict(item_id="pos2", score_weight=2.0, met=True, evidence="ok"),
            GdpvalCriterionVerdict(item_id="neg1", score_weight=-4.0, met=True, evidence="bad"),
        ],
        rubric,
    )
    assert score_floor == 0.0

    with pytest.raises(ValueError, match="Missing"):
        compute_gdpval_score(
            [GdpvalCriterionVerdict(item_id="pos1", score_weight=3.0, met=True, evidence="ok")],
            rubric,
        )

    with pytest.raises(ValueError, match="Unknown"):
        compute_gdpval_score(
            [
                GdpvalCriterionVerdict(item_id="pos1", score_weight=3.0, met=True, evidence="ok"),
                GdpvalCriterionVerdict(item_id="pos2", score_weight=2.0, met=True, evidence="ok"),
                GdpvalCriterionVerdict(item_id="neg1", score_weight=-4.0, met=False, evidence="ok"),
                GdpvalCriterionVerdict(item_id="extra", score_weight=1.0, met=True, evidence="bad"),
            ],
            rubric,
        )


def test_stage_gdpval_blind_bundle_redacts_model_and_caps_images(tmp_path: Path):
    from fair_eval.adapters.gdpval import (
        GdpvalRubricItem,
        GdpvalTask,
        stage_gdpval_blind_bundle,
    )
    from fair_eval.doc_inspect import FileInspectResult, RenderImageMeta, TaskVerifyResult

    task_dir = tmp_path / "output" / "001" / "secret-model-x" / "gdpval" / "tasks" / "t1"
    deliv_dir = task_dir / "deliverables"
    ext_dir = task_dir / ".fair-eval" / "extracted"
    ren_dir = task_dir / ".fair-eval" / "renders"
    for d in (deliv_dir, ext_dir, ren_dir):
        d.mkdir(parents=True)

    (deliv_dir / "out.xlsx").write_bytes(b"xlsx")
    (ext_dir / "out.extracted.md").write_text("# Sheet\n1200", encoding="utf-8")
    cand_renders: list[RenderImageMeta] = []
    for idx in range(1, 11):
        rel = f".fair-eval/renders/p{idx:02d}.png"
        (task_dir / rel).write_bytes(b"PNG")
        cand_renders.append(
            RenderImageMeta(
                source_rel_path="deliverables/out.xlsx",
                rel_path=rel,
                page_number=idx,
                total_pages=10,
            )
        )

    refs_task_dir = tmp_path / "output" / "_references" / "gdpval" / "t1"
    (refs_task_dir / "inputs").mkdir(parents=True)
    (refs_task_dir / "gold" / "extracted").mkdir(parents=True)
    (refs_task_dir / "gold" / "renders").mkdir(parents=True)
    (refs_task_dir / "inputs" / "in.extracted.md").write_text("Input ref", encoding="utf-8")
    (refs_task_dir / "inputs" / "meta.json").write_text(
        json.dumps({"task_id": "t1", "commit_sha": "abc", "extracted_files": ["in.extracted.md"]}),
        encoding="utf-8",
    )
    (refs_task_dir / "gold" / "extracted" / "g.extracted.md").write_text("Gold txt", encoding="utf-8")
    for idx in range(1, 7):
        (refs_task_dir / "gold" / "renders" / f"g-p{idx:02d}.png").write_bytes(b"PNG")

    task = GdpvalTask(
        task_id="t1",
        sector="Finance",
        occupation="Analysts",
        prompt="Build out.xlsx",
        rubric_items=[GdpvalRubricItem(item_id="i1", score=2.0, criterion="Has 1200")],
        rubric_hash="abc123",
    )
    verify_res = TaskVerifyResult(
        verified_at="2026-12-16T10:00:00+08:00",
        found_deliverable_count=1,
        passed=True,
        summary_errors=[
            f"Checked {task_dir}/deliverables/out.xlsx for secret-model-x; 0/2 tasks passed"
        ],
        files=[
            FileInspectResult(
                rel_path="deliverables/out.xlsx",
                extension=".xlsx",
                size_bytes=4,
                is_primary=True,
                extracted_rel_path=".fair-eval/extracted/out.extracted.md",
                errors=[
                    f"tasks.csv warning in {task_dir.parent.parent}/meta for secret-model-x"
                ],
                render_paths=[r.rel_path for r in cand_renders],
            )
        ],
        renders=cand_renders,
    )

    staging = tmp_path / "staging"
    staging.mkdir()
    attached, prompt = stage_gdpval_blind_bundle(
        task=task,
        task_dir=task_dir,
        verify_res=verify_res,
        references_task_dir=refs_task_dir,
        staging_dir=staging,
        candidate_id="Candidate-deadbeef",
        gdpval_cfg=GdpvalConfig(candidate_image_cap=8, gold_image_cap=4),
        model_slug="secret-model-x",
    )

    cand_attached = [p for p in attached if p.startswith("renders/cand-")]
    gold_attached = [p for p in attached if p.startswith("references/gold/renders/gold-")]
    assert len(cand_attached) == 8
    assert len(gold_attached) == 4
    assert len(attached) == 12
    assert "secret-model-x" not in prompt
    assert "rubric_json" in prompt or "criterion" in prompt.lower()
    assert "`references/inputs/`:" in prompt
    assert (staging / "references" / "inputs" / "in.extracted.md").is_file()
    assert not (staging / "references" / "inputs" / "meta.json").exists()
    summary_txt = (staging / "verify_summary.json").read_text(encoding="utf-8")
    summary_data = json.loads(summary_txt)
    assert "secret-model-x" not in summary_txt
    assert str(task_dir) not in summary_txt
    assert str(task_dir.parent.parent) not in summary_txt
    assert "0/2 tasks passed" in summary_data["summary_errors"][0]
    assert "[REDACTED_MODEL]" in summary_data["summary_errors"][0]
    assert "tasks.csv warning" in summary_data["files"][0]["errors"][0]
    assert "[REDACTED_MODEL]" in summary_data["files"][0]["errors"][0]

    # Task with only inputs/meta.json (no actual reference files) must not copy meta.json or claim has_inputs
    (refs_task_dir / "inputs" / "in.extracted.md").unlink()
    staging_only_meta = tmp_path / "staging-only-meta"
    staging_only_meta.mkdir()
    _, prompt_only_meta = stage_gdpval_blind_bundle(
        task=task,
        task_dir=task_dir,
        verify_res=verify_res,
        references_task_dir=refs_task_dir,
        staging_dir=staging_only_meta,
        candidate_id="Candidate-deadbeef",
        gdpval_cfg=GdpvalConfig(candidate_image_cap=8, gold_image_cap=4),
        model_slug="secret-model-x",
    )
    assert not (staging_only_meta / "references" / "inputs" / "meta.json").exists()
    assert "`references/inputs/`:" not in prompt_only_meta


async def test_gdpval_verify_judge_short_circuit_cache_and_all_or_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from fair_eval.adapters import get_adapter
    from fair_eval.adapters.gdpval import GdpvalAdapter
    from fair_eval.sandbox import NoopSandbox

    adapter = get_adapter("gdpval")
    assert isinstance(adapter, GdpvalAdapter)

    snap_dir = _create_mock_hf_snapshot(tmp_path / "hf-snap")
    evals_dir = tmp_path / "evals" / "gdpval"
    evals_dir.mkdir(parents=True)
    eval_cfg = EvalConfig(
        kind="gdpval",
        slug="gdpval",
        title="GDPval",
        tools=["read", "write"],
        gdpval=GdpvalConfig(
            default_subset="full",
            include_gold_deliverables=True,
            candidate_venv_dir=str(tmp_path / "cand-venv"),
        ),
        eval_dir=evals_dir,
    )
    cfg = BenchmarkConfig(
        judges=[
            JudgeConfig(slug="j1", model="mock/judge-1", thinking="high"),
            JudgeConfig(slug="j2", model="mock/judge-2", thinking="high"),
        ],
        models=[ModelSpec(slug="m1", model="mock/m1")],
    )

    venv_dir = tmp_path / "cand-venv"
    (venv_dir / "bin").mkdir(parents=True)
    (venv_dir / "bin" / "python3").write_text("#!/bin/sh\n", encoding="utf-8")
    (venv_dir / ".fair-eval-venv.json").write_text(
        json.dumps(
            {
                "packages": [
                    "openpyxl",
                    "python-docx",
                    "python-pptx",
                    "pypdf",
                    "reportlab",
                    "pandas",
                    "matplotlib",
                    "pillow",
                ]
            }
        ),
        encoding="utf-8",
    )

    # Seed run outputs directly for task-fin-001 (has deliverable) and task-mfg-002 (no deliverable)
    ref_root = tmp_path / "output"
    trial_dir = ref_root / "001"
    monkeypatch.setattr(
        "fair_eval.adapters.gdpval._snapshot_download",
        lambda **kwargs: str(snap_dir),
    )
    await adapter.prepare(
        eval_cfg,
        AdapterContext(
            config=cfg,
            output_dir=ref_root,
            references_root=ref_root,
            evals_dir=tmp_path / "evals",
        ),
    )

    for tid in ("task-fin-001", "task-mfg-002"):
        t_meta = trial_dir / "m1" / "gdpval" / "tasks" / tid / ".fair-eval"
        t_meta.mkdir(parents=True)
        (t_meta / "run.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "model_slug": "m1",
                    "model_id": "mock/m1",
                    "eval_slug": "gdpval",
                    "task_id": tid,
                    "status": "ok",
                    "exit_code": 0,
                    "started_at": "2026-12-16T10:00:00+08:00",
                    "finished_at": "2026-12-16T10:01:00+08:00",
                    "duration_sec": 10.0,
                    "usage": {},
                    "files_created": ["deliverables/report.txt"] if tid == "task-fin-001" else [],
                    "command_args": [],
                }
            ),
            encoding="utf-8",
        )
    deliv = trial_dir / "m1" / "gdpval" / "tasks" / "task-fin-001" / "deliverables"
    deliv.mkdir(parents=True)
    (deliv / "report.txt").write_text("Q1 revenue 1200", encoding="utf-8")

    ver_ctx = AdapterContext(
        config=cfg,
        output_dir=trial_dir,
        references_root=ref_root,
        evals_dir=tmp_path / "evals",
    )
    ver_res = await adapter.verify_matrix([eval_cfg], cfg.models, ver_ctx)
    assert len(ver_res) == 1
    _, _, suite_ver, _ = ver_res[0]
    assert suite_ver.passed is False  # task-mfg-002 has 0 deliverables
    assert suite_ver.suite_verify["passed_tasks"] == 1
    assert suite_ver.suite_verify["task_count"] == 2

    # Mock omp judge: j2 fails twice (cnt <= 2) on first run so suite weighted_total must be None;
    # on second run j2 succeeds (cnt >= 3) so task-fin-001 gets 100.0 and task-mfg-002 gets 0.0 -> suite=50.0.
    j2_state = tmp_path / "j2_count.txt"
    mock_omp = tmp_path / "omp_judge"
    mock_omp.write_text(
        f"""#!/usr/bin/env python3
import json, pathlib, sys
args = sys.argv[1:]
model = next(a.split("=", 1)[1] for a in args if a.startswith("--model="))
sess = pathlib.Path(next(a.split("=", 1)[1] for a in args if a.startswith("--session-dir=")))
sess.mkdir(parents=True, exist_ok=True)
(sess / "s.jsonl").write_text("{{}}\\n", encoding="utf-8")
calls_log = pathlib.Path({str(tmp_path / 'judge_calls.log')!r})
with open(calls_log, "a", encoding="utf-8") as fh:
    fh.write(model + "\\n")
prompt = args[-1]
cid = "Candidate-" + prompt.split("Candidate-")[1].split()[0].strip(".,:")
if model == "mock/judge-2":
    st = pathlib.Path({str(j2_state)!r})
    cnt = int(st.read_text(encoding="utf-8")) + 1 if st.exists() else 1
    st.write_text(str(cnt), encoding="utf-8")
    if cnt <= 2:
        print("judge-2 transient error", file=sys.stderr)
        sys.exit(1)
out = {{
    "candidate_id": cid,
    "criteria": [
        {{"item_id": "r-fin-1", "met": True, "evidence": "Found 1200"}},
        {{"item_id": "r-fin-2", "met": False, "evidence": "Currency ok"}},
    ],
    "strengths": ["accurate"],
    "weaknesses": [],
    "overall_comment": "solid",
}}
print(json.dumps({{"type": "yield", "data": out, "cost_usd": 0.02}}))
sys.exit(0)
""",
        encoding="utf-8",
    )
    mock_omp.chmod(mock_omp.stat().st_mode | stat.S_IEXEC)

    # First run: j2 fails twice (initial + 1 retry) -> suite weighted_total MUST be None
    j_ctx = AdapterContext(
        config=cfg,
        output_dir=trial_dir,
        references_root=ref_root,
        evals_dir=tmp_path / "evals",
        omp_bin=str(mock_omp),
        concurrency=2,
        sandbox=NoopSandbox(),
    )

    res_j1 = await adapter.judge_matrix([eval_cfg], cfg.models, j_ctx)
    _, _, suite_j1, _ = res_j1[0]
    assert suite_j1.weighted_total is None
    assert "failed judge" in (suite_j1.error or "")

    # task-mfg-002 short-circuited without calling omp (0.0 score)
    t2_judge = json.loads(
        (
            trial_dir / "m1" / "gdpval" / "tasks" / "task-mfg-002" / ".fair-eval" / "judge.json"
        ).read_text(encoding="utf-8")
    )
    assert t2_judge["weighted_total"] == 0.0
    assert t2_judge["skip_reason"] == "no_deliverable"

    # Second run: j1 is cached, only j2 re-runs!
    calls_before = (tmp_path / "judge_calls.log").read_text(encoding="utf-8").splitlines()
    res_j2 = await adapter.judge_matrix([eval_cfg], cfg.models, j_ctx)
    _, _, suite_j2, skipped_j2 = res_j2[0]
    assert skipped_j2 is False
    assert suite_j2.weighted_total == 50.0  # (100.0 + 0.0) / 2
    assert suite_j2.error is None
    assert suite_j2.suite_summary["zero_deliverable_tasks"] == 1
    assert suite_j2.suite_summary["by_sector"]["Finance and Insurance"]["mean_score"] == 100.0
    assert suite_j2.suite_summary["by_sector"]["Manufacturing"]["mean_score"] == 0.0

    calls_after = (tmp_path / "judge_calls.log").read_text(encoding="utf-8").splitlines()
    new_calls = calls_after[len(calls_before) :]
    assert new_calls == ["mock/judge-2"]

    # Third run (fully cached, including no_deliverable task): zero omp calls and all_tasks_skipped == True
    res_j3 = await adapter.judge_matrix([eval_cfg], cfg.models, j_ctx)
    _, _, suite_j3, skipped_j3 = res_j3[0]
    assert skipped_j3 is True
    assert suite_j3.weighted_total == 50.0
    assert (tmp_path / "judge_calls.log").read_text(encoding="utf-8").splitlines() == calls_after

    # Toggling include_gold_deliverables invalidates per-judge cache
    eval_cfg_no_gold = eval_cfg.model_copy(
        update={"gdpval": eval_cfg.gdpval.model_copy(update={"include_gold_deliverables": False})}
    )
    await adapter.judge_matrix([eval_cfg_no_gold], cfg.models, j_ctx)
    calls_after_toggle = (tmp_path / "judge_calls.log").read_text(encoding="utf-8").splitlines()
    assert len(calls_after_toggle) > len(calls_after)


@pytest.mark.parametrize("bad_met", ["false", "true", "no", 1, 0, None])
def test_parse_gdpval_verdicts_rejects_non_boolean_met(bad_met: object):
    from fair_eval.adapters.gdpval import GdpvalRubricItem, _parse_gdpval_verdicts

    rubric_map = {"i1": GdpvalRubricItem(item_id="i1", score=2.0, criterion="Accuracy")}
    payload = {
        "candidate_id": "Candidate-1234",
        "criteria": [{"item_id": "i1", "met": bad_met, "evidence": "e"}],
    }
    with pytest.raises(TypeError, match="Expected boolean 'met'"):
        _parse_gdpval_verdicts(payload, rubric_map)

    valid_payload = {
        "candidate_id": "Candidate-1234",
        "criteria": [{"item_id": "i1", "met": False, "evidence": "missing"}],
    }
    verdicts = _parse_gdpval_verdicts(valid_payload, rubric_map)
    assert len(verdicts) == 1
    assert verdicts[0].met is False
    assert verdicts[0].score_weight == 2.0


def test_gdpval_suite_reporting_markdown_summary_and_html_drilldown(tmp_path: Path):
    from fair_eval.reporter import generate_reports

    trial_dir = tmp_path / "output" / "001"
    meta_dir = trial_dir / "m-alpha" / "gdpval" / ".fair-eval"
    meta_dir.mkdir(parents=True)
    (meta_dir / "run.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "model_slug": "m-alpha",
                "model_id": "prov/alpha",
                "eval_slug": "gdpval",
                "status": "ok",
                "exit_code": 0,
                "started_at": "2026-12-16T10:00:00+08:00",
                "finished_at": "2026-12-16T10:05:00+08:00",
                "duration_sec": 30.0,
                "usage": {"total_tokens": 500},
                "cost_usd": 0.25,
                "files_created": ["tasks/t1/deliverables/out.xlsx"],
                "command_args": [],
            }
        ),
        encoding="utf-8",
    )
    (meta_dir / "verify.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "profile": "gdpval_deliverables",
                "verified_at": "2026-12-16T10:06:00+08:00",
                "expected_html_count": 2,
                "found_html_count": 1,
                "keyword_matches": {},
                "passed": True,
                "summary_errors": [],
                "pages": [],
                "suite_verify": {"task_count": 2, "passed_tasks": 2, "selected_task_ids": ["t1", "t2"]},
            }
        ),
        encoding="utf-8",
    )
    (meta_dir / "judge.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "judged_at": "2026-12-16T10:07:00+08:00",
                "judge_count": 2,
                "judges": [],
                "scores": [],
                "weighted_total": 82.5,
                "score_std": 2.5,
                "score_spread": 5.0,
                "suite_summary": {
                    "subset": "stratified-18",
                    "selected_task_ids": ["t1", "t2"],
                    "task_count": 2,
                    "completed_tasks": 2,
                    "zero_deliverable_tasks": 0,
                    "by_sector": {
                        "Finance <script>alert(1)</script>": {
                            "mean_score": 90.0,
                            "score_std": 0.0,
                            "task_count": 1,
                            "completed_tasks": 1,
                            "zero_deliverable_tasks": 0,
                        },
                        "Manufacturing": {
                            "mean_score": 75.0,
                            "score_std": 0.0,
                            "task_count": 1,
                            "completed_tasks": 1,
                            "zero_deliverable_tasks": 0,
                        },
                    },
                    "by_occupation": {},
                    "tasks": [
                        {
                            "task_id": "t1",
                            "sector": "Finance <script>alert(1)</script>",
                            "occupation": "Analysts",
                            "run_status": "ok",
                            "verify_passed": True,
                            "score": 90.0,
                            "score_std": 2.0,
                            "rubric_met": 3,
                            "rubric_total": 4,
                            "deliverable_links": [
                                {
                                    "label": "deliverables/out.xlsx",
                                    "href": "../m-alpha/gdpval/tasks/t1/deliverables/out.xlsx",
                                }
                            ],
                            "render_links": [
                                {
                                    "label": "out.xlsx (p1)",
                                    "href": "../m-alpha/gdpval/tasks/t1/.fair-eval/renders/out-p01.png",
                                }
                            ],
                        },
                        {
                            "task_id": "t2",
                            "sector": "Manufacturing",
                            "occupation": "Managers",
                            "run_status": "ok",
                            "verify_passed": True,
                            "score": 75.0,
                            "score_std": 3.0,
                            "rubric_met": 2,
                            "rubric_total": 3,
                            "deliverable_links": [],
                            "render_links": [],
                        },
                    ],
                },
            }
        ),
        encoding="utf-8",
    )

    cfg = BenchmarkConfig(
        judges=[
            JudgeConfig(slug="j1", model="prov/j1"),
            JudgeConfig(slug="j2", model="prov/j2"),
        ],
        models=[ModelSpec(slug="m-alpha", model="prov/alpha", thinking="high")],
    )
    ev = EvalConfig(kind="gdpval", slug="gdpval", title="GDPval-AA", tools=["read"])

    summary_p, md_p, html_p = generate_reports(cfg, [ev], trial_dir, trial_id="001")
    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    assert summary["by_eval"]["gdpval"][0]["suite_summary"]["subset"] == "stratified-18"

    md_text = md_p.read_text(encoding="utf-8")
    assert "| Rank | Model | Thinking | Avg Score | gdpval | Verify |" in md_text
    assert "## Suite Breakdown: gdpval" in md_text
    assert "Manufacturing" in md_text
    assert md_text.index("## Suite Breakdown: gdpval") < md_text.index("## Failures & Anomalies")

    html_text = html_p.read_text(encoding="utf-8")
    assert "<script>alert(1)</script>" not in html_text
    assert "Task Breakdown (2/2 tasks)" in html_text
    assert "../m-alpha/gdpval/tasks/t1/deliverables/out.xlsx" in html_text
    assert "openModal(this.src)" in html_text


def test_gdpval_cli_end_to_end_mock_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from typer.testing import CliRunner

    from fair_eval.cli import app

    snap_dir = _create_mock_hf_snapshot(tmp_path / "hf-snap")
    evals_dir = tmp_path / "evals"
    gdp_dir = evals_dir / "gdpval"
    gdp_dir.mkdir(parents=True)
    (gdp_dir / "eval.yaml").write_text(
        f"""
kind: "gdpval"
slug: "gdpval"
title: "GDPval Mock"
tools: ["read", "write", "bash"]
gdpval:
  default_subset: "full"
  candidate_venv_dir: "{tmp_path / 'cand-venv'}"
""",
        encoding="utf-8",
    )

    venv_dir = tmp_path / "cand-venv"
    (venv_dir / "bin").mkdir(parents=True)
    (venv_dir / "bin" / "python3").write_text("#!/bin/sh\n", encoding="utf-8")
    (venv_dir / ".fair-eval-venv.json").write_text(
        json.dumps(
            {
                "packages": [
                    "openpyxl",
                    "python-docx",
                    "python-pptx",
                    "pypdf",
                    "reportlab",
                    "pandas",
                    "matplotlib",
                    "pillow",
                ]
            }
        ),
        encoding="utf-8",
    )

    cfg_path = tmp_path / "models.yaml"
    cfg_path.write_text(
        """
defaults:
  max_time: "2m"
  max_cost: 1.0
  concurrency: 2
judge:
  model: "mock/judge"
  thinking: "high"
models:
  - slug: "model-ok"
    model: "mock/ok"
    thinking: "high"
""",
        encoding="utf-8",
    )

    mock_omp = tmp_path / "omp"
    mock_omp.write_text(
        f"#!{sys.executable}\n"
        + """import json, openpyxl, pathlib, sys
args = sys.argv[1:]
if args[:2] == ["models", "--json"]:
    print(json.dumps({"models": [
        {"selector": "mock/ok", "id": "ok", "thinking": ["high"]},
        {"selector": "mock/judge", "id": "judge", "thinking": ["high"]},
    ]}))
    sys.exit(0)
if args[:1] == ["--version"]:
    print("omp/mock-1.0")
    sys.exit(0)
model = next(a.split("=", 1)[1] for a in args if a.startswith("--model="))
cwd = pathlib.Path(next(a.split("=", 1)[1] for a in args if a.startswith("--cwd=")))
sess = pathlib.Path(next(a.split("=", 1)[1] for a in args if a.startswith("--session-dir=")))
sess.mkdir(parents=True, exist_ok=True)
(sess / "s.jsonl").write_text("{}\\n", encoding="utf-8")
prompt = args[-1]

if model == "mock/judge":
    assert "model-ok" not in prompt
    cid = "Candidate-" + prompt.split("Candidate-")[1].split()[0].strip(".,:")
    verify_sum = json.loads((cwd / "verify_summary.json").read_text(encoding="utf-8"))
    if verify_sum["task_id"] == "task-fin-001":
        criteria = [
            {"item_id": "r-fin-1", "met": True, "evidence": "Found 1200"},
            {"item_id": "r-fin-2", "met": False, "evidence": "Currency ok"},
        ]
    else:
        criteria = [{"item_id": "r-mfg-1", "met": True, "evidence": "Clear memo"}]
    print(json.dumps({
        "type": "yield",
        "data": {
            "candidate_id": cid,
            "criteria": criteria,
            "strengths": ["complete"],
            "weaknesses": [],
            "overall_comment": "good",
        },
        "cost_usd": 0.01,
    }))
    sys.exit(0)

if "task-fin-001" in prompt:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws["A1"] = "Q1 Revenue"
    ws["B1"] = 1200
    wb.save(cwd / "deliverables" / "report.xlsx")
else:
    (cwd / "deliverables" / "memo.txt").write_text("Executive memo", encoding="utf-8")
print(json.dumps({"type": "result", "cost_usd": 0.05, "usage": {"total_tokens": 120}}))
sys.exit(0)
""",
        encoding="utf-8",
    )
    mock_omp.chmod(mock_omp.stat().st_mode | stat.S_IEXEC)

    monkeypatch.setattr(
        "fair_eval.adapters.gdpval._snapshot_download",
        lambda **kwargs: str(snap_dir),
    )

    out_dir = tmp_path / "output"
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "all",
            "--config",
            str(cfg_path),
            "--evals-dir",
            str(evals_dir),
            "--output-dir",
            str(out_dir),
            "--omp-bin",
            str(mock_omp),
            "--no-sandbox",
        ],
    )
    assert res.exit_code == 0, res.output
    summary = json.loads((out_dir / "001" / "_reports" / "summary.json").read_text(encoding="utf-8"))
    assert summary["leaderboard"][0]["avg_score"] == 100.0
    assert (out_dir / "001" / "_reports" / "leaderboard.md").exists()
    assert (out_dir / "001" / "_reports" / "report.html").exists()


async def test_gdpval_prepare_nested_html_reference_and_gold_without_404(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from fair_eval.adapters.gdpval import GdpvalAdapter

    snap_dir = tmp_path / "hf-html-snap"
    (snap_dir / "data").mkdir(parents=True)
    (snap_dir / "reference_files" / "t1").mkdir(parents=True)
    (snap_dir / "deliverable_files" / "nested").mkdir(parents=True)

    (snap_dir / "reference_files" / "t1" / "brief.html").write_text(
        "<!doctype html><html><head><title>Nested Reference Brief</title></head>"
        "<body><h1>Reference Revenue 4200</h1></body></html>",
        encoding="utf-8",
    )
    (snap_dir / "deliverable_files" / "nested" / "gold_report.html").write_text(
        "<!doctype html><html><head><title>Nested Gold Deliverable</title></head>"
        "<body><h1>Gold Summary 9900</h1></body></html>",
        encoding="utf-8",
    )
    table = pa.Table.from_pylist(
        [
            {
                "task_id": "task-html-001",
                "sector": "Information",
                "occupation": "Software Developers",
                "prompt": "Build report.",
                "reference_files": ["reference_files/t1/brief.html"],
                "deliverable_files": ["deliverable_files/nested/gold_report.html"],
                "rubric_pretty": "[+1] Good",
                "rubric_json": json.dumps(
                    [{"rubric_item_id": "r1", "score": 1, "criterion": "Good"}]
                ),
            }
        ]
    )
    pq.write_table(table, snap_dir / "data" / "train.parquet")

    venv_dir = tmp_path / "cand-venv"
    (venv_dir / "bin").mkdir(parents=True)
    (venv_dir / "bin" / "python3").write_text("#!/bin/sh\n", encoding="utf-8")
    (venv_dir / ".fair-eval-venv.json").write_text(
        json.dumps(
            {
                "packages": [
                    "openpyxl",
                    "python-docx",
                    "python-pptx",
                    "pypdf",
                    "reportlab",
                    "pandas",
                    "matplotlib",
                    "pillow",
                ]
            }
        ),
        encoding="utf-8",
    )

    evals_dir = tmp_path / "evals" / "gdpval"
    evals_dir.mkdir(parents=True)
    eval_cfg = EvalConfig(
        kind="gdpval",
        slug="gdpval",
        title="GDPval",
        tools=["read"],
        gdpval=GdpvalConfig(
            default_subset="full",
            include_gold_deliverables=True,
            candidate_venv_dir=str(venv_dir),
        ),
        eval_dir=evals_dir,
    )
    cfg = BenchmarkConfig(
        judge=JudgeConfig(model="mock/judge"),
        models=[ModelSpec(slug="m1", model="mock/m1")],
    )
    ref_root = tmp_path / "output"
    prep_ctx = AdapterContext(
        config=cfg,
        output_dir=ref_root,
        references_root=ref_root,
        evals_dir=tmp_path / "evals",
    )

    monkeypatch.setattr(
        "fair_eval.adapters.gdpval._snapshot_download",
        lambda **kwargs: str(snap_dir),
    )

    await GdpvalAdapter().prepare(eval_cfg, prep_ctx)

    inputs_md = (
        ref_root
        / "_references"
        / "gdpval"
        / "task-html-001"
        / "inputs"
        / "reference_files__t1__brief.html.extracted.md"
    ).read_text(encoding="utf-8")
    assert "Nested Reference Brief" in inputs_md
    assert "Reference Revenue 4200" in inputs_md
    assert "404" not in inputs_md
    assert "Error response" not in inputs_md

    gold_md = (
        ref_root
        / "_references"
        / "gdpval"
        / "task-html-001"
        / "gold"
        / "extracted"
        / "deliverable_files__nested__gold_report.html.extracted.md"
    ).read_text(encoding="utf-8")
    assert "Nested Gold Deliverable" in gold_md
    assert "Gold Summary 9900" in gold_md
    assert "404" not in gold_md
    assert "Error response" not in gold_md
    assert (
        ref_root
        / "_references"
        / "gdpval"
        / "task-html-001"
        / "gold"
        / "renders"
        / "deliverable_files__nested__gold_report.html-p01.png"
    ).is_file()


async def test_gdpval_verify_matrix_handles_corrupt_run_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from fair_eval.adapters.gdpval import GdpvalAdapter

    snap_dir = _create_mock_hf_snapshot(tmp_path / "hf-snap")
    venv_dir = tmp_path / "cand-venv"
    (venv_dir / "bin").mkdir(parents=True)
    (venv_dir / "bin" / "python3").write_text("#!/bin/sh\n", encoding="utf-8")
    (venv_dir / ".fair-eval-venv.json").write_text(
        json.dumps(
            {
                "packages": [
                    "openpyxl",
                    "python-docx",
                    "python-pptx",
                    "pypdf",
                    "reportlab",
                    "pandas",
                    "matplotlib",
                    "pillow",
                ]
            }
        ),
        encoding="utf-8",
    )

    evals_dir = tmp_path / "evals" / "gdpval"
    evals_dir.mkdir(parents=True)
    eval_cfg = EvalConfig(
        kind="gdpval",
        slug="gdpval",
        title="GDPval",
        tools=["read", "write"],
        gdpval=GdpvalConfig(
            default_subset="full",
            include_gold_deliverables=False,
            candidate_venv_dir=str(venv_dir),
        ),
        eval_dir=evals_dir,
    )
    cfg = BenchmarkConfig(
        judge=JudgeConfig(model="mock/judge"),
        models=[ModelSpec(slug="m1", model="mock/m1")],
    )
    ref_root = tmp_path / "output"
    trial_dir = ref_root / "001"
    monkeypatch.setattr(
        "fair_eval.adapters.gdpval._snapshot_download",
        lambda **kwargs: str(snap_dir),
    )
    adapter = GdpvalAdapter()
    await adapter.prepare(
        eval_cfg,
        AdapterContext(
            config=cfg,
            output_dir=ref_root,
            references_root=ref_root,
            evals_dir=tmp_path / "evals",
        ),
    )

    t1_dir = trial_dir / "m1" / "gdpval" / "tasks" / "task-fin-001"
    (t1_dir / ".fair-eval").mkdir(parents=True)
    (t1_dir / ".fair-eval" / "run.json").write_text(
        json.dumps({"status": "ok"}),
        encoding="utf-8",
    )
    (t1_dir / "deliverables").mkdir(parents=True)
    (t1_dir / "deliverables" / "report.txt").write_text("Q1 revenue 1200", encoding="utf-8")

    t2_meta = trial_dir / "m1" / "gdpval" / "tasks" / "task-mfg-002" / ".fair-eval"
    t2_meta.mkdir(parents=True)
    (t2_meta / "run.json").write_text("{corrupt-json", encoding="utf-8")

    ver_res = await adapter.verify_matrix(
        [eval_cfg],
        cfg.models,
        AdapterContext(
            config=cfg,
            output_dir=trial_dir,
            references_root=ref_root,
            evals_dir=tmp_path / "evals",
        ),
    )
    assert len(ver_res) == 1
    _, _, suite_ver, all_cached = ver_res[0]
    assert all_cached is False
    assert suite_ver.passed is False
    assert suite_ver.skipped is False
    assert suite_ver.suite_verify["passed_tasks"] == 1
    assert suite_ver.suite_verify["task_count"] == 2
    assert any("task-mfg-002" in err and "run.json" in err for err in suite_ver.summary_errors)
    assert (t1_dir / ".fair-eval" / "verify.json").is_file()

