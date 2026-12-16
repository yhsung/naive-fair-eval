from pathlib import Path

import pytest
from pydantic import ValidationError

from fair_eval.config import EvalConfig, GdpvalConfig, load_eval_config


def test_gdpval_eval_config_loads_without_prompt_or_rubric(tmp_path: Path):
    eval_dir = tmp_path / "gdpval"
    eval_dir.mkdir()
    (eval_dir / "eval.yaml").write_text(
        """
kind: "gdpval"
slug: "gdpval"
title: "GDPval-AA Real-World Knowledge Work"
tools:
  - read
  - write
  - bash
max_time: "20m"
max_cost: 3.0
""",
        encoding="utf-8",
    )

    cfg = load_eval_config(eval_dir)
    assert cfg.kind == "gdpval"
    assert cfg.prompt is None
    assert cfg.rubric == []
    assert cfg.reference_urls == []
    assert cfg.eval_dir == eval_dir.resolve()
    assert cfg.gdpval is not None
    assert cfg.gdpval.dataset_repo == "openai/gdpval"
    assert cfg.gdpval.revision == "main"
    assert cfg.gdpval.default_subset == "stratified-18"
    assert cfg.gdpval.include_gold_deliverables is True
    assert cfg.gdpval.max_rendered_pages_per_file == 6
    assert cfg.gdpval.candidate_image_cap == 8
    assert cfg.gdpval.gold_image_cap == 4


def test_gdpval_and_omp_html_mutual_exclusion_validation(tmp_path: Path):
    # omp_html remains the default and rejects gdpval block
    omp_dir = tmp_path / "omp-bad"
    omp_dir.mkdir()
    (omp_dir / "prompt.md").write_text("Build a game", encoding="utf-8")
    (omp_dir / "eval.yaml").write_text(
        """
slug: "omp-bad"
title: "Bad"
tools: ["read", "write"]
rubric:
  - id: "q"
    name: "Q"
    weight: 100
    description: "desc"
gdpval:
  default_subset: "full"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="gdpval"):
        load_eval_config(omp_dir)

    # omp_html without prompt.md still raises FileNotFoundError
    missing_prompt_dir = tmp_path / "omp-no-prompt"
    missing_prompt_dir.mkdir()
    (missing_prompt_dir / "eval.yaml").write_text(
        """
slug: "omp-no-prompt"
title: "No Prompt"
tools: ["read"]
rubric:
  - id: "q"
    name: "Q"
    weight: 100
    description: "desc"
""",
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="prompt.md"):
        load_eval_config(missing_prompt_dir)

    # gdpval rejects top-level rubric and reference_urls
    with pytest.raises(ValidationError, match="rubric"):
        EvalConfig(
            kind="gdpval",
            slug="gdpval",
            title="GDPval",
            tools=["read"],
            rubric=[{"id": "a", "name": "A", "weight": 100, "description": "d"}],  # type: ignore[list-item]
        )

    with pytest.raises(ValidationError, match="reference_urls"):
        EvalConfig(
            kind="gdpval",
            slug="gdpval",
            title="GDPval",
            tools=["read"],
            reference_urls=[{"id": "ref", "url": "https://example.com"}],  # type: ignore[list-item]
        )

    # GdpvalConfig bounds validation
    with pytest.raises(ValidationError):
        GdpvalConfig(max_rendered_pages_per_file=0)
    with pytest.raises(ValidationError):
        GdpvalConfig(default_subset="../bad")
