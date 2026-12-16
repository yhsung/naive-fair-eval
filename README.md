# fair-eval

An isolated, reproducible [`omp`](https://github.com/can1357/oh-my-pi)-based LLM evaluation benchmark suite with automated Playwright verification, blind multimodal LLM-as-a-Judge scoring, and visual HTML comparison reports.

---

## 1. Overview & Architecture

`fair-eval` runs a 6-stage decoupled pipeline (or end-to-end via `fair-eval all`):

```text
validate ─▶ prepare ─▶ run ─▶ verify ─▶ judge ─▶ report
```

| Stage | Module | Purpose |
| :--- | :--- | :--- |
| `validate` | `cli.py` / `omp_runner.py` | Validates `config/models.yaml`, `evals/*`, `omp models --json` catalog entries, and Playwright Chromium binary. |
| `prepare` | `prepare.py` | Captures external `reference_urls` once (viewport PNG, full-page PNG, extracted text, metadata) into `output/_references/<eval-slug>/`. |
| `run` | `omp_runner.py` | Runs each `(model, eval)` candidate concurrently under sterile `omp` isolation into `output/<trial-id>/<model-slug>/<eval-slug>/`. |
| `verify` | `verifier.py` | Serves each candidate's HTML artifacts over an isolated local HTTP server, checks DOM/console/page errors and interactivity with Playwright Chromium, and captures screenshots. |
| `judge` | `judge.py` | Stages a blind bundle (candidate source, anonymized screenshots, sanitized `verify_summary.json`, and references) and invokes 1..N multimodal Judges via `omp` with strict JSON Schema output, caching per-judge results and aggregating mean & disagreement (`±SD`). |
| `report` | `reporter.py` | Aggregates results into `summary.json`, `leaderboard.md`, and a standalone interactive `report.html` under `output/<trial-id>/_reports/`. |

### Sterile Isolation Guarantees

- Candidate `omp` runs disable local customizations (`--no-skills`, `--no-rules`, `--no-context-files`, `--no-extensions`, `--no-lsp`, `--no-prewalk`, `--no-judge`, `--no-spotlight`, `--no-pty`, `--no-title`).
- Auxiliary model roles (`--smol`, `--slow`, `--plan`) are pinned to the candidate's own `model`.
- Tool access is restricted strictly to the per-eval `tools:` allowlist (`--no-tools --tools=...`).
- Benchmark metadata (`.fair-eval/`) is written only **after** the candidate `omp` subprocess exits, keeping the working directory clean during generation.
- **OS-level app sandbox (macOS Seatbelt, fail-closed by default)**: Both `run` and `judge` execute inside isolated temporary workspaces under `<TMPDIR>/fair-eval-sandboxes/` wrapped by `/usr/bin/sandbox-exec`. Reads are denied across `$HOME`, `/Volumes`, `output/`, `evals/`, `config/`, and `~/.omp` history/sessions (allowing only minimal read-only `omp` auth/config files and the active workspace). Writes are globally denied except each run's own `session/`, `tmp/`, and `work/` (`judge` `staging/` is strictly read-only). Non-macOS hosts or failing probes abort fail-closed unless explicitly disabled via `--no-sandbox` or `sandbox.mode: off`.

---

## 2. Prerequisites & Installation

- **Python 3.12+** managed with [`uv`](https://docs.astral.sh/uv/)
- **`omp`** CLI installed, on `PATH` (or passed via `--omp-bin`), and authenticated with your model providers
- **Playwright Chromium** for reference capture (`prepare`) and HTML verification (`verify`)

```bash
UV_PYTHON_PREFERENCE=only-managed uv sync --extra dev
uv run playwright install chromium
uv run fair-eval validate
```

---

## 3. How to Use `fair-eval`

### Quick Start (End-to-End)

Run the full pipeline (`validate -> prepare -> run -> verify -> judge -> report`) across all configured models and evaluations:

```bash
uv run fair-eval all
```

Run a filtered smoke test for specific model(s) and eval(s):

```bash
uv run fair-eval all \
  --models iceman-contributor-free-low \
  --evals arcade-games
```

Common subcommand options (pass after the subcommand, e.g., `fair-eval all --models ...`):

- `--config PATH` (default: `config/models.yaml`; all commands)
- `--evals-dir PATH` (default: `evals`; all commands)
- `--output-dir PATH` (default: `output`; all except `validate`)
- `--models SLUG1,SLUG2` (comma-separated model slugs; `run`, `verify`, `judge`, `report`, `all`)
- `--evals SLUG1,SLUG2` (comma-separated eval slugs; `prepare`, `run`, `verify`, `judge`, `report`, `all`)
- `--omp-bin PATH` (default: `omp`; `validate`, `run`, `judge`, `all`)
- `--concurrency N` (overrides `defaults.concurrency` / `defaults.judge_concurrency`; `run`, `judge`, `all`)
- `--no-sandbox` (disables OS-level Seatbelt sandbox; `validate`, `run`, `judge`, `all`)
- `--subset NAME`, `--tasks ID1,ID2`, `--sectors SEC1,SEC2` (suite task selection for `kind: "gdpval"`; `prepare`, `run`, `verify`, `judge`, `all`; `report` reflects the judged selection)

### Running Individual Stages

| Command | Key Options | Description |
| :--- | :--- | :--- |
| `uv run fair-eval validate` | `--config`, `--evals-dir`, `--omp-bin`, `--no-sandbox` | Check YAML configs, `omp models --json`, and Chromium. |
| `uv run fair-eval prepare` | `--evals`, `--force` | Capture `reference_urls` into `output/_references/`. |
| `uv run fair-eval run` | `--trial`, `--models`, `--evals`, `--concurrency`, `--force`, `--omp-bin`, `--no-sandbox` | Execute candidate `(model, eval)` runs. |
| `uv run fair-eval verify` | `--trial`, `--models`, `--evals`, `--force` | Verify HTML output and capture screenshots. |
| `uv run fair-eval judge` | `--trial`, `--models`, `--evals`, `--concurrency`, `--force`, `--omp-bin`, `--no-sandbox` | Score verified outputs with the blind Judge panel. |
| `uv run fair-eval report` | `--trial`, `--models`, `--evals` | Generate `summary.json`, `leaderboard.md`, and `report.html`. |
| `uv run fair-eval all` | `--trial`, `--models`, `--evals`, `--concurrency`, `--force`, `--omp-bin`, `--no-sandbox` | Run all stages end-to-end. |

### Trial Directories, Resuming & `--force`

- **Trial allocation**: `run` and `all` automatically allocate the next zero-padded 3-digit trial ID (`output/001`, `output/002`, ...) when `--trial` is omitted.
- **Default trial lookup**: `verify`, `judge`, and `report` target the highest-numbered existing trial when `--trial` is omitted.
- **Targeting a trial**: Pass `--trial 001` (or `--trial 1`, or `--trial latest`) to resume or inspect a specific trial.
- **Stage caching**:
  - `prepare` skips reference URLs whose 4 output files (`ref-<id>-meta.json`, `-viewport.png`, `-full.png`, `-text.txt`) already exist.
  - `run` skips pairs whose `.fair-eval/run.json` has `status == "ok"`.
  - `verify` skips pairs whose `.fair-eval/verify.json` has `mtime >= run.json mtime`.
  - `judge` caches each judge individually under `.fair-eval/judges/<judge-slug>.json` (validated by `mtime >= verify.json mtime`, `error is None`, and matching `(judge_model, judge_thinking)`). Partial failures or model/thinking changes automatically re-run only the affected judge(s); legacy single-judge `v1` `judge.json` caches remain compatible.
- Pass `--force` to ignore cached outputs and re-execute the selected stage(s).

### Output Directory Layout

```text
output/
├── _references/
│   └── <eval-slug>/              # Shared across trials; Judge-only (invisible to candidates)
│       ├── ref-<id>-viewport.png
│       ├── ref-<id>-full.png
│       ├── ref-<id>-text.txt
│       ├── ref-<id>-meta.json
│       └── manual_notes.md       # Optional manual notes (preserved by prepare, visible to Judge)
└── <trial-id>/                   # e.g., 001, 002
    ├── _reports/
    │   ├── summary.json
    │   ├── leaderboard.md
    │   └── report.html
    └── <model-slug>/
        └── <eval-slug>/
            ├── *.html            # Candidate artifacts generated in --cwd
            └── .fair-eval/       # Written only after omp finishes
                ├── run.json
                ├── omp-events.jsonl
                ├── stderr.log
                ├── session.jsonl
                ├── verify.json
                ├── screenshots/*.png
                ├── judges/
                │   └── <judge-slug>.json
                └── judge.json
```

---

## 4. How to Add Test Subjects (Candidate Models)

Test subjects are defined under `models:` in `config/models.yaml`.

### Step 1: Discover Available `omp` Model Selectors

List the models available in your `omp` environment and pick either the `selector` or `id` field:

```bash
omp models --json
```

### Step 2: Add Entries to `config/models.yaml`

Add one or more entries under `models:`. To compare multiple reasoning efforts of the same model, define separate entries with distinct `slug` values:

```yaml
defaults:
  max_time: "15m"      # Default timeout per candidate (seconds or '<num>[s|m|h]')
  max_cost: 2.0        # Default USD cost cap per candidate (> 0)
  concurrency: 2       # Concurrent candidate runs (>= 1)
  thinking: null       # Default thinking level if omitted on a model entry

models:
  - slug: "my-model-low"
    model: "provider/my-model"
    thinking: "low"
    description: "My Model (Low reasoning effort)"
  - slug: "my-model-high"
    model: "provider/my-model"
    thinking: "high"
    description: "My Model (High reasoning effort)"
```

#### Field Rules

- `slug` (required, unique): Lowercase identifier matching `^[a-z0-9][a-z0-9._-]*$` (used in directory names and `--models` filters).
- `model` (required): Valid `omp` model `selector` or `id`. Also pinned to `--smol`, `--slow`, and `--plan`.
- `thinking` (optional): Inherits `defaults.thinking` when omitted or `null`. Allowed values: `off`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, `auto` (when `null`, `--thinking` is not passed).
- `description` (optional): Human-readable description.

### Step 3: Validate the Updated Config

```bash
uv run fair-eval validate
```

### Step 4: Run the New Test Subjects

Run the new models in a fresh trial:

```bash
uv run fair-eval all --models my-model-low,my-model-high
```

Or append them into an existing trial (preserving previously completed models) and regenerate the combined leaderboard across all models in `config/models.yaml`:

```bash
uv run fair-eval all --trial 001 --models my-model-low,my-model-high
uv run fair-eval report --trial 001
```

### Sandbox Configuration

By default, `validate`, `run`, `judge`, and `all` enforce the macOS Seatbelt sandbox fail-closed. You can configure `sandbox:` in `config/models.yaml` if your `omp` provider needs extra paths or if you are running on a non-macOS host:

```yaml
sandbox:
  mode: "auto"            # "auto" (macOS Seatbelt, fail-closed) | "seatbelt" | "off"
  extra_read_paths: []    # Optional extra read-only paths (e.g., "~/.aws")
  extra_write_paths: []   # Optional extra writable paths (e.g., OAuth token refresh file)
```

---

## 5. How to Configure Multi-Model Judges

The Judge panel is configured in `config/models.yaml` using either a `judges:` list (1..N models) or the legacy single `judge:` block (mutually exclusive).

### Judge Requirements

Because `judge.py` evaluates rendered HTML visually and structurally, every configured judge model must:

1. Exist in `omp models --json` (matched by `selector` or `id`).
2. Support **multimodal / image inputs** (up to 8 candidate PNG screenshots and 2 reference viewport PNGs are attached via `@...`).
3. Support **`--output-schema` with `--output-schema-mode=strict`** and **`--tools=read`** (used to inspect `verify_summary.json`, `artifacts/`, and `references/`).

### Step 1: Configure `judges:` and `defaults.judge_concurrency` in `config/models.yaml`

Check available models with `omp models --json`, then configure `judges:` (or copy `config/models.yaml` to a custom file and pass `--config path/to/models.yaml`):

```yaml
defaults:
  max_time: "15m"
  max_cost: 2.0
  concurrency: 2
  judge_concurrency: 3   # Optional (defaults to defaults.concurrency); max concurrent judge runs

judges:
  - slug: "judge-alpha"  # Optional; derived from model/thinking if omitted (must be unique)
    model: "provider-a/judge-model-alpha"
    thinking: "high"     # Optional (default: "high"); valid levels or null
    max_time: "5m"       # Optional (default: "5m"); subprocess hard timeout adds +60s
    max_cost: 1.0        # Optional (default: 1.0); positive USD cap per candidate
  - slug: "judge-beta"
    model: "provider-b/judge-model-beta"
    thinking: "medium"
    max_time: "5m"
    max_cost: 1.0
  - slug: "judge-gamma"
    model: "provider-c/judge-model-gamma"
    thinking: "high"
    max_time: "5m"
    max_cost: 1.0
```

> **Legacy single-judge compatibility:** A single `judge:` mapping (`judge: { model: ..., thinking: ..., max_time: ..., max_cost: ... }`) remains fully supported and behaves as a 1-judge panel. Existing single-judge `v1` `.fair-eval/judge.json` caches remain compatible without re-running.

### Step 2: Validate the Judge Panel

```bash
uv run fair-eval validate
```

### Step 3: Score, Resume, or Update Judges Without Re-Running Candidates

You do **not** need to re-run `run` or `verify` when updating the judge panel or recovering from a partial failure:

```bash
uv run fair-eval judge --trial 001 --concurrency 3
uv run fair-eval report --trial 001
```

Pass `--force` only when you intentionally want to re-run already-valid judges:

```bash
uv run fair-eval judge --trial 001 --force
```

### Panel Scoring, Caching & Blind-Judging Mechanics

- **Mean + `±SD` aggregation**: Each judge scores the candidate independently; `judge.json` (`schema_version=2`) and `summary.json` (`schema_version=2`) record the panel mean (`weighted_total` / `avg_score`), population standard deviation (`score_std` / `avg_score_std`), and range (`score_spread`).
- **Strict all-or-nothing completeness**: Every judge in the panel must succeed (`error is None` and `weighted_total is not None`) for a `(model, eval)` pair to receive an aggregated score; if any judge fails, `weighted_total` is `None` and the pair is reported as `ERR (k/N failed)` rather than silently averaging a subset.
- **Automatic per-judge cache invalidation & selective resume**: Individual judge outputs live in `.fair-eval/judges/<judge-slug>.json`. Changing a judge's `(model, thinking)` invalidates only that judge's cache, and re-running `fair-eval judge` after a partial panel failure automatically resumes only the failed/missing judge(s) without `--force`.
- **Blind staging**: Each `(model, eval)` pair is staged in a fresh temporary directory with a randomized `Candidate-<hex>` label (candidate model slug and host paths are redacted from `verify_summary.json`), read-only `omp` tool access (`--tools=read`), isolated `--session-dir`, one automatic retry on subprocess/schema failure, and Python-side recomputation of `weighted_total` (0–100) from `eval.yaml` rubric weights.

---

## 6. Adding a New Evaluation Task

Each evaluation lives in `evals/<eval-slug>/` with two files:

- `evals/<eval-slug>/eval.yaml`
- `evals/<eval-slug>/prompt.md` (plain text/Markdown prompt sent verbatim to candidates)

Minimal `eval.yaml` example:

```yaml
slug: "my-eval" # Must match directory name and ^[a-z0-9][a-z0-9._-]*$
title: "My Custom Evaluation"
tools:
  - read
  - write
  - edit
  - bash
  - glob
  - grep
max_time: "15m" # Optional override of defaults.max_time
max_cost: 2.0   # Optional override of defaults.max_cost
reference_urls: [] # Optional list of {id, url, description} for `prepare`
verify:
  profile: "generic" # "arcade_games" | "data_chart" | "generic"
  expected_html_count: 1
  expected_keywords: []
  viewport:
    width: 1440
    height: 900
rubric: # Weights must sum to 100
  - id: "functionality"
    name: "Functionality"
    weight: 50
    description: "Core behavior works cleanly without errors."
  - id: "polish"
    name: "Visual Polish"
    weight: 50
    description: "Clear layout, typography, and usability."
```

Valid `tools` entries are: `read`, `edit`, `write`, `bash`, `grep`, `glob`, `find`, `eval`, `task`, `wait`, `todo`, `web_search`, `lsp`, `ast_edit`, `debug`, `ast_grep`.

---

## 7. Development & Testing

```bash
uv run pytest
uv run ruff check src tests
```

---

## 8. EvalAdapter & GDPval-AA Suite

`fair-eval` dispatches evaluation stages (`validate`, `prepare`, `run`, `verify`, `judge`) through `EvalAdapter` keyed by `eval.yaml` `kind`:

- `kind: "omp_html"` (default): single-task HTML/Playwright evaluations (`arcade-games`, `opencode-go-chart`).
- `kind: "gdpval"`: multi-task knowledge-work suite (`evals/gdpval/`) backed by [`openai/gdpval`](https://huggingface.co/datasets/openai/gdpval).

### Prerequisites & Environment

- Set `HF_HOME` before running `prepare` so the Hugging Face dataset snapshot is cached off the system volume:
  ```bash
  export HF_HOME=/Volumes/Samsung980/hf-home/
  ```
- Install LibreOffice (`soffice`) for Office-to-PDF/PNG rendering and Excel formula recalculation:
  ```bash
  brew install --cask libreoffice
  ```
- `fair-eval prepare --evals gdpval` builds `output/_datasets/gdpval/manifest.json`, extracts/renders judge-only gold references under `output/_references/gdpval/<task_id>/`, and provisions an isolated read-only Python toolchain (`~/Library/Caches/fair-eval/candidate-venv`) mounted read-only inside the Seatbelt sandbox.

### Subset & Task Filtering

By default `evals/gdpval/eval.yaml` runs `stratified-18` (9 sectors × 2 tasks = 18 tasks). Override selection on `prepare`, `run`, `verify`, `judge`, or `all` (while `report` reflects the judged selection):

```bash
# Default stratified-18 subset
uv run fair-eval all --evals gdpval

# Full 220-task benchmark or specific sectors/tasks
uv run fair-eval all --evals gdpval --subset full
uv run fair-eval all --evals gdpval --sectors "Finance and Insurance,Manufacturing"
uv run fair-eval run --evals gdpval --tasks 0ed38524-a4ad-405f-9dee-7b2252659aad
```
