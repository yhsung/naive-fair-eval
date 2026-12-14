# fair-eval Benchmark 系統設計規格書

- **日期**：2026-12-14
- **狀態**：待使用者審閱（Approved Design Summary 已確認，待最後規格書覆核）
- **專案路徑**：`/Volumes/Samsung970EVOPlus/dev-projects/fair-eval`
- **目標 CLI 工具**：`omp`（v19.5.1+）

---

## 1. 目標總覽與設計原則

`fair-eval` 是一個以 `omp`（Oh My Pi）為統一執行引擎的 LLM Evaluation Benchmark 系統，目的在於**公平、隔離、可重複、支援推理強度（`--thinking`）變體與多模態盲測評審**地評比不同模型在真實程式與前端視覺任務上的端對端表現。

### 核心設計原則
1. **嚴格無菌隔離（Sterile Isolation）**：受測模型執行時關閉本機個人設定（skills、rules、context files、extensions、LSP、prewalk），鎖定輔助模型角色（`--smol`、`--slow`、`--plan`）為同一受測模型，並依題目明確限制 `--tools` 白名單。
2. **工作目錄零汙染**：每個 `(model, evaluation)` 組合都在獨立的 `output/<trial-id>/<model-slug>/<eval-slug>/` 空目錄啟動（`<trial-id>` 為三位數補零單調遞增編號，例如 `001`、`002`）；評測中繼資料（`.fair-eval/`）僅在 `omp` 執行結束後寫入，避免受測模型窺探或受結構干擾。
3. **階段解耦與斷點續跑**：整個管線拆為 `validate` → `prepare` → `run` → `verify` → `judge` → `report`（並提供 `all` 一鍵串跑）。各階段以 JSON 與圖檔介面解耦，修改評分標準或報表樣式時可單獨重跑 `judge` 或 `report`，不重複消耗受測模型 token。
4. **可驗證與防幻覺**：針對需對照外部網站風格與即時數據的題目（如 Evaluation 2），於評分前由 `prepare` 擷取一次共用的 Reference 快照；評審階段採**嚴格盲測**並由 Python 端重算加權總分。

> 註：輸出目錄採用 `output/<trial-id>/<model-slug>/<eval-slug>/`（如 `output/001/<model-slug>/<eval-slug>/`），各 trial 報表置於 `output/<trial-id>/_reports/`，外部基準快照共用存放於 `output/_references/`。

---

## 2. 系統架構與模組劃分

### 2.1 Python 環境與相依套件
本專案採用 Python 3.12+，嚴格由 **`uv`** 管理虛擬環境與套件（`UV_PYTHON_PREFERENCE=only-managed`，不使用系統／Homebrew Python 直接安裝）：

- **Runtime 相依**：
  - `typer`：CLI 指令與參數解析
  - `pydantic>=2`：設定檔（YAML）與各階段 JSON 產物之強型別驗證
  - `pyyaml`：讀取 `models.yaml` 與 `eval.yaml`
  - `playwright`：無頭 Chromium 網頁擷取（`prepare`）與產物自動化驗收／截圖（`verify`）
  - `pillow`：白屏像素變異數檢查（pixel variance）與互動前後畫面差異比較（frame diff）
  - `jinja2`：產生獨立互動式 `report.html`
  - `rich`：終端機執行進度與摘要顯示
- **開發／測試相依**：
  - `pytest`、`pytest-asyncio`、`ruff`

### 2.2 專案目錄結構

```text
fair-eval/
├── .gitignore
├── pyproject.toml
├── config/
│   └── models.yaml                  # 受測模型矩陣（含 thinking 變體）、預設上限、Judge 設定
├── evals/
│   ├── arcade-games/                # Evaluation 1：Snake, 2048, Flappy Bird
│   │   ├── eval.yaml                # slug、工具白名單、驗收設定、rubric 權重
│   │   └── prompt.md                # 原始評測 prompt（純文字，免除 YAML 跳脫）
│   └── opencode-go-chart/           # Evaluation 2：Artificial Analysis 風格圖表
│       ├── eval.yaml                # 含 reference_urls 與驗收設定
│       └── prompt.md
├── src/
│   └── fair_eval/
│       ├── __init__.py
│       ├── cli.py                   # CLI 入口：validate / prepare / run / verify / judge / report / all
│       ├── config.py                # Pydantic schema、slug 合法性檢查、時間/路徑解析
│       ├── omp_runner.py            # 隔離執行 omp、--mode json 串流解析、雙層 timeout 與原子寫入
│       ├── prepare.py               # Stage 0：擷取外部 reference_urls 截圖與文字摘要
│       ├── verifier.py              # Stage 2：本機 HTTP server + Playwright 驗收與截圖
│       ├── judge.py                 # Stage 3：盲測暫存組裝、單一 Judge 評分與加權分數重算
│       └── reporter.py              # Stage 4：產出 summary.json、leaderboard.md、report.html
├── tests/
│   ├── test_config.py
│   ├── test_omp_runner.py
│   ├── test_judge.py
│   ├── test_reporter.py
│   └── test_e2e_pipeline.py
└── output/                          # 已列入 .gitignore 的評測產出根目錄
```

### 2.3 模組職責與檔案介面契約

| 模組 | 單一職責 | 輸入 | 輸出 |
| :--- | :--- | :--- | :--- |
| `cli.py` | 解析命令列參數、篩選 `(model, eval)` 矩陣、編排各階段執行 | CLI args, `config/models.yaml`, `evals/*` | 終端機執行摘要與對應退出碼 |
| `config.py` | 載入與驗證模型清單、Evaluation 定義、slug 安全性與權重總和 | `models.yaml`, `eval.yaml`, `prompt.md` | `BenchmarkConfig`, `EvalConfig` 物件 |
| `prepare.py` | 使用 Playwright 擷取 `reference_urls` 首屏／全頁截圖與文字摘要 | `EvalConfig.reference_urls` | `output/_references/<eval-slug>/*` |
| `omp_runner.py` | 在無菌環境下非同步併發呼叫 `omp` 並紀錄執行統計 | `ModelSpec`, `EvalConfig`, `trial_dir` | `output/<trial-id>/<model>/<slug>/*` + `.fair-eval/run.json`, `omp-events.jsonl`, `stderr.log`, `session.jsonl` |
| `verifier.py` | 透過本機隨機埠 HTTP server 載入 HTML、偵測錯誤、探測互動並截圖 | `output/<trial-id>/<model>/<slug>/*`, `EvalConfig.verify` | `.fair-eval/verify.json`, `.fair-eval/screenshots/*.png` |
| `judge.py` | 組裝盲測唯讀目錄並呼叫單一 Judge 模型以 `--output-schema` 評分 | 產物原始碼、`verify.json`、截圖、`output/_references` | `.fair-eval/judge.json` |
| `reporter.py` | 彙整矩陣結果產生排行榜與視覺對比畫廊 | 指定 trial 下所有組合的 `run.json`, `verify.json`, `judge.json` | `output/<trial-id>/_reports/{summary.json,leaderboard.md,report.html}` |

---

## 3. Output 目錄隔離與無汙染設計

```text
output/
├── _references/
│   └── <eval-slug>/                 # prepare 階段擷取的外部基準（跨 trial 共用，僅 Judge 可見，受測模型完全隔離）
│       ├── ref-01-viewport.png
│       ├── ref-01-full.png
│       ├── ref-01-text.txt
│       ├── ref-01-meta.json
│       └── manual_notes.md          # 可選：人工補充的基準說明（prepare 不會覆蓋）
└── <trial-id>/                      # 單調遞增三位數 trial 目錄（001, 002, ...）
    ├── _reports/
    │   ├── summary.json             # 該 trial 全矩陣結構化彙整
    │   ├── leaderboard.md           # Markdown 排行榜與費用／性價比摘要
    │   └── report.html              # 獨立互動式視覺對比畫廊
    └── <model-slug>/
        └── <eval-slug>/
            ├── *.html               # 受測模型於 --cwd 下產生的真實檔案（直接位於此層）
            └── .fair-eval/          # 僅在 omp 結束後才建立，不讓受測模型看到
                ├── run.json
                ├── omp-events.jsonl
                ├── stderr.log
                ├── session.jsonl
                ├── session.html     # 可選：由 omp --export 匯出
                ├── verify.json
                ├── screenshots/
                │   ├── <page-stem>-initial.png
                │   └── <page-stem>-after-input.png   # 或 -full.png / -hover.png
                └── judge.json
```

### 無汙染保證機制
1. **乾淨起點**：執行每個 `(model, eval)` 前，若非斷點續跑跳過，目標目錄 `output/<trial-id>/<model-slug>/<eval-slug>/` 必須先清空並建立為 100% 空目錄（在 `--force` 重跑時先清除該次組合目錄再重建）。
2. **Session 外置**：`omp` 執行期間的 `--session-dir` 指向系統暫存目錄（`tempfile.TemporaryDirectory`），避免執行過程中在 `output/<trial-id>/<model-slug>/<eval-slug>/` 出現 `.jsonl` 檔案。
3. **執行後搬移**：僅當 `omp` 子程序完全結束後，才建立 `.fair-eval/` 並寫入 `run.json`、`omp-events.jsonl`、`stderr.log` 與搬移 `session.jsonl`。
4. **靜態伺服器隔離**：Stage 2（`verify`）啟動本機 HTTP server 時，阻擋對 `.fair-eval/` 路徑的請求，確保只服務受測模型產生的檔案。

---

## 4. 設定檔與內建 Evaluation 規格

### 4.1 `config/models.yaml` Schema

```yaml
defaults:
  max_time: "15m"          # 支援秒數整數或 "10m" / "1h" 格式，傳給 omp --max-time
  max_cost: 2.0            # 單次 (model, eval) 執行費用上限（USD），傳給 omp --max-cost
  concurrency: 2           # 最大同時執行受測組合數
  thinking: null           # 預設思考深度：off | minimal | low | medium | high | xhigh | max | auto

judge:
  model: "anthropic/claude-opus-4-6"
  thinking: "high"
  max_time: "5m"
  max_cost: 1.0

models:
  - slug: "claude-sonnet-high"
    model: "anthropic/claude-sonnet-4-6"
    thinking: "high"
    description: "Claude Sonnet 4.6 (High thinking)"
  - slug: "claude-sonnet-low"
    model: "anthropic/claude-sonnet-4-6"
    thinking: "low"
    description: "Claude Sonnet 4.6 (Low thinking)"
```

#### 驗證規則（`config.py`）
- `models[].slug`、`eval.slug` 必須符合正則 `^[a-z0-9][a-z0-9._-]*$`，禁止 `/`、`..` 與空白，杜絕路徑穿越（Path Traversal）。
- `models` 陣列中不可出現重複的 `slug`（即使同一 `model` 對應多個 `thinking` 變體，也必須有各自獨立的 `slug`）。
- `thinking` 若非 `null`，必須屬於 `{"off", "minimal", "low", "medium", "high", "xhigh", "max", "auto"}`。
- `max_cost > 0`、`concurrency >= 1`。

### 4.2 `evals/<slug>/eval.yaml` Schema

```yaml
slug: "arcade-games"
title: "Arcade Games Trio (Snake, 2048, Flappy Bird)"
tools:
  - read
  - write
  - edit
  - bash
  - glob
  - grep
max_time: "15m"            # 可選，覆寫 models.yaml defaults.max_time
max_cost: 2.0              # 可選，覆寫 models.yaml defaults.max_cost
reference_urls: []         # 可選，供 prepare 擷取基準快照
verify:
  profile: "arcade_games"  # "arcade_games" | "data_chart" | "generic"
  expected_html_count: 3
  expected_keywords:
    - "snake"
    - "2048"
    - "flappy"
  viewport:
    width: 1440
    height: 900
rubric:
  - id: "completeness"
    name: "Completeness & Functionality"
    weight: 20
    description: "..."
  # rubric[].weight 加總必須嚴格等於 100
```

#### 驗證規則（`config.py`）
- `eval.slug` 必須與所在資料夾名稱一致，且符合 `^[a-z0-9][a-z0-9._-]*$`。
- `prompt.md` 必須存在且去除空白後不可為空。
- `tools` 不可為空，且每個工具名稱必須屬於合法 `omp` 工具名稱清單。
- `rubric` 不可為空，`rubric[].id` 不可重複，`sum(item.weight for item in rubric) == 100`。

### 4.3 內建 Evaluation 1：`evals/arcade-games/`

- **`evals/arcade-games/prompt.md`**（原文一字不改）：
  ```text
  write snake, 2048, flappy-bird in 3 different html separately, the game need to be addictive
  ```
- **`evals/arcade-games/eval.yaml`**：
  - `slug`: `"arcade-games"`
  - `tools`: `["read", "write", "edit", "bash", "glob", "grep"]`（純本機前端開發，禁止網路工具）
  - `verify`: `profile: "arcade_games"`, `expected_html_count: 3`, `expected_keywords: ["snake", "2048", "flappy"]`, `viewport: 1440x900`
  - `rubric`（總權重 100%）：
    - `completeness`（20%）：是否產出 3 個各自獨立可遊玩的 HTML（Snake、2048、Flappy Bird），且能正常啟動無重大 runtime error。
    - `game_mechanics`（30%）：核心遊戲規則正確性（蛇身碰撞／食物生成、2048 合併與結束判定、Flappy Bird 重力／管線碰撞）、操作手感與計分／重玩循環完整性。
    - `addictiveness_juice`（30%）：成癮度設計——難度推進曲線、連擊／加速或得分回饋、視覺粒子／動畫／Web Audio 音效手感（juice）、最高分記錄與一鍵快速重開。
    - `visual_craft`（20%）：介面排版清晰度、操作提示易讀性、配色與整體美術完成度。

### 4.4 內建 Evaluation 2：`evals/opencode-go-chart/`

- **`evals/opencode-go-chart/prompt.md`**（原文一字不改）：
  ```text
  依照
  https://artificialanalysis.ai/evaluations/artificial-analysis-intelligence-index?models=claude-fable-5-2-high%2Cgpt-6-2-astra-high%2Cgemini-4-carbon%2Cgemini-4-neon-high%2Cgpt-6-2-sol-high%2Cgemini-4-carbon-low%2Cclaude-fable-5-2-low%2Cclaude-opus-5-5-high%2Cgemini-4-hydrogen-high%2Cgpt-6-2-astra-low%2Cgemini-4-neon-low%2Cgpt-6-1-terra-high%2Cclaude-sonnet-5-5-high%2Cmuse-ember-1-1%2Cgpt-6-2-sol-low%2Cclaude-opus-5-5-low%2Cdeepseek-v4-1-flash-1017%2Cclaude-haiku-5-5-high%2Cgpt-6-1-terra-low%2Cqwen3-8-flash-next%2Cglm-5-3-flash%2Cgemini-4-hydrogen-low%2Cclaude-sonnet-5-5-low%2Ctencent-hy4-flash%2Cqwen4-35b-a3b-high%2Cgpt-6-luna-high%2Cclaude-haiku-5-5-low%2Cgpt-6-luna-low
  風格，把 https://opencode.ai/console/go opencode go model list 的 Intelligence Index vs. Cost per Task 圖畫出來，格式 HTML
  ```
- **`evals/opencode-go-chart/eval.yaml`**：
  - `slug`: `"opencode-go-chart"`
  - `tools`: `["read", "write", "edit", "bash", "glob", "grep", "web_search", "eval"]`（開放連網查詢資料與使用 `omp` 內建 `read` URL / `eval` 瀏覽器讀取網站）
  - `reference_urls`:
    1. `id: "artificial-analysis-style"`：`https://artificialanalysis.ai/evaluations/artificial-analysis-intelligence-index?models=claude-fable-5-2-high%2Cgpt-6-2-astra-high%2Cgemini-4-carbon%2Cgemini-4-neon-high%2Cgpt-6-2-sol-high%2Cgemini-4-carbon-low%2Cclaude-fable-5-2-low%2Cclaude-opus-5-5-high%2Cgemini-4-hydrogen-high%2Cgpt-6-2-astra-low%2Cgemini-4-neon-low%2Cgpt-6-1-terra-high%2Cclaude-sonnet-5-5-high%2Cmuse-ember-1-1%2Cgpt-6-2-sol-low%2Cclaude-opus-5-5-low%2Cdeepseek-v4-1-flash-1017%2Cclaude-haiku-5-5-high%2Cgpt-6-1-terra-low%2Cqwen3-8-flash-next%2Cglm-5-3-flash%2Cgemini-4-hydrogen-low%2Cclaude-sonnet-5-5-low%2Ctencent-hy4-flash%2Cqwen4-35b-a3b-high%2Cgpt-6-luna-high%2Cclaude-haiku-5-5-low%2Cgpt-6-luna-low`
    2. `id: "opencode-go-models"`：`https://opencode.ai/console/go`
  - `verify`: `profile: "data_chart"`, `expected_html_count: 1`, `viewport: 1440x900`
  - `rubric`（總權重 100%）：
    - `data_accuracy`（35%）：是否涵蓋 OpenCode Go 真實模型清單，且 Intelligence Index 與 Cost per Task 數值對齊基準快照或明確標示可驗證來源，避免捏造或錯配。
    - `aa_style_fidelity`（30%）：視覺風格對齊 Artificial Analysis（色彩體系、散點圖與 Pareto frontier 呈現、座標軸尺度與單位、圖例／字體／卡片式版面）。
    - `interactivity_ux`（20%）：互動體驗（hover tooltip 顯示完整模型與數值、篩選／對數切換或聚焦功能、標籤防重疊與響應式排版）。
    - `engineering_quality`（15%）：無 JS/console error、自包含可離線穩定載入、程式結構與細節完整度。

---

## 5. 各階段詳細設計與 CLI 介面

### 5.1 CLI 指令設計

入口指令：`uv run fair-eval <subcommand> [OPTIONS]`

- **子命令**：
  - `validate`：預檢設定檔、透過 `omp models --json` 檢查所有受測模型與 `judge.model` 是否存在、檢查 Playwright Chromium 是否可用。
  - `prepare`：為包含 `reference_urls` 的題目擷取外部基準快照至 `output/_references/<eval-slug>/`。
  - `run`：執行 `model × eval` 矩陣。
  - `verify`：對已完成的組合執行 Playwright 自動化驗收與截圖。
  - `judge`：對已驗收的組合執行盲測多模態評審。
  - `report`：彙整現有結果產出 `summary.json`、`leaderboard.md` 與 `report.html`。
  - `all`：依序執行 `validate` → `prepare` → `run` → `verify` → `judge` → `report`。
- **共用選項**：
  - `--models <slug1,slug2>`：僅執行指定的模型 slug（預設全部）
  - `--evals <slug1,slug2>`：僅執行指定的 evaluation slug（預設全部）
  - `--concurrency <N>`：覆寫 `defaults.concurrency`
  - `--force`：強制重跑已有 `status == "ok"` 結果的階段（預設斷點續跑跳過已成功項）
  - `--config <path>`：指定模型設定檔（預設 `config/models.yaml`）
  - `--evals-dir <path>`：指定題目目錄（預設 `evals/`）
  - `--output-dir <path>`：指定輸出根目錄（預設 `output/`）
  - `--trial <id|latest>`：指定 trial 編號（例如 `001` 或 `1`）或 `latest`；`run` / `all` 省略時自動配發下一個單調遞增 trial（`001`, `002`, ...），`verify` / `judge` / `report` 省略時預設指向最新既有 trial
  - `--omp-bin <path>`：指定 `omp` 執行檔路徑（預設 `"omp"`，便於測試注入 mock）

### 5.2 Stage 0：`prepare`（外部基準快照）

1. 掃描已選取的 `EvalConfig`，僅處理 `reference_urls` 非空的題目。
2. 檢查 `output/_references/<eval-slug>/`；若所有 URL 皆已存在對應截圖與 `meta.json` 且未指定 `--force`，則跳過重抓，確保同一輪或跨輪基準一致。
3. 使用 Playwright Chromium（`1440x900`）開啟每個 `url`：
   - 等待 `domcontentloaded`，再嘗試 `networkidle`（最長 15 秒 timeout，逾時不失敗而是繼續擷取），並額外等待 2 秒讓前端圖表渲染完成。
   - 儲存 `ref-<id>-viewport.png`、`ref-<id>-full.png`（`full_page=True`）、`ref-<id>-text.txt`（抽取 `document.body.innerText` 與表格／SVG text 節點摘要）與 `ref-<id>-meta.json`（URL、擷取時間、HTTP status、頁面標題、內容警告）。
4. **反爬蟲／驗證牆處理規範**：若頁面出現登入牆、Cloudflare/CAPTCHA 或 HTTP >= 400，**嚴禁進行任何自動化繞過**；程式只記錄 `warning` 至 `meta.json` 並保留當時畫面截圖，同時支援使用者手動於 `output/_references/<eval-slug>/` 放入 `manual_notes.md` 或補充截圖，後續 `judge` 會自動納入。

### 5.3 Stage 1：`run`（嚴格無菌執行 `omp`）

1. 以 `asyncio.Semaphore(concurrency)` 控制併發。
2. **斷點續跑檢查**：若 `output/<trial-id>/<model>/<slug>/.fair-eval/run.json` 存在且 `status == "ok"` 且未帶 `--force`，直接跳過（需配合 `--trial <id|latest>` 指定既有 trial，否則預設配發新 trial）。
3. **建立乾淨執行目錄**：建立（或 `--force` 時清空重建）`output/<trial-id>/<model-slug>/<eval-slug>/` 與系統暫存目錄 `tmp_session_dir`。
4. **組合隔離命令**（透過 `asyncio.create_subprocess_exec` 傳遞陣列參數，不經 shell 展開，且直接傳入 `prompt.md` 純文字內容而不暴露本機 `evals/` 路徑）：
   ```text
   <omp_bin> -p --mode json --auto-approve --no-pty --no-title
     --no-skills --no-rules --no-context-files --no-extensions --no-lsp
     --no-prewalk --no-judge --no-spotlight
     --no-tools --tools=<comma_joined_eval_tools>
     --model=<model.model>
     --smol=<model.model>
     --slow=<model.model>
     --plan=<model.model>
     [--thinking=<effective_thinking>]
     --max-time=<effective_max_time>
     --max-cost=<effective_max_cost>
     --cwd=<output_pair_dir>
     --session-dir=<tmp_session_dir>
     -- <prompt_text>
   ```
5. **雙層 Timeout 與事件串流收集**：
   - 解析 `effective_max_time` 為秒數（支援純數字或 `10m`/`1h`），外層 `asyncio.wait_for` 設為 `max_time_sec + 60s`；若超時先送 `SIGTERM`，等待 5 秒未結束再送 `SIGKILL`。
   - 逐行收集 stdout（`omp --mode json` JSONL 事件流）寫入 `.fair-eval/omp-events.jsonl`，stderr 寫入 `.fair-eval/stderr.log`。
   - 解析 JSONL 中累計的 token 用量（input / output / cache_read / cache_write）與花費（`cost_usd`）；解析邏輯採防禦性欄位查找，對未出現的統計欄位標記為 `null` 而非捏造 0。
6. **寫入 `run.json`**（僅在子程序結束後原子寫入 `.fair-eval/run.json`）：
   ```json
   {
     "schema_version": 1,
     "model_slug": "claude-sonnet-high",
     "model_id": "anthropic/claude-sonnet-4-6",
     "thinking": "high",
     "eval_slug": "arcade-games",
     "status": "ok",
     "exit_code": 0,
     "started_at": "2026-12-14T21:30:00+08:00",
     "finished_at": "2026-12-14T21:32:15+08:00",
     "duration_sec": 135.4,
     "usage": {
       "input_tokens": 12450,
       "output_tokens": 6820,
       "cache_read_tokens": 8000,
       "cache_write_tokens": 1200,
       "total_tokens": 28470
     },
     "cost_usd": 0.184,
     "files_created": ["snake.html", "2048.html", "flappy-bird.html"],
     "omp_version": "19.5.1",
     "command_args": ["..."],
     "error": null
   }
   ```
   - `status` 列舉：`"ok"`（`exit_code == 0`）、`"max_cost"`（`exit_code == 3`）、`"timeout"`（外層硬超時或明確 timeout）、`"error"`（其他非 0 結束）。

### 5.4 Stage 2：`verify`（Playwright 自動化驗收與截圖）

1. **前置條件**：僅對 `run.json` 存在（即使 `max_cost` / `timeout` 若有產出 `.html` 仍可檢查並標註）且尚未完成 `verify.json`（或帶 `--force`）的組合執行。
2. **動態 HTML 檔案發現**：
   - 遞迴掃描 `output/<trial-id>/<model>/<slug>/`（排除 `.fair-eval/`）的所有 `*.html` 檔案。
   - 若 `expected_keywords` 存在（例如 `["snake", "2048", "flappy"]`），依檔名、`<title>` 與文字內容進行比對，計算關鍵字覆蓋情況；不寫死特定檔名（例如 `flappy_bird.html` 與 `flappy.html` 皆能正確識別）。
3. **隔離本機靜態伺服器**：
   - 以 Python `http.server` 綁定 `127.0.0.1:0`（系統自動配置隨機可用埠），根目錄為 `output/<trial-id>/<model>/<slug>/`，並自訂 handler 對 `.fair-eval` 路徑直接回傳 `404`。
4. **通用瀏覽器檢查（每個發現的 HTML）**：
   - Viewport `1440x900` 載入頁面，收集 `console.error`、`pageerror`（未捕獲 JS 例外）與 `requestfailed` / 本機 `>=400` 回應。
   - 擷取 `<stem>-initial.png`。
   - **白屏偵測**：使用 `Pillow` 計算截圖灰階像素標準差（`stddev`）；若 `< 1.0` 且頁面 `document.body.innerText.trim()` 與 `<canvas>`/`<svg>` 皆為空，標記 `blank_screen: true`。
5. **Profile 專屬互動探測**：
   - **`arcade_games`**：
     - 偵測 `<canvas>` 或遊戲容器，嘗試點擊畫面中「Start / Play / 開始」按鈕或直接點擊 `<canvas>` 取得焦點。
     - 依序送出 `ArrowRight`、`ArrowDown`、`Space` 鍵（間隔 150ms），再等 400ms。
     - 擷取 `<stem>-after-input.png`，用 Pillow 計算與 `initial.png` 的像素差異比例，判斷互動後是否有畫面變化且無新 `pageerror`。
   - **`data_chart`**：
     - 統計 `<svg>`、`<canvas>`、可見文字標籤節點數量與圖表 bounding box 尺寸。
     - 擷取 `<stem>-full.png`（`full_page=True`）。
     - 在圖表繪圖區中心與四分位座標移動滑鼠觸發 hover，偵測 DOM 新增或變化的 tooltip 浮層，擷取 `<stem>-hover.png`。
   - **`generic`**：僅執行通用檢查與截圖。
6. **輸出 `.fair-eval/verify.json`**：
   ```json
   {
     "schema_version": 1,
     "profile": "arcade_games",
     "verified_at": "2026-12-14T21:35:00+08:00",
     "expected_html_count": 3,
     "found_html_count": 3,
     "keyword_matches": {"snake": "snake.html", "2048": "2048.html", "flappy": "flappy-bird.html"},
     "passed": true,
     "summary_errors": [],
     "pages": [
       {
         "path": "snake.html",
         "title": "Neon Snake",
         "console_errors": [],
         "page_errors": [],
         "failed_requests": [],
         "blank_screen": false,
         "dom_metrics": {"canvas_count": 1, "svg_count": 0, "text_length": 240},
         "interaction_diff_ratio": 0.042,
         "screenshots": {
           "initial": ".fair-eval/screenshots/snake-initial.png",
           "after_input": ".fair-eval/screenshots/snake-after-input.png"
         }
       }
     ]
   }
   ```
   - `passed` 判定原則：`found_html_count >= expected_html_count`、關鍵字全數命中（若有設定）、所有頁面皆無 `page_errors` 與 `blank_screen`，且本地資源無 404。

### 5.5 Stage 3：`judge`（盲測多模態單一評審）

1. **嚴格盲測機制（Anti-Leakage）**：
   - 為每個待評組合產生獨立隨機匿名 ID（如 `Candidate-7a9c2e1f`），於系統暫存目錄建立唯讀 Staging 目錄。
   - **絕對禁止出現於 Judge 輸入的資訊**：`model_slug`、`model_id`、`thinking`、原資料夾路徑（含 `<model-slug>` 名稱）、`session.jsonl`、`omp-events.jsonl` 與 `cost_usd`。
   - Staging 目錄僅放入：
     - `artifacts/`：受測產出的 HTML 等程式碼檔案（若單檔過大，保留完整核心或註明截斷行數）
     - `screenshots/`：Stage 2 拍下的 PNG 截圖（檔名改為匿名編號如 `shot-01.png`）
     - `verify_summary.json`：去識別化的 `verify.json`（僅保留驗收結果與錯誤，移除本機絕對路徑）
     - `references/`（若題目有 `reference_urls`）：從 `output/_references/<eval-slug>/` 複製的基準截圖、文字摘要與 `manual_notes.md`
2. **結構化輸出 Schema（`--output-schema`）**：
   - 依該題 `EvalConfig.rubric` 動態產生 JSON Schema，要求 Judge 回傳：
     - `candidate_id`（必須回填匿名 ID）
     - `scores`（陣列，每項包含 `criterion_id`、`score` 1–10 整數或 0.5 步進、`evidence` 具體引用截圖或程式碼現象）
     - `strengths`（字串陣列）
     - `weaknesses`（字串陣列）
     - `overall_comment`（精簡總評）
3. **隔離呼叫 Judge `omp`**：
   ```text
   <omp_bin> -p --mode json --auto-approve --no-pty --no-title
     --no-skills --no-rules --no-context-files --no-extensions --no-lsp
     --no-prewalk --no-judge --no-spotlight
     --no-tools --tools=read
     --model=<judge.model>
     --smol=<judge.model>
     --slow=<judge.model>
     --plan=<judge.model>
     [--thinking=<judge.thinking>]
     --max-time=<judge.max_time>
     --max-cost=<judge.max_cost>
     --output-schema=<schema_path>
     --output-schema-mode=strict
     --cwd=<staging_dir>
     --session-dir=<tmp_judge_session_dir>
     -- @screenshots/shot-01.png ... [@references/ref-01-viewport.png ...] <judge_prompt>
   ```
   - 若 Judge 產生工具呼叫違反或 schema 嚴格模式失敗（exit code 4）或暫時性錯誤，自動重試 1 次。
   - 若個別評審圖片數量過多，優先附關鍵截圖（每頁 `initial` + 互動/hover + 基準圖），其餘檔案可由 Judge 用受限 `read` 工具檢視 `artifacts/` 與 `verify_summary.json`。
4. **Python 端加權算術重算**：
   - 不採用 LLM 自行計算的總分；Python 讀取 `scores` 後，驗證每個 `criterion_id` 皆存在且分數落於 `[1.0, 10.0]`，依公式重算 0–100 分制總分：
     $$\text{weighted\_total} = \sum_{i} \left(\frac{\text{score}_i}{10.0} \times \text{weight}_i\right)$$
5. **輸出 `.fair-eval/judge.json`**：
   ```json
   {
     "schema_version": 1,
     "judge_model": "anthropic/claude-opus-4-6",
     "judge_thinking": "high",
     "candidate_id": "Candidate-7a9c2e1f",
     "judged_at": "2026-12-14T21:40:00+08:00",
     "judge_cost_usd": 0.095,
     "scores": [
       {"criterion_id": "completeness", "weight": 20, "score": 9.0, "evidence": "..."}
     ],
     "weighted_total": 84.5,
     "strengths": ["..."],
     "weaknesses": ["..."],
     "overall_comment": "..."
   }
   ```

### 5.6 Stage 4：`report`（排行榜與視覺對比畫廊）

彙整 `output/<trial-id>/<model-slug>/<eval-slug>/` 下的 `run.json`、`verify.json`、`judge.json`，產出三份檔案至 `output/<trial-id>/_reports/`：

1. **`output/<trial-id>/_reports/summary.json`**：包含執行時間、設定摘要、各模型跨題目平均分與總花費、以及所有 `(model, eval)` 明細。
2. **`output/<trial-id>/_reports/leaderboard.md`**：
   - **總排行榜表**：Model Slug、Thinking、平均加權分、各 Eval 分數、驗收通過率、總耗時（s）、總花費（USD）、性價比（Score / $）。
   - **分題明細表與失敗／異常紀錄**：清楚標示 `timeout`、`max_cost`、`error` 或未執行項目。
3. **`output/<trial-id>/_reports/report.html`**：
   - 單檔自包含 HTML（使用內嵌 CSS/JS 與 SVG，無外部 CDN 依賴，離線直接開啟可用）。
   - **Quality vs. Cost 散點圖**（內嵌互動 SVG，顯示各模型平均得分與總花費位置）。
   - **並排視覺畫廊**：依 Evaluation 分頁顯示所有模型的 `initial`／互動／hover 截圖縮圖，點擊可放大檢視，並提供直接相對路徑連結（`../<model-slug>/<eval-slug>/<file>.html`）讓使用者一鍵在瀏覽器打開原遊戲或圖表親自體驗。
   - **可展開評審詳情**：顯示分項分數長條圖、Judge 具體佐證與優缺點、以及 `verify.json` 捕捉到的 JS console/page errors。

---

## 6. 錯誤處理、防呆與安全性

1. **Pre-flight `validate`**：
   - 執行 `omp models --json` 解析本機可用模型清單，核對 `models[].model` 與 `judge.model` 是否可解析；若找不到模型立即中止並提示最接近的名稱，避免開跑後才失敗。
   - 檢查 `playwright` Chromium binary 是否已安裝（缺失時明確提示執行 `uv run playwright install chromium`）。
2. **單點失敗隔離（Matrix Resilience）**：
   - 任一 `(model, eval)` 發生超時、`max_cost`（exit 3）或執行例外時，只記錄該組合的失敗狀態並繼續執行其餘組合。
   - 若 `run` 失敗且目錄內沒有任何 `.html` 產物，後續 `verify` 與 `judge` 自動標記為 `skipped`（分數記 0 或 N/A 並於報表區分），不阻斷整體 `report`。
3. **雙層 Timeout 防護**：
   - 內層：`omp --max-time=<t>` 由 `omp` 主動收斂。
   - 外層：Python `asyncio.wait_for(..., timeout=t_sec + 60)` 防止子程序因工具或事件迴圈卡死。
4. **原子寫入（Atomic Write）**：
   - 所有 `.json` 與報告寫入皆先寫至同目錄暫存檔（`.tmp-<pid>`）並 `fsync` 後再 `os.replace()` 覆蓋目標檔，確保 Ctrl+C 中斷不會留下半截損毀的 JSON。
5. **斷點續跑語意**：
   - `run`、`verify`、`judge` 預設檢查對應產物狀態：`run` 在 `status == "ok"` 時跳過；`verify` 在 `verify.json` 存在且時間晚於 `run.json` 時跳過；`judge` 在 `judge.json` 存在且時間晚於 `verify.json` 時跳過。失敗的組合下次執行會自動補跑；加上 `--force` 則強制重跑指定範圍。
6. **路徑與內容安全**：
   - 嚴格檢查 `slug` 格式與 `Path.resolve()` 邊界，防止設定檔誤寫導致清空非 `output/` 內的目錄。
   - `report.html` 內所有模型產出之文字、錯誤訊息與評語皆透過 Jinja2 autoescape（HTML escaping）防止 XSS。

---

## 7. 測試策略與驗證計畫

### 7.1 離線單元測試（零 LLM token 成本）
- `tests/test_config.py`：驗證合法與非法 `models.yaml`／`eval.yaml`（重複 slug、路徑穿越 slug、rubric 權重非 100、無效 thinking 等級、時間字串解析）。
- `tests/test_omp_runner.py`：驗證隔離命令參數組裝（必含所有 `--no-*`、`--tools=` 白名單、`--smol/--slow/--plan` 與 `--model` 一致）、JSONL 事件流 token/cost 解析、exit code 3 (`max_cost`) 與 timeout 處理。
- `tests/test_judge.py`：驗證盲測 Staging 目錄與 prompt **絕對不含**受測模型 `slug`／`model_id`／`cost`、JSON schema 動態組裝、以及 Python 端加權分數重算邏輯。
- `tests/test_reporter.py`：驗證多模型排序、缺漏或失敗項目的降級顯示、XSS escaping 與產出檔案完整性。

### 7.2 本地端對端整合測試（Mock `omp` + 真實 Playwright，零 LLM token 成本）
- `tests/test_e2e_pipeline.py`：
  - 建立一支可執行的 Mock `omp` 測試腳本（透過 `--omp-bin` 注入），依指令參數模擬兩種角色：
    - 受測模式：針對模型 A 寫出正常的 3 個 HTML 遊戲或圖表，針對模型 B 寫出會拋出 `ReferenceError` 或白屏的 HTML，並吐出模擬的 `--mode json` JSONL 事件流。
    - Judge 模式：驗證收到的 `--cwd` 不含模型身分洩漏，並回傳符合 `--output-schema` 的模擬 JSON 結果。
  - 執行完整 `prepare`（對本機 fixture 測試頁）→ `run` → `verify` → `judge` → `report`，驗證真實 Chromium 截圖生成、JS error 與白屏偵測正確、斷點續跑跳過與 `--force` 覆寫行為，以及 `report.html` 正確產生。

### 7.3 實作完成後實機煙霧測試（Live Smoke Test）
- 使用 1 個快速且低成本的可用模型對單一 eval 執行實機測試，確認與本機 `omp v19.5.1` 真實 `--mode json` 事件結構、`--output-schema` 輸出欄位（如 `yield` 工具事件）以及花費統計完全對齊。
