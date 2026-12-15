# fair-eval 多模型評審（Multi-Model Judge Panel）設計規格書

- **日期**：2026-12-15
- **狀態**：待使用者審閱
- **專案路徑**：`/Volumes/Samsung970EVOPlus/dev-projects/fair-eval`
- **範圍**：實作支援 1..N（典型 3 位）評審模型的機制；保留既有 `config/models.yaml` 模型內容不變（僅於 `README.md` 提供 3 模型設定範例）。

---

## 1. 問題定義與設計目標

### 1.1 現況缺口
目前 `fair-eval` 的評審階段（`judge`）僅支援單一 `judge` 模型配置，並存在以下限制：

1. **單點偏見與評分波動**：單一評審模型容易受到自身風格偏好、自我偏好（self-bias）或隨機採樣波動影響，缺乏跨模型交叉校準與分歧度量化指標。
2. **循序執行耗時**：`judge_matrix()` 目前以巢狀迴圈循序呼叫 `judge_candidate()`；若擴充為 3 位評審模型，總評審次數為原本 3 倍（例如 20 個受測模型 × 2 題 = 120 次呼叫），純循序執行會大幅拉長等待時間。
3. **快取不會隨評審設定自動失效**：`judge_candidate()` 僅比對 `.fair-eval/judge.json` 與 `verify.json` 的 `mtime` 及 `error is None`。更換 `judge.model` 或調整 `judge.thinking` 時，若未手動加上 `--force`，系統會直接沿用舊評審分數；此外，部分評審失敗時缺乏個別補跑能力，只能整組重跑。

### 1.2 核心設計目標
1. **多評審設定支援與向後相容**：新增頂層 `judges:` 清單以支援 1..N（典型 3 位）評審模型，同時保留既有單一 `judge:` 設定寫法與內部正規化介面。
2. **算術平均計分與分歧度量化**：各 rubric 面向與總分一律採用算術平均（Mean），並同步計算評審間的母體標準差（`pstdev`）與全距（`score_spread`）。
3. **嚴格齊全才計分（All-or-nothing）**：唯有設定清單中的所有評審皆成功產出有效評分時，才輸出正式總分；任一評審失敗或超時即標記整體錯誤，確保排行榜上每位候選人的評審基準完全一致。
4. **個別評審獨立快取與自動失效補跑**：每位評審結果獨立寫入 `.fair-eval/judges/<judge-slug>.json`，並記錄 `(judge_model, judge_thinking)`；重跑 `fair-eval judge` 時自動僅補跑缺漏、失敗或設定已變更的評審，無需人工介入或重跑已成功的評審。
5. **可控併發與沙盒隔離**：`judge_matrix()` 透過單一 `asyncio.Semaphore` 統一控管 `(models × evals × judges)` 矩陣併發數，且每次評審呼叫皆維持獨立的唯讀 Seatbelt 沙盒工作區與隨機 `Candidate-<hex>` 匿名標記。
6. **極簡報表與既有 trial 相容**：`leaderboard.md` 與 `report.html` 總表與卡片僅呈現平均分與 `±SD`，個別評審細節完整保留在 `judge.json` 與 `summary.json`；既有 v1 單評審產物（如 `output/001`、`output/002`）可免重跑直接讀取產生報表與命中快取。

---

## 2. 設定檔 Schema 與驗證（`src/fair_eval/config.py`、`src/fair_eval/omp_runner.py`）

### 2.1 `DefaultsConfig` 與評審併發度解析
在 `src/fair_eval/config.py` 的 `DefaultsConfig` 新增選填欄位：

```python
class DefaultsConfig(BaseModel):
    max_time: int | str = "15m"
    max_cost: float = 2.0
    concurrency: int = 2
    judge_concurrency: int | None = None
    thinking: str | None = None
```

- 驗證規則：`judge_concurrency` 若非 `None`，必須 `>= 1`（否則拋出 `ValueError("judge_concurrency must be >= 1")`）。
- 新增輔助函式 `effective_judge_concurrency(defaults: DefaultsConfig, override: int | None = None) -> int`：
  1. 若 `override is not None`：檢查 `override >= 1`（否則拋出 `ValueError("concurrency must be >= 1")`）並回傳 `override`。
  2. 否則若 `defaults.judge_concurrency is not None`：回傳 `defaults.judge_concurrency`。
  3. 否則回傳 `defaults.concurrency`。

### 2.2 `JudgeConfig` 與確定性 Slug 推導規則
擴充 `JudgeConfig`，新增選填的 `slug` 欄位（與 `ModelSpec.slug` 採用相同格式驗證）：

```python
class JudgeConfig(BaseModel):
    slug: str | None = None
    model: str
    thinking: str | None = "high"
    max_time: int | str = "5m"
    max_cost: float = 1.0
```

- `slug` 顯式指定時，透過 `_validate_slug()` 檢查須符合 `^[a-z0-9][a-z0-9._-]*$`。
- 省略 `slug` 時，依以下確定性規則自動推導 `_derive_judge_slug(model: str, thinking: str | None, *, include_thinking: bool = False) -> str`：
  1. 取 `model.split("/")[-1].strip().lower()`。
  2. 將連續非 `[a-z0-9._-]` 的字元序列替換為單一 `"-"`，並去除開頭與結尾非 `[a-z0-9]` 的字元；若結果為空字串則回退為 `"judge"`。
  3. 若 `include_thinking=True`，於尾端加上 `f"-{thinking or 'default'}"`（確保符合 `SLUG_REGEX`）。
- 碰撞消解演算法（於 `BenchmarkConfig` 的 `model_validator` 執行）：
  1. 先為所有省略 `slug` 的評審以 `include_thinking=False` 計算初步 slug；已顯式指定 `slug` 者維持原值。
  2. 統計所有初步 slug 的出現次數。若無任何重複，直接使用此組 slug。
  3. 若偵測到重複 slug，**僅針對出現重複且使用者未顯式指定 `slug` 的項目**，改以 `include_thinking=True` 重新計算 slug。
  4. 再次檢查全部解析後的 `slug` 是否皆唯一且非空；若仍有重複（例如相同 `model` 與相同 `thinking` 且未指定不同 `slug`，或與顯式 `slug` 相撞），拋出 `ValueError(f"Duplicate judge slug: {slug!r}; specify explicit unique slug")`。

### 2.3 `BenchmarkConfig` 多評審欄位與統一介面
調整 `BenchmarkConfig` 接受單一 `judge:` 或清單 `judges:`（二擇一）：

```python
class BenchmarkConfig(BaseModel):
    defaults: DefaultsConfig = Field(default_factory=DefaultsConfig)
    judge: JudgeConfig | None = None
    judges: list[JudgeConfig] | None = None
    models: list[ModelSpec]
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
```

- **互斥與非空驗證**：
  - 若 `self.judge is not None` 且 `self.judges is not None`：拋出 `ValueError("Configure either 'judge' or 'judges', not both")`。
  - 若 `self.judge is None` 且 `self.judges is None`：拋出 `ValueError("Either 'judge' or 'judges' must be configured")`。
  - 若 `self.judges is not None` 且 `len(self.judges) == 0`：拋出 `ValueError("judges list must not be empty")`。
  - 執行 2.2 節的 slug 推導與重複檢查，並將解析完成之確定清單快取供 `effective_judges` 使用（確保回傳的每筆 `JudgeConfig` 其 `slug` 皆為非空 `str`）。
- **統一屬性**：
  - `@property def effective_judges(self) -> list[JudgeConfig]`：對外一律回傳已填入確定 `slug` 的評審清單（舊版 `judge:` 正規化為長度 1 的清單），讓 `omp_runner.py`、`judge.py`、`reporter.py` 不需各自判斷兩種設定格式。

### 2.4 設定檔範例（`config/models.yaml`）

**新版多模型評審（推薦 3 模型設定）**：

```yaml
defaults:
  max_time: "15m"
  max_cost: 2.0
  concurrency: 2
  judge_concurrency: 3   # 選填；未設定時沿用 defaults.concurrency
  thinking: null

judges:
  - slug: "judge-a"      # 選填；省略時依 model（必要時含 thinking）推導
    model: "provider-a/model-1"
    thinking: "high"
    max_time: "5m"
    max_cost: 10.0
  - slug: "judge-b"
    model: "provider-b/model-2"
    thinking: "medium"
    max_time: "5m"
    max_cost: 5.0
  - slug: "judge-c"
    model: "provider-c/model-3"
    thinking: "high"
    max_time: "5m"
    max_cost: 5.0
```

**舊版單一評審（完全向後相容）**：

```yaml
judge:
  model: "muse-spark-1.3-contributor"
  thinking: "high"
  max_time: "5m"
  max_cost: 10.0
```

### 2.5 `omp` 目錄驗證（`src/fair_eval/omp_runner.py`）
`validate_omp_models()` 改為遍歷 `config.effective_judges`：
- 將原本單一 `("judge", config.judge.model, config.judge.thinking)` 改為對每位 `j` 加入 `(f"judge:{j.slug}", j.model, j.thinking)`。
- 逐一驗證每位評審模型是否存在於 `omp models --json` 的 `selector` 或 `id` 中，並檢查其 `thinking` 是否屬於該模型 catalog 支援的等級（不符時輸出 warning）。

---

## 3. 資料模型與檔案佈局（`src/fair_eval/judge.py`）

### 3.1 產物目錄佈局
每個 `(model, eval)` 候選目錄下的 `.fair-eval/` 維持向後相容結構，並新增 `judges/` 子目錄存放個別評審快取：

```text
output/<trial-id>/<model-slug>/<eval-slug>/
├── *.html
└── .fair-eval/
    ├── run.json
    ├── omp-events.jsonl
    ├── stderr.log
    ├── session.jsonl
    ├── verify.json
    ├── screenshots/*.png
    ├── judges/                       # 新增：每位評審獨立快取檔
    │   ├── <judge-slug-1>.json       # SingleJudgeResult (schema_version=1)
    │   ├── <judge-slug-2>.json
    │   └── <judge-slug-3>.json
    └── judge.json                    # 彙總檔：JudgeResult (schema_version=2)
```

- 各評審工作只寫入自己專屬的 `.fair-eval/judges/<judge-slug>.json`，完全消除多評審併發時的寫入競爭與鎖需求。
- `.fair-eval/judge.json` 僅在該 `(model, eval)` 的所有評審執行／快取讀取結束後，統一由彙總函式原子寫入一次。

### 3.2 Pydantic 資料模型定義

```python
class CriterionScore(BaseModel):
    criterion_id: str
    weight: int
    score: float
    evidence: str


class AggregatedCriterionScore(BaseModel):
    criterion_id: str
    weight: int
    score: float
    score_std: float = 0.0
    score_spread: float = 0.0
    evidence: str = ""


class SingleJudgeResult(BaseModel):
    schema_version: int = 1
    judge_slug: str
    judge_model: str
    judge_thinking: str | None = None
    candidate_id: str
    judged_at: str
    judge_cost_usd: float | None = None
    scores: list[CriterionScore]
    weighted_total: float | None = None
    strengths: list[str]
    weaknesses: list[str]
    overall_comment: str
    error: str | None = None
    sandbox_backend: str | None = None


class JudgeResult(BaseModel):
    schema_version: int = 2
    judged_at: str
    judge_count: int
    judges: list[SingleJudgeResult]
    judge_cost_usd: float | None = None
    skipped: bool = False
    skip_reason: str | None = None
    scores: list[AggregatedCriterionScore]
    weighted_total: float | None = None
    score_std: float | None = None
    score_spread: float | None = None
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    overall_comment: str = ""
    error: str | None = None
```

欄位說明：
- `SingleJudgeResult` 保留原本單一評審產出的完整結構化資訊（含各面向分數與證據、強弱項、總評、成本、沙盒後端與錯誤），確保多評審時每位評審的推理軌跡皆可事後稽核。
- `JudgeResult` 作為 `judge.json`（v2）的彙總結構，儲存評審團總人數 `judge_count`、所有 `judges` 明細、彙總總分 `weighted_total`、分歧度 `score_std` 與 `score_spread`、各面向平均與分歧度 `scores`，以及全體成本 `judge_cost_usd`。

---

## 4. 執行流程、併發控制、快取與彙總演算法（`src/fair_eval/judge.py`）

### 4.1 併發控制與沙盒隔離
1. `judge_matrix()` 簽章擴充為：
   ```python
   async def judge_matrix(
       config: BenchmarkConfig,
       models: list[ModelSpec],
       evals: list[EvalConfig],
       output_dir: Path,
       omp_bin: str = "omp",
       force: bool = False,
       references_root: Path | None = None,
       *,
       concurrency: int | None = None,
       sandbox: SandboxBackend | None = None,
       sandbox_cfg: SandboxConfig | None = None,
       deny_paths: Sequence[Path] = (),
   ) -> list[tuple[str, str, JudgeResult, bool]]:
   ```
2. `judge_matrix()` 先呼叫 `backend.check_available()` 進行一次 Fail-closed 沙盒探針，接著建立單一 `asyncio.Semaphore(effective_judge_concurrency(config.defaults, concurrency))`，並以 `asyncio.gather()` 同時排程所有 `(model, eval)` 任務（結果清單維持輸入的 `(models, evals)` 順序）。
3. 每個 `(model, eval)` 任務內的 `M` 位評審同步透過同一支共用 `Semaphore` 競爭執行槽位（確保總平行 `omp` 評審子程序數絕不超過上限）。
4. 單一評審執行函式 `_run_single_judge()` 在取得 `Semaphore` 後，獨立建立：
   - 專屬 `sandbox_workspace("judge")` 暫存目錄
   - 專屬隨機匿名標籤 `Candidate-<uuid4().hex[:8]>`（避免不同評審間共享任何識別資訊）
   - 唯讀 `staging_dir`（複製候選產物、匿名化截圖、去識別化 `verify_summary.json` 與 `references/`）
   - 嚴格 JSON Schema 檔 `schema.json` 與唯讀 `SandboxSpec(work_writable=False)`
5. 沿用既有最多 2 次嘗試（1 次自動重試）與 `_kill_process_group()` 超時／中斷清理機制，完成後原子寫入 `.fair-eval/judges/<judge-slug>.json`。

### 4.2 前置短路（Short-circuit）
進入實際評審排程前，`judge_candidate()` 先執行兩段前置檢查：
1. **`verify.json` 不存在**：
   直接回傳（不寫入 `judge.json`）：
   - `skipped=True`、`skip_reason="verify.json missing"`、`weighted_total=None`、`judge_count=len(judge_cfgs)`、`judges=[]`、`scores=[]`、`overall_comment="Skipped because verification did not run."`，`was_skipped=True`。
2. **`verify_res.skipped` 為真或 `verify_res.found_html_count == 0`**：
   直接原子寫出 `judge.json`（不啟動任何評審子程序，不寫 `judges/`）：
   - `skipped=True`、`skip_reason=verify_res.skip_reason or "No HTML artifacts to judge"`、`weighted_total=0.0`、`score_std=0.0`、`score_spread=0.0`、`judge_count=len(judge_cfgs)`、`judges=[]`、`scores=[]`、`weaknesses=["No HTML artifacts produced"]`、`overall_comment="Candidate produced no verifiable HTML output."`，回傳 `(skipped_res, False)`。

### 4.3 快取命中與自動失效規則

#### A. 舊版 v1 單評審相容快取（免重跑既有 trial）
當同時滿足以下全部條件時，直接將既有的 v1 `.fair-eval/judge.json` 包裝為 v2 `JudgeResult` 並回傳 `(wrapped_result, True)`（不重跑也不覆寫既有檔案）：
1. 現行設定僅有 1 位評審（`len(judge_cfgs) == 1`）。
2. `not force`。
3. `.fair-eval/judges/<slug>.json` 尚未存在。
4. `.fair-eval/judge.json` 存在、解析後 `schema_version == 1`（或無 `schema_version` 欄且具頂層 `judge_model`）。
5. `judge.json` 的 `mtime >= verify.json mtime`。
6. `error is None`、`not skipped`、`weighted_total is not None`。
7. `judge_model == judge_cfg.model` 且 `judge_thinking == judge_cfg.thinking`。

#### B. 個別評審快取（`.fair-eval/judges/<judge-slug>.json`）
對每位評審 `judge_cfg`，檢查 `.fair-eval/judges/<judge_cfg.slug>.json` 是否可複用；必須同時滿足以下全部條件才視為快取命中：
1. `not force`。
2. 檔案存在且 `stat().st_mtime >= verify_json_path.stat().st_mtime`。
3. 成功以 `SingleJudgeResult.model_validate_json()` 解析。
4. `existing.error is None` 且 `existing.weighted_total is not None`。
5. `existing.judge_model == judge_cfg.model` 且 `existing.judge_thinking == judge_cfg.thinking`。

快取未命中（含檔案毀損、先前失敗 `error is not None`、或切換了模型／thinking）時，僅重新執行該評審並覆寫 `.fair-eval/judges/<judge_cfg.slug>.json`，其餘已命中快取的評審直接複用。

#### C. 彙總檔（`.fair-eval/judge.json`）重建條件
當所有 `M` 位評審皆完成（命中快取或本次新執行）後，判斷是否需要重新寫出 `.fair-eval/judge.json`：
- 若「有任何 1 位評審本次實際執行」，**或**
- 現有 `.fair-eval/judge.json` 不存在／無法解析／`schema_version != 2`／`mtime < verify.json mtime`／其中的 `[(j.judge_slug, j.judge_model, j.judge_thinking) for j in existing.judges]` 與現行 `[(c.slug, c.model, c.thinking) for c in judge_cfgs]` 不完全一致：
  → 呼叫 `aggregate_judge_results()` 重新彙總並原子寫出 `.fair-eval/judge.json`，回傳 `(result, False)`。
- 否則（全部評審命中快取且現有 v2 `judge.json` 與設定一致）：
  → 直接回傳既有的 `JudgeResult`，`was_skipped=True`。

### 4.4 彙總數學與嚴格齊全規則（`aggregate_judge_results`）
設現行評審清單長度為 `M = len(judge_cfgs)`，對應之個別結果清單為 `single_results: list[SingleJudgeResult]`（依 `judge_cfgs` 順序排列）：

1. **總費用計算**：
   - 收集所有非 `None` 的 `r.judge_cost_usd`；若至少有一筆非 `None`，`judge_cost_usd = round(sum(costs), 6)`，否則為 `None`。
2. **失敗判定（嚴格齊全 All-or-nothing）**：
   - 收集所有 `r.error is not None or r.weighted_total is None` 的評審結果為 `failed`。
   - 若 `failed` 非空：
     - `weighted_total = None`
     - `score_std = None`
     - `score_spread = None`
     - `scores = []`
     - `strengths = []`
     - `weaknesses = []`
     - `error = f"{len(failed)}/{M} judge(s) failed: " + "; ".join(f"{r.judge_slug}: {r.error or 'missing score'}" for r in failed)`
     - `overall_comment = f"Judge panel incomplete ({M - len(failed)}/{M} succeeded)."`
     - `judges = single_results`（完整保存成功與失敗的各評審結果以利排錯與後續補跑）
3. **全部成功時計算**：
   - `totals = [r.weighted_total for r in single_results]`（皆為 `float`）。
   - `weighted_total = round(statistics.fmean(totals), 2)`
   - `score_std = round(statistics.pstdev(totals), 2)`（`M == 1` 時為 `0.0`）
   - `score_spread = round(max(totals) - min(totals), 2)`（`M == 1` 時為 `0.0`）
   - 各面向彙總（依 `eval_cfg.rubric` 順序）：
     對每個 `rubric_item`，收集每位評審對應 `criterion_id == rubric_item.id` 的分數 `c_scores`：
     - `score = round(statistics.fmean(c_scores), 2)`
     - `score_std = round(statistics.pstdev(c_scores), 2)`（`M == 1` 時為 `0.0`）
     - `score_spread = round(max(c_scores) - min(c_scores), 2)`（`M == 1` 時為 `0.0`）
     - `evidence`：`M == 1` 時沿用唯一評審之 `evidence`；`M > 1` 時為 `""`（個別證據存於 `judges[i].scores`）。
   - 文字總結欄位：
     - 若 `M == 1`：`strengths`、`weaknesses`、`overall_comment` 沿用唯一評審之值。
     - 若 `M > 1`：`strengths = []`、`weaknesses = []`、`overall_comment = ""`（完整文字評語保存於 `judges[i]`）。

---

## 5. 報表呈現、CLI 與文件規格（`reporter.py`、`report.html.j2`、`cli.py`、`README.md`）

### 5.1 `reporter.py` 資料讀取與向後相容正規化
`_collect_pair_artifacts()` 讀取 `.fair-eval/judge.json` 時，同時支援 v1（`schema_version == 1` 或無 `judges` 鍵）與 v2（`schema_version == 2`）：
- **讀取 v2**：直接提取 `weighted_total`、`score_std`、`score_spread`、`judge_count`、`scores`、`judges`、`overall_comment`、`error`。
- **讀取 v1（既有 `output/001`、`output/002`）**：
  - `judge_count = 1`
  - `score_std = None`（或 `0.0`，標記為單評審模式故報表不印 `±`）
  - `score_spread = None`
  - `judges = [judge_data]`（若 `judge_data` 存在）
  - `scores`、`overall_comment`、`error` 維持原欄位值。

**跨題平均分歧度（`avg_score_std`）**：
- 在 `_aggregate_results()` 中，對每個候選模型收集其在所有 `evals` 上非 `None` 的 `score_std`（僅當該題 `judge_count > 1` 且 `judge_score is not None`）。
- 若有收集到至少一題分歧度，`avg_score_std = round(sum(valid_stds) / len(valid_stds), 2)`；否則為 `None`。
- `eval_score_stds: dict[str, float | None]` 記錄各 `eval_slug` 對應的 `score_std`。

### 5.2 極簡報表呈現規則（`leaderboard.md` 與 `report.html`）
依極簡報表原則，視覺界面僅呈現平均分與分歧度（`±SD`），避免大量評審文字撐爆版面：

1. **Header 資訊**：
   - 當 `len(config.effective_judges) == 1`：沿用原格式 `Judge: <model> (thinking: <thinking>)`。
   - 當 `len(config.effective_judges) > 1`：顯示 `Judges (<N>): <model1> (<thinking1>), <model2> (<thinking2>), ...`（於 `leaderboard.md` 與 `report.html` `<header>` 同步）。
2. **Leaderboard 表格（`leaderboard.md` & `report.html`）**：
   - **單評審**：`Avg Score` 顯示 `85.20`，各 eval 欄顯示 `84.5`。
   - **多評審**（`avg_score_std is not None` / `score_std is not None`）：
     - `Avg Score` 欄顯示 `85.20 (±2.8)`。
     - 各 eval 欄顯示 `84.5 (±3.2)`。
3. **Visual Comparison Gallery 候選卡片（`report.html.j2`）**：
   - **卡片右上角總分**：
     - 單評審：`84.5/100`
     - 多評審：`84.5/100 (±3.2)`，外層帶 `title="Spread: 7.5 · 3 judges"` hover 提示。
   - **`<details>` 折疊區（`Judge Rubric & Diagnostics`）**：
     - 保留每個 rubric 面向的平均分進度條；多評審時右側數值顯示 `8.5/10 (±0.4)`（需將欄寬略為放寬以容納標準差），不渲染各評審的長文 `evidence` 與 `overall_comment`。
     - 單評審時保留原本逐條 `evidence` 與 `overall_comment` 顯示。
     - `judge_error`、`verify_errors`、`run_error` 照常顯示於折疊區。

### 5.3 `summary.json` Schema（`schema_version: 2`）
`generate_reports()` 輸出的 `_reports/summary.json` 結構如下：

```json
{
  "schema_version": 2,
  "trial_id": "003",
  "generated_at": "...",
  "judge": null,
  "judges": [
    {"slug": "judge-a", "model": "...", "thinking": "high", "max_time": "5m", "max_cost": 10.0}
  ],
  "evals": ["arcade-games", "opencode-go-chart"],
  "leaderboard": [
    {
      "model_slug": "...",
      "avg_score": 85.2,
      "avg_score_std": 2.8,
      "eval_scores": {"arcade-games": 84.5},
      "eval_score_stds": {"arcade-games": 3.2}
    }
  ],
  "by_eval": {
    "arcade-games": [
      {
        "model_slug": "...",
        "judge_score": 84.5,
        "score_std": 3.2,
        "score_spread": 7.5,
        "judge_count": 3,
        "scores": [],
        "judges": []
      }
    ]
  }
}
```

- 當僅設定 1 位評審時，`summary["judge"]` 保留為該唯一評審之 `model_dump()` dict 以方便舊腳本存取；多評審時 `summary["judge"]` 為 `None`，完整清單置於 `summary["judges"]`。
- `by_eval` 中每個條目的 `judges` 陣列完整保留來自 `judge.json` 的每位評審原始結果（含 `scores`、`evidence`、`strengths`、`weaknesses`、`overall_comment`、`judge_cost_usd`、`error`）。

### 5.4 CLI 與 `README.md` 更新（`src/fair_eval/cli.py`、`README.md`）
1. **`cli.py`**：
   - `judge` 子命令新增 `--concurrency` 選項（型別 `ConcurrencyOption = None`），並將 `concurrency=concurrency` 傳入 `judge_matrix()`。
   - `all` 子命令在 `_run_all_stages()` 中亦將 `concurrency=concurrency` 傳入 `judge_matrix()`。
   - `_print_judge_summary()` 依單／多評審調整輸出格式：
     - 全部命中快取跳過：`Judge <model> / <eval>: skipped`
     - 多評審（`r.judge_count > 1`）成功：`Judge <model> / <eval>: 84.5 (±3.2, 3/3)`
     - 多評審部分或全部失敗：`Judge <model> / <eval>: ERR (<failed>/<total> failed)`
     - 單評審（`r.judge_count <= 1`）成功：`Judge <model> / <eval>: 84.5`；失敗：`Judge <model> / <eval>: ERR`
2. **`README.md`**：
   - 更新第 1 節架構表與第 3 節目錄樹（補充 `.fair-eval/judges/<judge-slug>.json` 與 `judge --concurrency` 說明）。
   - 更新第 5 節為多評審說明：提供 3 模型 `judges:` YAML 範例、保留舊版 `judge:` 說明、闡述平均＋分歧度／嚴格齊全計分／依 `(model, thinking)` 自動失效與補跑行為，並註明既有 `config/models.yaml` 內容由使用者自行更新。

---

## 6. 邊界案例與錯誤處理

1. **同名模型不同 `thinking`**：若設定兩個相同 `model` 但 `thinking` 分別為 `"low"` 與 `"high"` 且皆省略 `slug`，自動推導為 `<base>-low` 與 `<base>-high`；若兩個 `model` 與 `thinking` 完全相同且未指定不同 `slug`，在 `load_benchmark_config()` 階段立即報錯。
2. **部分評審失敗後補跑或縮減清單**：
   - 若 3 位評審中 `judge-b` 超時或 schema 失敗：`judges/judge-a.json` 與 `judges/judge-c.json` 已安全寫盤並標記成功，`judge.json` 標記 `weighted_total=None` 與 `error`。下次執行 `fair-eval judge`（不需 `--force`）自動跳過 A 與 C，僅補跑 B 並重建 `judge.json` 產出正式分數。
   - 若使用者決定從設定檔移除失敗的 `judge-b` 改為 2 位評審再跑 `fair-eval judge`：系統偵測到 `judge.json` 內的評審清單與現行設定不一致，自動只讀取 A 與 C 的快取（零額外模型呼叫）重新彙整 `judge.json`。
3. **單一評審失敗但設定為 1 位評審**：行為與現況等價，`weighted_total=None`、`error` 寫入 `judges/<slug>.json` 與 `judge.json`；補跑成功即恢復正常。
4. **切換單一評審模型或 `thinking`**：因快取驗證包含 `(judge_model, judge_thinking)` 比對，只會對設定有變動的那一位評審失效快取並重跑，其餘評審保持快取命中。
5. **非同步取消或中斷（Ctrl-C）**：任一任務觸發 `CancelledError` 時，既有 `_kill_process_group()` 會立即終止執行中的 `omp` 子程序並釋放工作目錄；已先完成的個別評審 `.fair-eval/judges/<slug>.json` 檔仍完整保留於磁碟，重跑即可接續。
6. **既有 `output/001`、`output/002` 相容性**：對既有 trial 執行 `fair-eval report` 可直接解析 v1 `judge.json`；若以相同單一評審設定執行 `fair-eval judge`，會直接命中 v1 相容快取而不重複呼叫做白工。

---

## 7. 測試與驗證計畫

### 7.1 單元與整合測試擴充
1. **`tests/test_config.py`**：
   - 測試 `judges:` 多評審清單解析、單一 `judge:` 向後相容、`effective_judges` 正規化。
   - 測試省略 `slug` 時的自動推導、同模型不同 `thinking` 碰撞自動附加 `-{thinking}`、完全重複時拋錯。
   - 測試 `judge` 與 `judges` 同時存在、皆缺漏或 `judges: []` 時皆拋出 `ValueError`。
   - 測試 `defaults.judge_concurrency` 驗證與 `effective_judge_concurrency()` 優先序（CLI override → `judge_concurrency` → `concurrency`）。
2. **`tests/test_omp_runner.py`**：
   - 測試 `validate_omp_models()` 會驗證 `effective_judges` 中所有評審模型是否存在，且任一評審模型遺失或 `thinking` 不在支援清單時正確報錯或產生 warning。
3. **`tests/test_judge.py`**：
   - 測試 3 位評審模型對同一候選人的算術平均（`weighted_total`）、母體標準差（`score_std`）、全距（`score_spread`）、各面向平均與分歧度、以及費用加總。
   - 測試嚴格齊全（2/3 成功、1/3 失敗）時 `judge.json` 的 `weighted_total is None` 且 `error` 明確列出失敗評審；再次執行 `judge_candidate()`（`force=False`）僅補跑失敗那 1 位並成功彙總。
   - 測試更改 3 位中 1 位評審的 `model` 或 `thinking` 時，僅重新執行該位評審，其餘 2 位命中快取。
   - 測試從設定移除 1 位評審後重跑，不呼叫任何新 `omp` 子程序即依剩餘快取檔重建 `judge.json`。
   - 測試 `judge_matrix()` 的 `asyncio.Semaphore` 併發上限確實限制同時執行之評審數量。
   - 測試舊版 v1 `judge.json` 在單評審設定下的快取命中與向後相容行為。
4. **`tests/test_reporter.py`**：
   - 測試多評審極簡報表輸出：`summary.json`（`schema_version: 2`、`judges`、`avg_score_std`、`eval_score_stds`、`by_eval.*.judges`）、`leaderboard.md`（顯示 `±SD` 與 `Judges (3)`）、`report.html`（顯示 `±SD` 與分歧 tooltip，且不展開多評審長篇評語）。
   - 測試讀取純 v1 單評審 `judge.json` 產出報表之向後相容性（不印 `±`、保留單評審證據與總評）。
5. **`tests/test_e2e_pipeline.py`**：
   - 測試 3 位評審模型的端對端流程（stub `omp` 回傳不同分數），驗證個別快取檔、彙總 `judge.json`、`summary.json`、`leaderboard.md` 與 `report.html` 皆正確產生。

### 7.2 驗證指令
實作完成後執行以下指令確認全數通過：

```bash
uv run pytest
uv run ruff check src tests
```
