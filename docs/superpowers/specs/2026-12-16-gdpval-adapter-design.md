# fair-eval 統一擴充介面與 GDPval-AA Adapter 設計規格書

- **日期**：2026-12-16
- **狀態**：待使用者審閱
- **專案路徑**：`/Volumes/Samsung970EVOPlus/dev-projects/fair-eval`
- **範圍**：設計統一 `EvalAdapter` 擴充介面並優先實作 GDPval-AA（`kind: "gdpval"`，基於 `openai/gdpval` 資料集與 `fair-eval` 原生 `omp` + macOS Seatbelt 沙盒）；`sierra-research/tau2-bench`、`sierra-research/hyper-tau-bench` 與 `ArtificialAnalysis/Stirrup` 留作後續子專案，不在本規格實作範圍內。

---

## 1. 問題定義與設計目標

### 1.1 現況缺口
目前 `fair-eval` 的 6 階段管線（`validate → prepare → run → verify → judge → report`）深度耦合單一任務典範：

1. **單題 HTML 假設**：`EvalConfig` 強制要求頂層 `prompt.md` 與固定 `rubric`，`verifier.py` 僅透過 Playwright Chromium 檢驗 `.html` 產物。
2. **無法直接納管多題庫 Suite**：像 `openai/gdpval`（220 題、9 大產業、44 種職業、含 `.xlsx`/`.docx`/`.pptx`/`.pdf` 等多格式輸入參考檔與交付物、每題獨立 `rubric_json` 與專家標準交付物）無法在不污染排行榜欄位權重的情況下直接對應現有 `evals/<slug>/` 結構。
3. **跨典範擴充邊界未定義**：後續還需納入多輪對話工具模擬型評測（如 `tau2-bench`），若直接在現有 `omp_runner.py` / `verifier.py` / `judge.py` 內堆疊 `if/elif` 分支，會造成核心模組膨脹且難以測試。

### 1.2 核心設計目標
1. **統一 `EvalAdapter` 介面與向下相容**：以 `eval.yaml` 的 `kind` 欄位（預設 `"omp_html"`）分派生命週期；既有 `arcade-games` 與 `opencode-go-chart` 零修改、行為 100% 不變。
2. **原生 `omp` + Seatbelt 執行 GDPval**：候選模型沿用 `config/models.yaml` 與 `omp` 沙盒隔離機制執行 `openai/gdpval`，不另起獨立憑證或外部 `Stirrup` runner。
3. **可切換且可重現的題庫規模控制**：單一 `evals/gdpval/` suite 預設執行鎖定好的分層精選子集 `stratified-18`（9 產業 × 2 題 = 18 題），並支援透過 CLI 切換完整 `full`（220 題）、特定 `task_id` 或指定產業。
4. **多格式確定性抽取 + 視覺渲染驗證**：透過 Python 解析器抽取試算表公式／計算值、Word/簡報/PDF 結構文字與公式錯誤，並以本機 LibreOffice（`soffice`）＋ `pypdfium2` 轉為 PNG 供多模態 Judge 檢視版面。
5. **依官方 `rubric_json` 逐條評分並正規化為 0–100**：複用現有盲測多模型 Judge Panel（`judge_matrix` 併發、單 Judge 快取與 `±SD` 統計），一律附上專家標準交付物（`deliverable_files`）供校準參考；無交付物記 `0.0` 分消除倖存者偏差。
6. **單欄排行榜 + Suite 鑽取報表**：頂層 `leaderboard.md` 與 `report.html` 維持 `1 eval = 1 欄` 不稀釋既有評測權重，同時支援展開分產業與逐題明細。

### 1.3 明確非目標（Non-Goals / YAGNI）
- 本規格**不實作** `ArtificialAnalysis/Stirrup` runner 與模型間兩兩盲測（Pairwise Elo）評分。
- 本規格**不實作** `sierra-research/tau2-bench` 或 `hyper-tau-bench` 執行邏輯（僅在 §2 驗證介面可承接未來 `kind: "tau2"`）。
- 本規格**不變更**既有 `omp_html` 評測的資料格式、沙盒行為或報表數值。

---

## 2. 統一擴充介面（`EvalAdapter` Protocol）與註冊表

### 2.1 模組配置
在 `src/fair_eval/adapters/` 建立 Adapter 套件：

```text
src/fair_eval/adapters/
├── __init__.py
├── base.py       # TaskFilter、AdapterContext、EvalAdapter Protocol
├── registry.py   # get_adapter(kind) 註冊與查詢
├── omp_html.py   # 預設 kind="omp_html"：包裝既有 prepare/omp_runner/verifier/judge
└── gdpval.py     # kind="gdpval"：本規格設計主體
```

### 2.2 核心型別與生命週期方法（`base.py`）

```python
@dataclass(frozen=True)
class TaskFilter:
    subset: str | None = None
    tasks: tuple[str, ...] | None = None
    sectors: tuple[str, ...] | None = None


@dataclass(frozen=True)
class AdapterContext:
    config: BenchmarkConfig
    output_dir: Path            # 試次目錄（run/verify/judge/report）或 output 根目錄（prepare）
    references_root: Path       # 固定指向 output 根目錄，供讀取 _datasets/ 與 _references/
    trial_id: str | None = None
    omp_bin: str = "omp"
    concurrency: int | None = None
    force: bool = False
    sandbox: SandboxBackend | None = None
    sandbox_cfg: SandboxConfig | None = None
    deny_paths: tuple[Path, ...] = ()
    task_filter: TaskFilter = TaskFilter()
```

`EvalAdapter` Protocol 定義 5 個生命週期方法（報表層統一消費 `.fair-eval/{run,verify,judge}.json` 契約，不需要每個 Adapter 各自實作報表器）：

| 方法 | 執行階段 | 職責與回傳契約 |
| :--- | :--- | :--- |
| `validate(eval_cfg, ctx) -> list[str]` | `validate` / `all` | 檢查專屬依賴、設定完整性與外部工具（如 Playwright、`soffice`、`HF_HOME` 狀態），回傳非致命警告清單。 |
| `prepare(eval_cfg, ctx) -> PrepareSummary` | `prepare` / `all` | 準備共享資產至 `output/_datasets/<eval>/` 與 `output/_references/<eval>/`。 |
| `run_matrix(eval_cfg_list, models, ctx)` | `run` / `all` | 對該 kind 下的 `(model, eval)` 執行生成並寫入 `.fair-eval/run.json`（支援跨 model/task 共用單一併發 Semaphore）。 |
| `verify_matrix(eval_cfg_list, models, ctx)` | `verify` / `all` | 驗證各候選產物、抽取結構文字並轉圖，寫入 `.fair-eval/verify.json`。 |
| `judge_matrix(eval_cfg_list, models, ctx)` | `judge` / `all` | 執行評分（盲測 LLM Panel 或確定性環境判分）並寫入 `.fair-eval/judge.json`。 |

> **CLI 分派原則**：`cli.py` 依 `eval_cfg.kind` 將選定的 `evals` 分組交由 `get_adapter(kind)` 執行；僅含單一 `omp_html` 時完全等同現行調用路徑。

### 2.3 未來對接 `tau2-bench` 的擴充方式（前瞻驗證）
後續子專案新增 `kind: "tau2"` 時，無需改動 `cli.py` 或 `reporter.py`：
- `validate`：檢查 `tau2` 套件／domain DB 與目標 LiteLLM provider 連線設定。
- `prepare`：同步或檢查 τ² domain tasks 與環境資料庫快照至 `output/_datasets/tau2/`。
- `run_matrix`：透過獨立於 `omp` 的 `tau2` runner 驅動候選模型與 User Simulator 進行多輪工具互動，將對話軌跡與終態資料庫寫入 `tasks/<task_id>/`。
- `verify_matrix`：確認對話完整結束、無工具呼叫格式崩潰。
- `judge_matrix`：直接讀取 τ² 確定性環境狀態比對結果（pass^k），將通過率直接轉換為 `0.0–100.0` 的 `JudgeResult` 寫入 `.fair-eval/judge.json`（不需呼叫外部 LLM Judge）。

---

## 3. 設定檔 Schema、子集鎖定與 CLI 擴充

### 3.1 `EvalConfig` 與 `GdpvalConfig`（`src/fair_eval/config.py`）

```python
EvalKind = Literal["omp_html", "gdpval"]


class GdpvalConfig(BaseModel):
    dataset_repo: str = "openai/gdpval"
    revision: str = "main"
    default_subset: str = "stratified-18"
    include_gold_deliverables: bool = True
    max_rendered_pages_per_file: int = Field(default=6, ge=1, le=20)
    candidate_image_cap: int = Field(default=8, ge=1, le=20)
    gold_image_cap: int = Field(default=4, ge=0, le=12)
    candidate_venv_dir: str = "~/Library/Caches/fair-eval/candidate-venv"


class EvalConfig(BaseModel):
    kind: EvalKind = "omp_html"
    slug: str
    title: str
    tools: list[str]
    max_time: int | str | None = None
    max_cost: float | None = None
    reference_urls: list[ReferenceUrlSpec] = Field(default_factory=list)
    verify: VerifyConfig = Field(default_factory=VerifyConfig)
    rubric: list[RubricItem] = Field(default_factory=list)
    prompt: str | None = None
    gdpval: GdpvalConfig | None = None
```

**跨欄位驗證規則（`model_validator`）**：
1. **`kind == "omp_html"`**：
   - `prompt` 必須存在且去除空白後非空（由 `load_eval_config()` 從 `prompt.md` 載入）。
   - `rubric` 必須非空、criterion `id` 不重複、且 `weight` 總和為 `100`。
   - `gdpval` 必須為 `None`（否則拋出 `ValueError`）。
2. **`kind == "gdpval"`**：
   - `gdpval` 必須存在（若只寫 `kind: "gdpval"` 未填子欄位則自動補上預設 `GdpvalConfig()`）。
   - 不要求 `evals/<slug>/prompt.md` 與頂層 `rubric`（因每題自帶 `prompt` 與 `rubric_json`）；若使用者省略 `prompt.md`，`load_eval_config()` 不得報 `FileNotFoundError`。
   - 若誤填頂層 `rubric` 或 `reference_urls`，在 `EvalConfig` 的 `model_validator` 中直接拋出 `ValueError` 拒絕，避免設定語義混淆。

### 3.2 `evals/gdpval/` 設定與分層鎖定子集

`evals/gdpval/eval.yaml`：
```yaml
kind: "gdpval"
slug: "gdpval"
title: "GDPval-AA Real-World Knowledge Work"
tools:
  - read
  - write
  - edit
  - bash
  - glob
  - grep
  - find
  - web_search
max_time: "20m"
max_cost: 3.0
gdpval:
  dataset_repo: "openai/gdpval"
  revision: "main"
  default_subset: "stratified-18"
  include_gold_deliverables: true
  max_rendered_pages_per_file: 6
  candidate_image_cap: 8
  gold_image_cap: 4
  candidate_venv_dir: "~/Library/Caches/fair-eval/candidate-venv"
```

子集定義檔置於 `evals/gdpval/subsets/<subset-name>.yaml`（名稱須符合 `SLUG_REGEX`），格式如下：
```yaml
name: "stratified-18"
description: "9大產業各精選 2 題（共 18 題），涵蓋試算表、文件、簡報與報告等多種交付型態"
dataset_repo: "openai/gdpval"
task_ids:
  - "<task_id_sector1_a>"
  - "<task_id_sector1_b>"
  # ... 共 18 個固定 task_id，依確定性分層規則由 manifest 抽出並簽入 Git
```

- **固定化原則**：`stratified-18.yaml` 的 18 個 `task_id` 於實作階段由真實 `openai/gdpval` 資料集依「9 大產業 × 各 2 題（優先涵蓋不同職業與不同交付副檔名 `.xlsx`/`.docx`/`.pptx`/`.pdf`）」選出後**永久簽入版控**，確保不同日期、不同 trial、不同模型之間 100% 同題比較。
- **內建特殊名稱**：`subset == "full"` 直接選取 manifest 內全部 220 題（依 `task_id` 字典序固定排序），不需維護 220 行 YAML。

### 3.3 CLI 新增篩選參數與優先序（`src/fair_eval/cli.py`）
於 `prepare`、`run`、`verify`、`judge`、`report`、`all` 新增三個選項：
- `--subset TEXT`：指定子集名稱（如 `stratified-18`、`full` 或自訂 `smoke-3`）。
- `--tasks TEXT`：逗號分隔的 `task_id` 清單。
- `--sectors TEXT`：逗號分隔的產業名稱（不區分大小寫精確比對 `sector`；若有任何指定產業不在 manifest 清單內，印出合法產業清單並立即報錯中止）。

**選題優先序（由高至低，互斥覆蓋）**：
1. `--tasks`（指定特定題目 ID；若有不存在的 `task_id` 立即報錯失敗）。
2. `--sectors`（從全部 220 題篩出屬於指定產業的題目）。
3. `--subset`（讀取對應 YAML 或 `"full"`）。
4. `eval_cfg.gdpval.default_subset`（預設 `"stratified-18"`）。

> **防呆行為**：若本次選取的 eval 全為 `omp_html` 且使用者傳入了 `--subset` / `--tasks` / `--sectors`，CLI 印出黃色警告提示該參數對 `omp_html` 不適用，但不中斷執行。

---

## 4. 目錄契約與資料準備（`prepare`）

### 4.1 全域輸出目錄佈局

```text
output/
├── _datasets/
│   └── gdpval/
│       └── manifest.json                     # 鎖定 commit_sha 與 220 題正規化索引
├── _references/
│   └── gdpval/
│       └── <task_id>/                        # Judge-only（受 Seatbelt 封鎖，候選不可見）
│           ├── inputs/                       # reference_files 的結構化文字索引
│           │   └── <file>.extracted.md
│           └── gold/                         # 專家標準交付物（deliverable_files）預處理
│               ├── meta.json
│               ├── extracted/<file>.extracted.md
│               └── renders/<file>-p01.png
└── <trial-id>/
    └── <model-slug>/
        └── gdpval/
            ├── .fair-eval/
            │   ├── run.json                  # Suite 級彙整結果
            │   ├── verify.json               # Suite 級彙整結果
            │   └── judge.json                # Suite 級彙整結果（含 suite_summary）
            └── tasks/
                └── <task_id>/
                    ├── deliverables/...      # 候選模型新建立／修改的產物（不含未改動 reference_files）
                    └── .fair-eval/
                        ├── run.json
                        ├── omp-events.jsonl
                        ├── stderr.log
                        ├── session.jsonl
                        ├── verify.json
                        ├── extracted/<file>.extracted.md
                        ├── renders/<file>-p01.png
                        ├── judges/<judge-slug>.json
                        └── judge.json
```

### 4.2 Hugging Face 資料集取得與 `HF_HOME` 規範
1. **快取路徑原則**：呼叫 `huggingface_hub.snapshot_download(repo_id=cfg.dataset_repo, repo_type="dataset", revision=cfg.revision)`（不自行覆寫 `cache_dir`），完全尊重系統環境變數 `HF_HOME`。
   - 若環境變數 `HF_HOME` 未設定，於 `validate` 與 `prepare` 輸出明確提醒建議設定 `HF_HOME=/Volumes/Samsung980/hf-home/`，避免大型資料集寫入系統磁區 `~/.cache`。
2. **解析 Parquet 寫入 Manifest**：
   - 使用 `pyarrow.parquet` 讀取 snapshot 內的 parquet 檔，抽取每題的 `task_id`、`sector`、`occupation`、`prompt`、`reference_files`、`deliverable_files`、`rubric_json`、`rubric_pretty`。
   - 將實際下載到的 snapshot `commit_sha`、snapshot 根路徑與 220 題索引（含每條 rubric 規範化後的 `rubric_hash`）原子寫入 `output/_datasets/gdpval/manifest.json`。
   - 原始 `reference_files` 與 `deliverable_files` 實體檔保留在 HF snapshot 目錄內，不複製第二份原始二進位檔至 `_datasets/`。
   - **快取規則**：若 `manifest.json` 已存在且非 `--force`（且 `dataset_repo`、`revision` 相符），直接復用既有 manifest；若加上 `--force` 則重新解析 snapshot 并更新。

### 4.3 專家交付物與參考檔預處理（Judge-Only）
對本次選題範圍內的每個 `task_id`：
- 若 `include_gold_deliverables=true`：呼叫第 6 節同一套 `doc_inspect` 模組，將 `deliverable_files` 抽取文字與渲染 PNG 寫入 `output/_references/gdpval/<task_id>/gold/`。
- 將題目輸入 `reference_files` 抽取精簡結構文字索引寫入 `output/_references/gdpval/<task_id>/inputs/`，供 Judge 評分時以 `read` 按需核對原始數字，避免把大量 CSV/Excel 全文硬塞進 Judge Prompt。
- **快取條件**：`meta.json` 存在、記錄之 `commit_sha` 與 manifest 相符、且所有宣告的 `extracted/` 與 `renders/` 檔案均存在時跳過；`--force` 時重建。

### 4.4 隔離候選 Python 工具環境（`candidate-venv`）
因為 Seatbelt 沙盒會封鎖 `fair-eval/.venv` 與主專案目錄，若候選模型在 bash 內執行系統 `python3`，將缺乏產製 `.xlsx`/`.docx`/`.pptx`/`.pdf` 所需套件。因此 `prepare` 負責在中性快取目錄（預設 `~/Library/Caches/fair-eval/candidate-venv`，與 repo 程式碼及資料集完全隔離）建立唯讀工具環境：
- 使用 `uv venv --python-preference only-managed <candidate_venv_dir>` 搭配 `uv pip install --python <candidate_venv_dir>/bin/python` 安裝：`openpyxl`, `python-docx`, `python-pptx`, `pypdf`, `reportlab`, `pandas`, `matplotlib`, `pillow`。
- 完成後寫入 `<candidate_venv_dir>/.fair-eval-venv.json`（記錄套件版本與建立時間）作為冪等快取標記；若該檔案已存在且版本清單一致則跳過。

---

## 5. 候選模型執行（`run`）與 macOS Seatbelt 隔離

### 5.1 單題隔離工作區準備（禁止 Symlink）
每個 `(model_spec, task)` 在獨立的 `sandbox_workspace("run")` 內執行：
1. **實體複製輸入參考檔**：Seatbelt 嚴格禁止讀取 `/Volumes` 與 `$HOME`。執行前必須將 manifest 指定的 `reference_files` **實體複製（`shutil.copy2`）**至 `ws.work_dir/reference_files/<safe_name>`：
   - 僅取安全檔名（去除目錄層級防止路徑穿越）；若同題多個參考檔有相同 basename，依出現順序加上前綴（如 `01_<name>`、`02_<name>`）保持確定性。
   - 若該題無 `reference_files`，仍建立空的 `ws.work_dir/reference_files/` 與 `ws.work_dir/deliverables/` 目錄。
2. **計算事前指紋（Pre-run Manifest）**：遍歷 `ws.work_dir` 記錄 `{relative_path: sha256}` 對照表，供執行結束後精確識別哪些檔案為候選模型新增或修改。

### 5.2 標準化 Prompt 包裝
對所有模型使用完全一致、不帶偏見的前導指令（wrapper）包住原始 `task.prompt`：
- 明確列出 `./reference_files/` 內實際存在的檔名清單（若無則標示無附件）。
- 指示候選模型將最終交付物輸出至 `./deliverables/`（使用題目指定的檔名與格式；系統亦會掃描工作目錄根層產物以防模型直接存於根目錄）。
- 告知可用的工具環境：`python3`（已預裝 `openpyxl`、`python-docx`、`python-pptx`、`pypdf`、`reportlab`、`pandas`、`matplotlib`、`pillow`）與 headless LibreOffice（`/opt/homebrew/bin/soffice`），並提醒不要依賴無網路或未安裝套件。

### 5.3 Seatbelt 沙盒權限調整（`src/fair_eval/sandbox.py`）
為維持 fail-closed 安全性同時讓候選 Python 與 `soffice` 正常運作：
1. **候選執行環境唯讀掛載**：擴充 `SandboxSpec` 新增 `extra_ro_subpaths: tuple[Path, ...]`（內部系統受控欄位，**不透過**使用者開放的 `validate_extra_paths` 放行任意 `$HOME`）。僅將解析後的 `candidate_venv_dir` 及其底層由 `uv` 託管的 Python 直譯器 toolchain 根目錄（位於 `~/.local/share/uv/python/<version>/`）加入唯讀 `file-read* (subpath ...)` 與對應祖先目錄的 `file-read-metadata`。
2. **`PATH` 與工具快取目錄隔離**：`sanitize_env()` 對 `gdpval` 任務將 `<candidate_venv_dir>/bin` 插入 `PATH` 最前端；`HOME` 維持預設以確保 `omp` 正常解析 `~/.omp` 唯讀檔案，同時於環境變數注入 `MPLCONFIGDIR=$TMPDIR/mpl`、`XDG_CONFIG_HOME=$TMPDIR/xdg-config`、`XDG_CACHE_HOME=$TMPDIR/xdg-cache`，並在 Prompt 範例告知 `soffice` 使用 `-env:UserInstallation=file://$TMPDIR/lo-profile`，避免 matplotlib 或 LibreOffice 寫入 `$HOME` 觸發 `EPERM`。
3. **保護邊界不退讓**：`output/`、`evals/`、`config/`、repo 工作目錄及 HF snapshot 仍全面維持 `deny file-read*`。

### 5.4 產物回寫與空間節省
`omp` 子程序退出後（複製與清理邏輯沿用 `omp_runner.py` 既有的 symlink 與特殊檔案過濾保護）：
- 掃描 `ws.work_dir`（排除 `.fair-eval`、`.git`、暫存鎖檔 `~$*` 與 symlink）。
- 比對事前 SHA-256 指紋：**僅將新增檔案，或內容 SHA-256 有變更的檔案**，依原相對路徑複製到 `output/<trial>/<model>/gdpval/tasks/<task_id>/`。
- 未經修改的 `reference_files/*` **不複製回**試次輸出目錄，節省大量磁碟空間（例如 20 個模型 × 18 題不重複存參考檔）。
- 寫入 `tasks/<task_id>/.fair-eval/run.json`、`omp-events.jsonl`、`stderr.log`、`session.jsonl`。

### 5.5 併發排程、資源上限與 Suite 彙整
- `max_time`（預設 `20m`）與 `max_cost`（預設 `3.0` USD）套用為**單題上限**。
- `gdpval` adapter 針對目前選定的 `(models × selected_task_ids)` 任務池建立單一 `asyncio.Semaphore(effective_concurrency)`。
- **斷點續跑**：若 `tasks/<task_id>/.fair-eval/run.json` 存在且 `status == "ok"` 且非 `--force`，直接跳過該題。
- **Suite 級 `.fair-eval/run.json` 彙整**：當該模型所有選定題目執行完畢後，由選定題目的 `tasks/<task_id>/.fair-eval/run.json` 即時彙總寫入 `<model>/gdpval/.fair-eval/run.json`：
  - 記錄 `subset`、`selected_task_ids`（排序後）、`task_count`、`ok_count`、`error_count`、`duration_sec`（各題加總）、`cost_usd`（各題加總；若皆無則 `None`）。
  - Suite `status`：全部選定題目皆為 `"ok"` 時為 `"ok"`；否則若有任何 `"timeout"` / `"max_cost"` / `"error"`，標記為對應主要錯誤狀態（`error` 優先於 `timeout` / `max_cost`），確保異常狀況在排行榜與摘要中明確曝光。

---

## 6. 非 HTML 交付物驗證（`src/fair_eval/doc_inspect.py` 與 `verify`）

### 6.1 共用文件檢查模組（`doc_inspect.py`）
同時服務 `prepare`（處理專家標準交付物與參考檔索引）與 `verify`（檢查候選交付物）。

#### 交付物探索規則
在 `tasks/<task_id>/` 下呼叫 `iter_safe_pair_files()`（自動排除 `.fair-eval/` 與 symlink）：
- 若 `deliverables/` 子目錄存在非空檔案，優先將其標註為主要交付物（primary deliverables），根目錄及其他非暫存產物仍一併納入清單並標註來源路徑，避免模型把檔案存於根目錄而遭誤殺。
- 忽略常見垃圾／暫存檔：`.DS_Store`、Office 鎖檔 `~$*`、`__pycache__/*`。

#### 各格式結構化抽取與確定性檢核
每份檔案抽取結果寫入 `.fair-eval/extracted/<safe-rel>.extracted.md`（超長文件設定合理字數保護上限，例如單檔最多 40,000 字元並附截斷提示），並在 `FileInspectResult` 記錄結構化中繼資料：

| 副檔名 | 解析工具 | 抽取內容與確定性檢查 |
| :--- | :--- | :--- |
| `.xlsx`, `.xlsm` | `openpyxl`（必要時先經 `soffice` 重算） | 列出所有工作表名稱、行列維度、公式（`data_only=False`）、計算數值（`data_only=True`）與表格文字；顯式掃描並統計 Excel 錯誤標記（`#REF!`, `#DIV/0!`, `#VALUE!`, `#NAME?`, `#N/A`, `#NUM!`）。 |
| `.docx` | `python-docx` | 抽取頁首／頁尾、標題層級、段落文字與表格內容。 |
| `.pptx` | `python-pptx` | 逐投影片抽取標題、內文文字方塊、表格與講者備忘錄（speaker notes）。 |
| `.pdf` | `pypdf` | 抽取總頁數與逐頁文字（標示空白頁／純掃描無文字頁）。 |
| `.csv`, `.tsv`, `.json`, `.md`, `.txt`, `.py`, `.sql` | 內建 UTF-8 解碼 | 檢查編碼合法性、行數與前段預覽摘要。 |
| `.png`, `.jpg`, `.jpeg`, `.webp` | `Pillow` | 驗證影像可完整解碼、記錄解析度 `(width, height)`，並直接納入視覺檢查清單。 |
| `.html`, `.htm` | Playwright（複用 `verifier.py`） | 若候選產出 HTML 報告，執行既有 Playwright 檢查與截圖。 |
| 其他／損毀／0-byte | — | 若檔案大小為 `0` 或解析拋出例外，將明確錯誤訊息寫入 `errors[]` 與 `summary_errors[]`，不中斷同題其他檔案的檢查。 |

> **試算表公式重算策略**：Python 程式產出的 `.xlsx` 往往只有公式沒有 cached value；當 `openpyxl` 偵測到工作表內含公式但 cached value 為 `None` 時，先透過 `soffice --headless --convert-to xlsx` 在暫存目錄重算後再讀取數值，確保 Judge 同時看得到公式與實際算出的數字（注意：僅用於讀取重算值，不覆寫候選原始檔）。

### 6.2 視覺渲染管線（`soffice` + `pypdfium2`）
- 針對 `.xlsx`, `.xlsm`, `.docx`, `.pptx`, `.doc`, `.ppt`：
  1. 以 `/opt/homebrew/bin/soffice --headless -env:UserInstallation=file://<unique-tmp-profile> --convert-to pdf --outdir <tmp-out> <src-file>` 轉成 PDF。
  2. 設定每檔 `60s` subprocess timeout，並透過獨立的 `asyncio.Semaphore(2)` 限制本機 LibreOffice 併發轉換數，避免過多無頭程序競爭記憶體或 lock。
- 針對轉出的 PDF 或候選原生的 `.pdf`：
  1. 使用 `pypdfium2` 以 `150 DPI` 渲染為 PNG 存至 `.fair-eval/renders/`。
  2. **頁數上限裁剪**：若總頁數超過 `max_rendered_pages_per_file`（預設 `6`），保留**前 `N - 1` 頁（預設 1–5 頁）＋最後 1 頁**，確保封面、主要內容與結尾結論頁都能被 Judge 與報告看到，並在 metadata 註記實際總頁數與省略頁碼。

### 6.3 雙層 `verify.json` 輸出與快取
- **Task 級 `tasks/<task_id>/.fair-eval/verify.json`**：
  - 沿用與擴充相容欄位：`schema_version: 2`、`profile: "gdpval_deliverables"`、`verified_at`、`found_deliverable_count`、`passed`、`summary_errors`、`files: list[FileInspectResult]`、`renders: list[RenderImageMeta]`。
  - `passed` 為 `True` 的條件：`run.status == "ok"`、`found_deliverable_count >= 1`，且沒有因檔案損毀／0-byte／轉換失敗導致的致命解析錯誤（僅 Excel 儲存格出現 `#DIV/0!` 等內容缺陷時，記錄為檢核發現交由 Judge 扣分，不視為基礎設施驗收失敗，除非整個檔案打不開）。
- **快取**：`not force` 且 `verify.json` 存在、可解析且 `mtime >= run.json mtime` 時跳過重驗。
- **Suite 級 `<model>/gdpval/.fair-eval/verify.json`**：彙整所有選定題目的驗證結果，寫入 `passed = (passed_tasks == len(selected_task_ids) and len(selected_task_ids) > 0)`、`found_html_count = sum(t.found_deliverable_count for t in tasks)`（維持 `VerifyResult` schema 必填欄位相容）、選填 `suite_verify: {task_count, passed_tasks, selected_task_ids}`（供 CLI 摘要顯示 `18/18 tasks`），以及彙整後的 `summary_errors`。

---

## 7. Rubric Blind Multi-Judge 評分（`judge`）與 0–100 正規化

### 7.1 盲測 Staging 目錄與附件上限
每道 `(model, task_id, judge_cfg)` 沿用 `judge.py` 的唯讀 Seatbelt 沙盒（`--tools=read`、`--output-schema`、`--output-schema-mode=strict`、最多 1 次自動重試與 `judge_matrix` 併發 Semaphore）：

Staging 目錄結構：
```text
staging/
├── verify_summary.json       # 去識別化（遮蔽 model_slug 與本機絕對路徑）
├── artifacts/                # 候選產出的原始交付檔案
├── extracted/                # doc_inspect 抽取之純文字／公式／表格 Markdown
├── renders/                  # 匿名化渲染圖：cand-01.png, cand-02.png, ...
└── references/
    ├── inputs/               # 原始題目 reference_files 的文字索引（按需 read）
    └── gold/                 # 專家標準交付物（include_gold_deliverables=true 時提供）
        ├── extracted/
        └── renders/          # 匿名化參考圖：gold-01.png, ...
```

- **圖片附加預算**：依序附加最多 `candidate_image_cap`（預設 `8`）張候選 `renders/` PNG ＋最多 `gold_image_cap`（預設 `4`）張專家 `references/gold/renders/` PNG（總附加圖數 ≤ 12 張）。超出上限的渲染圖仍留存在對應資料夾，Prompt 告知 Judge 可視需要調整關注頁碼。
- **評審提示原則**：
  1. 明確給予隨機匿名代碼 `Candidate-<hex>`。
  2. 若有提供 `references/gold/`，明確指示：**「專家交付物僅供領域格式與水準校準參考；評分必須嚴格逐條依據下列 `rubric_json` 條目實證判定，不得因為候選寫法／排版與專家不同而扣分。」**
  3. 要求 Judge 使用 `read` 工具檢查 `extracted/` 中的公式、表格數值與 `references/inputs/` 原始資料後，再填寫每條判定依據 `evidence`。

### 7.2 動態 Strict JSON Schema 與正規化算分

從該題的 `rubric_json` 解析每條檢核點（取 `rubric_item_id`，若無則依順序定為 `item-01`, `item-02`, ...）：

```json
{
  "type": "object",
  "required": ["candidate_id", "criteria", "strengths", "weaknesses", "overall_comment"],
  "properties": {
    "candidate_id": {"type": "string"},
    "criteria": {
      "type": "array",
      "minItems": "<N>",
      "maxItems": "<N>",
      "items": {
        "type": "object",
        "required": ["item_id", "met", "evidence"],
        "properties": {
          "item_id": {"type": "string", "enum": ["<id_1>", "..."]},
          "met": {"type": "boolean"},
          "evidence": {"type": "string"}
        },
        "additionalProperties": false
      }
    },
    "strengths": {"type": "array", "items": {"type": "string"}},
    "weaknesses": {"type": "array", "items": {"type": "string"}},
    "overall_comment": {"type": "string"}
  },
  "additionalProperties": false
}
```

**Python 端確定性算分公式（`compute_gdpval_score`）**：
1. 驗證回傳 `criteria` 覆蓋所有 `item_id`，無遺漏、無未知 ID、無重複 ID（否則拋出 `ValueError` 觸發 retry／error）。
2. 計算滿分基準：`max_positive_points = sum(item.score for item in rubric_items if item.score > 0)`。若 `max_positive_points <= 0` 於 manifest 載入階段即拋錯拒絕。
3. 計算實得點數：對每條 `item`，若 `verdict[item.id].met is True`，累加 `item.score`（正分條目加分；若該條為負分扣分項如 `score: -2`，則 `met == True` 代表觸犯該缺陷，自動扣除 2 分）。
4. 正規化為 `0.0–100.0`：
   $$\text{normalized\_score} = \text{round}\left(\frac{\min(\max(\text{earned},\ 0.0),\ \text{max\_positive\_points})}{\text{max\_positive\_points}} \times 100.0,\ 2\right)$$
5. **條目明細儲存契約**：在 `SingleJudgeResult` 新增選填欄位 `criteria: list[GdpvalCriterionVerdict] | None = None`（記錄每條 `item_id`、`score_weight`、`met` 與 `evidence`）供逐條稽核；`SingleJudgeResult.scores` 於 `gdpval` 單題模式維持空清單 `[]`（避免與 `omp_html` 的 1–10 尺度混用），而 Suite 級 `judge.json` 則於 `suite_summary` 儲存完整分產業、分職業與逐題分數。

### 7.3 無交付物（`no_deliverable`）與單 Judge 快取規則
1. **無交付物短路（記 0 分）**：
   - 若某題 `verify.json` 不存在：維持既有行為回傳 `skipped=True, skip_reason="verify.json missing", weighted_total=None`（不寫入 `judge.json`）。
   - 若 `verify.json` 存在但 `found_deliverable_count == 0`（候選未產出任何有效檔案，或執行崩潰導致空目錄）：**不呼叫 LLM Judge**，直接寫出決定性的 `tasks/<task_id>/.fair-eval/judge.json`：
     - `weighted_total = 0.0`、`score_std = 0.0`、`score_spread = 0.0`、`skipped = True`、`skip_reason = "no_deliverable"`。
     - 這確保模型沒完成題目時在總平均分中計為 `0` 分，不會產生「只做對 1 題卻拿 90 分」的倖存者偏差，同時省下無效評審費用。
2. **單 Judge 快取失效條件**：
   `.fair-eval/judges/<judge-slug>.json` 必須同時滿足以下全部條件才複用：
   - `not force`
   - 檔案存在且 `mtime >= verify.json mtime`
   - 解析成功、`error is None` 且 `weighted_total is not None`
   - `judge_model == judge_cfg.model` 且 `judge_thinking == judge_cfg.thinking`
   - `rubric_hash` 與當前 manifest 一致，且 `include_gold_deliverables` 設定一致（避免更改評分開關或資料集修訂後吃到舊快取）。

### 7.4 雙層彙整與嚴格齊全保護（All-or-Nothing）
- **Task 級彙整**：沿用現有 `aggregate_judge_results()`：只要設定中的 M 位 Judge 全部成功，計算算術平均 `weighted_total`、母體標準差 `score_std`（`pstdev`）與 `score_spread`；任一 Judge 失敗則該題 `weighted_total = None` 且記錄 `error`，留待續跑單獨補齊該位 Judge。
- **Suite 級彙整（寫入 `<model>/gdpval/.fair-eval/judge.json`）**：
  - 由本次 `selected_task_ids` 對應的各題 `judge.json` 即時聚合：
    - 若**任何 1 題**的 `judge.json` 遺失、或 `weighted_total is None`（亦即該題發生 Judge 錯誤，而非 `no_deliverable` 的明確 `0.0` 分）：
      - Suite `weighted_total = None`、`score_std = None`、`score_spread = None`
      - `error = f"{failed_count}/{len(selected_task_ids)} tasks failed judge"`（嚴格齊全，不靜默略過失敗題目拉高總分）。
    - 若全部選定題目皆完成評分（分數為 `[0.0, 100.0]`）：
      - `weighted_total = round(fmean(task_totals), 2)`
      - 若 `judge_count > 1`：計算跨題平均評審分歧度（各題 `score_std` 之平均）與跨題分數範圍；另外計算各產業 `by_sector` 與各職業 `by_occupation` 的平均分、標準差、題數與無交付物題數，存入 `suite_summary` 物件。

---

## 8. 報表整合（`src/fair_eval/reporter.py` 與 `templates/report.html.j2`）

### 8.1 `summary.json` 向後相容擴充
保留現有 `schema_version: 2` 頂層結構與 `leaderboard[]` / `by_eval{}` 欄位語義，僅在 `by_eval[eval_slug]` 的各模型條目中新增選填欄位 `suite_summary: dict | None`：
```json
{
  "subset": "stratified-18",
  "task_count": 18,
  "completed_tasks": 18,
  "zero_deliverable_tasks": 1,
  "by_sector": {
    "Finance and Insurance": {"mean_score": 81.5, "task_count": 2},
    "Manufacturing": {"mean_score": 68.0, "task_count": 2}
  },
  "tasks": [
    {
      "task_id": "...",
      "sector": "...",
      "occupation": "...",
      "run_status": "ok",
      "verify_passed": true,
      "score": 84.5,
      "score_std": 2.1,
      "rubric_met": 14,
      "rubric_total": 16,
      "deliverable_links": [{"label": "deliverables/model.xlsx", "href": "..."}],
      "render_links": [{"label": "model.xlsx (p1)", "href": "..."}]
    }
  ]
}
```

### 8.2 `leaderboard.md` 與 `report.html` 呈現規則
1. **頂層排行榜維持單欄**：`gdpval` 在主榜單中只佔 1 欄，顯示 Suite 平均分與 `±SD`（如 `74.2 (±3.1)`），避免把 18～220 題展開成數十欄而壓扁 `arcade-games` 與 `opencode-go-chart` 的貢獻權重。
2. **`leaderboard.md` 分產業小表**：當某個 eval 存在非空 `suite_summary` 時，在總榜與 Failures 之間自動附加 `## Suite Breakdown: <eval-slug>` 表格，列出各模型於每個 `sector` 的平均分數與完成題數。
3. **`report.html` Suite 鑽取互動區**：
   - 在現有 Eval Tab (`#pane-<eval-slug>`) 內偵測到 `suite_summary` 時：
     - 上方渲染**產業分數對照矩陣**（Model × Sector 熱區／分數表）。
     - 每張模型卡片內提供可展開的**逐題結果手風琴（`<details>`）**：顯示各 `task_id`、產業／職業、單題得分與 `±SD`、rubric 通過項目數（如 `14/16`）、交付原檔下載連結，以及點擊可放大的渲染縮圖（複用現有 `#modal` 檢視器）。
   - 既有 `omp_html` 的卡片與排版邏輯完全不變。

---

## 9. 依賴管理與檔案異動清單

### 9.1 Python 依賴（全數透過 `uv` 管理）
- **主專案（`pyproject.toml` `dependencies` 新增）**：
  - `huggingface-hub>=0.27.0`
  - `pyarrow>=18.0.0`（直接讀取 HF parquet，不引入重型 `datasets` 套件）
  - `openpyxl>=3.1.5`
  - `python-docx>=1.1.2`
  - `python-pptx>=1.0.2`
  - `pypdf>=5.1.0`
  - `pypdfium2>=4.30.0`
- **候選工具唯讀環境（`candidate-venv`，由 `prepare` 自動以 `uv` 建立）**：
  - `openpyxl`, `python-docx`, `python-pptx`, `pypdf`, `reportlab`, `pandas`, `matplotlib`, `pillow`

### 9.2 新增與修改檔案清單

| 類型 | 路徑 | 說明 |
| :--- | :--- | :--- |
| 新增 | `src/fair_eval/adapters/__init__.py` | Adapter 套件匯出 |
| 新增 | `src/fair_eval/adapters/base.py` | `TaskFilter`、`AdapterContext`、`EvalAdapter` Protocol |
| 新增 | `src/fair_eval/adapters/registry.py` | `kind` 對應之 Adapter 註冊表 |
| 新增 | `src/fair_eval/adapters/omp_html.py` | 既有 `omp_html` 流程的薄包裝 Adapter |
| 新增 | `src/fair_eval/adapters/gdpval.py` | GDPval-AA `prepare`/`run`/`verify`/`judge` 與 Suite 彙整核心 |
| 新增 | `src/fair_eval/doc_inspect.py` | 多格式文件結構化抽取、公式錯誤偵測與 `soffice` + `pypdfium2` 渲染 |
| 新增 | `evals/gdpval/eval.yaml` | GDPval Suite 評測設定 |
| 新增 | `evals/gdpval/subsets/stratified-18.yaml` | 9 產業 × 2 題固定鎖定抽樣清單 |
| 修改 | `pyproject.toml` & `uv.lock` | 新增資料集讀取與文件解析渲染依賴 |
| 修改 | `src/fair_eval/config.py` | `EvalKind`、`GdpvalConfig`、條件式 `EvalConfig` 驗證與 loader 更新 |
| 修改 | `src/fair_eval/sandbox.py` | 支援受控 `extra_ro_subpaths` 與中性工具環境變數 |
| 修改 | `src/fair_eval/cli.py` | 依 `kind` 分派 Adapter，新增 `--subset` / `--tasks` / `--sectors` |
| 修改 | `src/fair_eval/reporter.py` | 讀取 `suite_summary` 並輸出分產業／逐題報表資料 |
| 修改 | `src/fair_eval/templates/report.html.j2` | 新增 Suite 產業矩陣與逐題手風琴鑽取 UI |
| 修改 | `README.md` | 補齊 `EvalAdapter` 架構與 GDPval-AA 使用／環境變數說明 |
| 新增 | `tests/test_adapters_and_config.py`、`tests/test_doc_inspect.py`、`tests/test_gdpval_adapter.py` | 離線單元與端到端 mock 測試 |

---

## 10. 測試與驗證策略

1. **設定與介面單元測試（`tests/test_adapters_and_config.py`）**：
   - 驗證既有 `omp_html` 設定省略 `kind` 時正常載入；`kind: "gdpval"` 不需 `prompt.md` 與頂層 `rubric`；互斥錯誤組合拋出明確 `ValueError`。
   - 驗證 `--tasks` > `--sectors` > `--subset` > `default_subset` 選題優先序與無效 ID 報錯。
   - 驗證 `registry.get_adapter()` 分派正確性。
2. **多格式檢查與渲染單元測試（`tests/test_doc_inspect.py`）**：
   - 使用程式於測試暫存區動態產生真實 `.xlsx`（含正常公式與 `#DIV/0!` 錯誤）、`.docx`、`.pptx`、`.pdf`、`.png` 及 0-byte / 損毀檔。
   - 驗證抽取文字正確、Excel 錯誤標記被捕捉、損毀檔僅紀錄錯誤不中斷同題其餘檔案。
   - 以 mock 驗證 `soffice` 逾時／非零結束碼處理、`-env:UserInstallation` 隔離參數與 `pypdfium2` 超過 `max_rendered_pages_per_file` 時的「前 N-1 頁＋最後 1 頁」裁剪邏輯；另提供一個標記為環境整合的本機 `soffice` 實轉測試（`soffice` 存在時執行）。
3. **GDPval Adapter 與算分／彙整測試（`tests/test_gdpval_adapter.py`）**：
   - **算分公式**：測試純正向 rubric、含負向扣分條目（觸犯時扣分）、扣分低於 0 時下限截斷至 `0.0`、遺漏／重複 `item_id` 拋錯拒收。
   - **短路與快取**：測試 `found_deliverable_count == 0` 直接寫出 `0.0` 分不啟動 Judge；變更 `rubric_hash` 或 `include_gold_deliverables` 自動使單 Judge 快取失效。
   - **Suite 彙整與嚴格齊全**：測試各產業分組平均計算、跨題斷點續跑，以及只要有 1 題出現 Judge `ERR` 時 Suite `weighted_total` 必須為 `None`（不靜默跳過）。
   - **端到端 Mock 流程測試**：以本機假 HF snapshot 目錄（含 2 題跨產業 parquet 與假參考檔／專家交付物）搭配假 `omp` 可執行腳本，跑通完整 `prepare → run → verify → judge → report`：
     - 驗證沙盒內參考檔為實體檔案（非 symlink）。
     - 驗證未修改的 `reference_files` 不會被複製回 `output/<trial>/.../tasks/<task_id>/`。
     - 驗證盲測 staging 目錄已遮蔽模型名稱與本機路徑且專家交付物與候選隔離。
     - 驗證重跑第 2 次會命中第 1 題快取並只補齊第 2 題，最終 `summary.json`、`leaderboard.md`、`report.html` 正確產生。
4. **收尾檢核指令**：
   - `uv run pytest`
   - `uv run ruff check src tests`
