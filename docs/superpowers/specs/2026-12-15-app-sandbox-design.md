# fair-eval App Sandbox 隔離設計規格書

- **日期**：2026-12-15
- **狀態**：待使用者審閱
- **專案路徑**：`/Volumes/Samsung970EVOPlus/dev-projects/fair-eval`
- **目標執行環境**：macOS 原生輕量優先（`/usr/bin/sandbox-exec` / Seatbelt）搭配可擴充 `SandboxBackend` 介面；`omp`（v19.5.1+）

---

## 1. 問題定義與設計目標

### 1.1 現況缺口
目前 `fair-eval` 的無菌隔離僅依賴 `omp` 應用層旗標（`--no-skills`、`--no-rules`、`--no-context-files`、`--no-extensions` 等）與工作目錄安排，尚未建立作業系統核心層的檔案系統邊界：

1. **受測階段（`run`）**：`omp_runner.py` 直接將 `--cwd` 指在 `output/<trial-id>/<model-slug>/<eval-slug>/`，且預設允許 `--auto-approve` 與 `bash`、`read`、`glob`、`grep` 等工具。受測模型不僅能從工作目錄路徑得知自己的 `model_slug` 與 `trial_id`，更能透過相對或絕對路徑往上讀取：
   - 同批或先前 `trial` 的其他模型評測產物（`output/<trial-id>/...`）
   - `output/_references/` 的基準截圖與文字摘要
   - 專案目錄內的 `evals/*/eval.yaml`（含 rubric 權重與評分說明）、`config/models.yaml` 與專案原始碼
   - 使用者家目錄下的 `~/.omp/`（歷史 `sessions/`、`history.db`、`memories/`、`blobs/`、`logs/`、`stats.db`）與個人／其他磁區檔案
2. **評審階段（`judge`）**：`judge.py` 雖已建立暫存目錄並限制 `--tools=read`，但仍沒有 OS 層的讀取與寫入邊界，理論上仍可能讀到 `staging/` 以外的專案路徑或寫入暫存區之外。

### 1.2 核心設計目標
1. **雙階段 OS 層隔離**：同時保護 `run`（受測模型）與 `judge`（盲測評審），在作業系統核心強制執行檔案讀取與寫入邊界。
2. **嚴格讀取白名單（macOS Seatbelt）**：預設封鎖整個家目錄 `$HOME`（`~`）、`/Volumes`、共用的沙箱父目錄（`sandbox_parent`）與顯式 `deny_paths`（`output_root`、`evals_dir`、`config_dir`、`project_root`）。僅放行該次執行的獨立目錄、`omp` 最小唯讀認證與設定檔、解析後的 `omp_bin`，以及經安全校驗的 `extra_read_paths`。
3. **寫入牢籠（Default-Deny Write）**：全機預設禁止寫入，僅放行當次執行的 `session/`、`tmp/`、必要的 `/dev/*` 裝置節點、經安全校驗的 `extra_write_paths`，以及僅於 `run` 階段放行的 `work/`（`judge` 的 `staging/` 維持嚴格唯讀）。
4. **macOS 原生輕量優先且保留擴充介面**：無需啟動 Docker／Podman 容器即可直接沿用本機 `omp` 與既有 provider 認證，同時透過 `SandboxBackend` Protocol 保留未來擴充 Linux（如 `bwrap`）後端的抽象邊界。
5. **預設開啟且 Fail-closed**：預設自動啟用沙箱；若環境不支援或沙箱自檢探針失敗，立即拋出 `SandboxUnavailableError` 中止（絕不靜默降級）。僅當使用者顯式傳入 `--no-sandbox` 或在設定檔設為 `sandbox.mode: "off"` 時才停用。

---

## 2. 系統架構與模組設計（`src/fair_eval/sandbox.py`）

新增獨立模組 `src/fair_eval/sandbox.py`，封裝所有沙箱設定解析、工作區配置、環境變數淨化、Seatbelt `.sb` Profile 產生與可用性探針，讓 `omp_runner.py`、`judge.py` 與 `cli.py` 透過統一契約呼叫。

### 2.1 核心型別與介面

```python
SandboxMode = Literal["auto", "seatbelt", "off"]


class SandboxUnavailableError(RuntimeError):
    """Raised when fail-closed sandbox enforcement is required but unavailable or broken."""


@dataclass(frozen=True)
class SandboxSpec:
    stage: Literal["run", "judge", "validate"]
    sandbox_parent: Path
    run_root: Path
    work_dir: Path
    work_writable: bool
    session_dir: Path
    tmp_dir: Path
    omp_bin: str
    deny_paths: tuple[Path, ...] = ()
    extra_read_paths: tuple[Path, ...] = ()
    extra_write_paths: tuple[Path, ...] = ()
    extra_ro_files: tuple[Path, ...] = ()


@dataclass(frozen=True)
class SandboxedCommand:
    argv: list[str]
    cwd: Path
    env: dict[str, str]
    profile_text: str | None
    backend_name: str


class SandboxBackend(Protocol):
    name: str

    def check_available(self) -> None: ...

    def prepare_command(
        self,
        cmd: list[str],
        spec: SandboxSpec,
        base_env: Mapping[str, str] | None = None,
    ) -> SandboxedCommand: ...
```

### 2.2 內建後端實作
1. **`SeatbeltSandbox`（`name = "seatbelt"`）**：
   - 僅支援 `sys.platform == "darwin"`。
   - 依 `SandboxSpec` 生成 SBPL（Sandbox Profile Language）規則字串，回傳包裝命令：
     `["/usr/bin/sandbox-exec", "-p", profile_text, "--", *cmd]`
   - 設定 `cwd = spec.work_dir`（已解析為實體路徑）與淨化後的 `env`。
   - `check_available()` 會檢查 `/usr/bin/sandbox-exec` 存在，並實際執行一次最小封鎖探針（確認拒絕讀取測試目錄會真的觸發失敗）。
2. **`NoopSandbox`（`name = "off"`）**：
   - 僅在顯式關閉沙箱（`--no-sandbox` 或 `sandbox.mode == "off"`）時使用。
   - 不包裹 `sandbox-exec`，直接回傳原始 `cmd`（`profile_text = None`），但仍維持獨立暫存工作區（`cwd = spec.work_dir`）與一致的 `TMPDIR`／`PWD` 環境設定。

### 2.3 解析與工作區管理函式
1. **`resolve_sandbox_backend(sandbox_cfg: SandboxConfig, *, no_sandbox: bool = False) -> SandboxBackend`**：
   - 依序判斷 `no_sandbox` 與 `sandbox_cfg.mode`，回傳 `NoopSandbox` 或 `SeatbeltSandbox`（詳細決策矩陣見第 6 節）。
2. **`sandbox_workspace(stage: Literal["run", "judge", "validate"], sandbox_parent: Path | None = None)`**：
   - Python context manager（回傳 `SandboxWorkspace` 物件，包含 `sandbox_parent`、`run_root`、`work_dir`、`session_dir`、`tmp_dir`）。
   - 預設 `sandbox_parent = Path(tempfile.gettempdir()).resolve() / "fair-eval-sandboxes"`，確保權限為 `0o700`。
   - 在 `sandbox_parent` 下建立唯一目錄 `<stage>-<uuid4().hex[:12]>`（權限 `0o700`）：
     - `run`：`work_dir = run_root / "work"`（沙箱內可寫）、`session/`（沙箱內可寫）、`tmp/`（沙箱內可寫）
     - `judge`：`work_dir = run_root / "staging"`（由父程序組裝盲測包；進入沙箱後為唯讀）、`session/`（沙箱內可寫）、`tmp/`（沙箱內可寫）
     - `validate`：`work_dir = run_root / "work"`（進入沙箱後為唯讀）、`session/`（沙箱內可寫）、`tmp/`（沙箱內可寫）
   - 結束時於 `finally` 區塊保證遞迴清除該 `<stage>-<uuid>` 目錄，確保不殘留暫存資料。

---

## 3. 設定檔與 CLI 介面契約

### 3.1 `config.py` 新增 `SandboxConfig`
在 `src/fair_eval/config.py` 新增 `SandboxConfig` 並掛載於 `BenchmarkConfig`（具預設值，既有的 `config/models.yaml` 不需修改即可自動啟用嚴格沙箱）：

```python
class SandboxConfig(BaseModel):
    mode: Literal["auto", "seatbelt", "off"] = "auto"
    extra_read_paths: list[str] = Field(default_factory=list)
    extra_write_paths: list[str] = Field(default_factory=list)
```

`BenchmarkConfig` 擴充為：

```python
class BenchmarkConfig(BaseModel):
    defaults: DefaultsConfig = Field(default_factory=DefaultsConfig)
    judge: JudgeConfig
    models: list[ModelSpec]
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
```

設定驗證規則：
- `extra_read_paths` 與 `extra_write_paths` 不可包含空白字串。
- 支援 `~` 家目錄展開（`os.path.expanduser`）。

### 3.2 額外白名單安全重疊檢查（`validate_extra_paths`）
由於採用方案 B（嚴格封鎖整個 `~` 與 `/Volumes`），`extra_read_paths` 與 `extra_write_paths` 是提供給特殊認證檔（例如 `~/.aws`、`~/.config/gcloud`、或需寫入刷新的 OAuth token 檔）的必要擴充口，但絕不能成為繞過隔離的漏洞：

- 將每個路徑做 `Path(os.path.expanduser(p)).resolve()` 正規化。
- 禁止出現根目錄 `/`、`HOME_REAL` 整包目錄、或 `/Volumes` 整包目錄。
- 禁止與任何敏感邊界重疊——若該路徑等於、為祖先目錄（ancestor）、或為子孫目錄（descendant）於以下任一目標，一律拋出 `ValueError`：
  - 所有 `deny_paths`（`output_dir`、`evals_dir`、`config.parent`、`project_root`）
  - `sandbox_parent`（防止開洞看見其他併發沙箱）

### 3.3 `cli.py` 變更
1. 新增共用選項：
   `NoSandboxOption = Annotated[bool, typer.Option("--no-sandbox", help="Disable OS-level sandbox (unsafe; for debugging or non-macOS)")] = False`
2. 套用於以下四個子命令：`validate`、`run`、`judge`、`all`（`prepare` 與 `report` 不執行受測模型或盲測 Judge，不需變更）。
3. **停用警告**：當 `no_sandbox=True` 或 `cfg.sandbox.mode == "off"` 時，終端機顯式印出黃色警告：
   `Warning: OS-level sandbox is disabled; candidates/judge can access local files.`
4. **組裝 `deny_paths`**：CLI 層統一計算並去重以下路徑的 `resolve()`（同時保留 symlink 原路徑以防繞過）傳給 `validate`、`run_matrix`、`judge_matrix`：
   - `output_dir`
   - `evals_dir`
   - `config.parent`
   - `Path.cwd()`（專案根目錄）
5. **`validate` 階段沙箱預檢**：
   - 先呼叫 `backend.check_available()` 確認沙箱機制正常（Fail-closed）。
   - 當使用非 `NoopSandbox` 時，直接在嚴格沙箱（`stage="validate"`）內執行 `validate_omp_models()`（`omp models --json`）。此舉確保在花費任何模型 token 前，就能立即發現本機 `omp` 設定是否需要額外加入 `extra_read_paths`／`extra_write_paths`。

### 3.4 產物中繼資料擴充（`run.json` 與 `judge.json`）
- `RunResult`（`omp_runner.py`）與 `JudgeResult`（`judge.py`）皆新增選填欄位：
  `sandbox_backend: str | None = None`（記錄實際使用的後端名稱，如 `"seatbelt"` 或 `"off"`）。
- `RunResult.command_args` **維持記錄遮罩後（redacted）的邏輯 `omp` 命令參數**（以 `<prompt>` 取代 prompt 本文），不把冗長的多行 Seatbelt `.sb` profile 塞進 `run.json`，維持報表可讀性與既有測試相容。

---

## 4. 嚴格 Seatbelt SBPL 規則與環境淨化

### 4.1 SBPL 規則分層（Last-Match-Wins）
macOS Seatbelt 採「後寫規則優先（last match wins）」且**不會自動解析 symlink**。因此所有路徑在生成 SBPL 前，皆須執行 `Path.resolve()` 取得實體路徑（例如 `/tmp` → `/private/tmp`），並透過專用跳脫函式（處理 `\` 與 `"` 等特殊字元）嵌入 SBPL 字串，避免規則注入或語法錯誤。

規則由上而下分為四層：

1. **第一層：基礎系統相容**
   - `(version 1)`
   - `(allow default)`
   - 保留系統二進位檔與動態庫（`/usr`、`/System`、`/Library`、`/opt/homebrew`）、Mach/IPC 通訊、DNS 解析與對外網路連線（LLM API 呼叫與 `opencode-go-chart` 題目所需的 `web_search`）。
2. **第二層：寫入牢籠（Default-Deny Write）**
   - `(deny file-write*)`：全域禁止所有寫入。
   - 僅白名單放行以下寫入目標：
     - 必要裝置節點（literal 與受控 regex）：`/dev/null`、`/dev/zero`、`/dev/random`、`/dev/urandom`、`/dev/tty`、`/dev/dtracehelper`、`/dev/fd`（subpath），以及 `/dev/ttys*`（`^/dev/ttys[0-9]+$`）。
     - `(subpath "<session_dir_real>")`
     - `(subpath "<tmp_dir_real>")`
     - **僅當 `spec.work_writable` 為 `True` 時**（即 `run` 階段）：`(subpath "<work_dir_real>")`；`judge` 的 `staging/` 與 `validate` 的 `work/` 不在此列，保持嚴格唯讀。
     - 經 `validate_extra_paths` 核可的每個 `extra_write_paths`（檔案用 `literal`，目錄用 `subpath`）。
3. **第三層：嚴格封鎖讀取（Strict Deny-Read）**
   - `(deny file-read* (subpath "<HOME_REAL>"))`：封鎖整個家目錄 `~`，徹底隔絕個人檔案與 `~/.omp/`、`~/.pi/` 內所有歷史資料。
   - `(deny file-read* (subpath "/Volumes"))`：封鎖所有外接與資料磁區。
   - `(deny file-read* (subpath "<sandbox_parent_real>"))`：封鎖共用沙箱父目錄，阻斷同時執行的其他候選模型或 Judge 互相窺探。
   - 對 `spec.deny_paths` 內每個路徑 `d`（包含 `d.resolve()` 與未解析的 `d`）：`(deny file-read* (subpath "<d>"))` —— 即使使用者以 `--output-dir /tmp/my-out` 將輸出放在 `~` 與 `/Volumes` 之外，依然無法讀取。
4. **第四層：最小必要讀取白名單（Minimal Read Allowlist）**
   - **祖先目錄僅允許中繼資料（`file-read-metadata`）**：
     自動計算所有白名單路徑的祖先鏈（例如 `/`、`HOME_REAL`、`HOME_REAL/.omp`、`HOME_REAL/.omp/agent`、`/Volumes` 等，排除過於寬泛的根節點列舉），放行 `(allow file-read-metadata (literal "<ancestor>"))`。這讓底層 `stat`/`realpath`/`open` 可沿路徑定位目標檔案，同時 `ls ~`、`ls /Volumes`、`ls ~/.omp/agent` 依然直接回傳 `Operation not permitted (EPERM)`。
   - **`omp` 最小唯讀認證與設定檔**（存在於本機時才加入，預設全部唯讀）：
     - `HOME_REAL/.omp/agent/agent.db`、`agent.db-wal`、`agent.db-shm`
     - `HOME_REAL/.omp/agent/models.db`、`models.db-wal`、`models.db-shm`
     - `HOME_REAL/.omp/agent/models.yml`、`config.yml`、`codex-client-version.json`
     - `HOME_REAL/.omp/install-id`
     - `(subpath "<HOME_REAL>/.omp/natives")`
   - **明確排除（維持 Denied）**：`~/.omp/agent/sessions/`、`history.db*`、`memories/`、`blobs/`、`custom-session-files/`、`AGENTS.md`、`extensions/`、`~/.omp/logs/`、`~/.omp/debug/`、`~/.omp/stats.db*`、`~/.pi/`。
   - **本次專屬執行目錄**：
     - `(allow file-read* (subpath "<run_root_real>"))`（涵蓋該次的 `work/` 或 `staging/`、`session/`、`tmp/`，以及 `extra_ro_files` 如 `judge` 的 `schema.json`）。
   - **執行檔與使用者核可白名單**：
     - 透過 `shutil.which(spec.omp_bin)` 解析並 `resolve()` 取得 `omp_bin` 實體路徑，若不在 `deny_paths` 與 `sandbox_parent` 內，以 `literal` 放行讀取；若 `omp` 為 symlink 指向 Homebrew Cellar 目錄（如 `/opt/homebrew/Cellar/omp/<ver>/bin/omp`），亦放行其 `literal`（系統 `/opt/homebrew` 本身未被 deny）。
     - 經 `validate_extra_paths` 核可的 `extra_read_paths` 與 `extra_write_paths`（檔案用 `literal`，目錄用 `subpath`）。

> **實務備註（OAuth Token Refresh 與 SQLite WAL）**：
> 已於本機（macOS 27.2 + `omp 19.5.1`）實測驗證，在 `~/.omp/agent/agent.db*` 與 `models.db*` 僅開放唯讀、且作業系統 `cwd` 設於暫存目錄的情況下，`omp models --json` 與 `omp render-system` 皆可成功執行（exit code 0），且 `ls ~`、`ls /Volumes`、`ls ~/.omp/agent/sessions` 與讀取 `output/` 皆精準回傳 `Operation not permitted`。若未來接入的 provider 必須在執行期間把更新後的 OAuth token 寫回本機檔案，使用者可透過 `sandbox.extra_write_paths` 顯式放行該單一檔案，無需關閉整體沙箱。

### 4.2 子程序環境變數淨化與 `cwd` 規範
1. **OS `cwd` 必須設為 `spec.work_dir`**：
   - `asyncio.create_subprocess_exec` 與 `subprocess.run` 啟動子程序時，務必傳入 `cwd=str(spec.work_dir)`。
   - 若直接繼承父程序的 `cwd`（通常位於被封鎖的 `/Volumes/.../fair-eval`），`omp` 啟動階段呼叫 `uv_cwd()` 會立即拋出 `EPERM` 失敗。
2. **環境變數淨化規則（`sanitize_env`）**：
   - 移除洩漏主機／虛擬環境路徑的變數：`VIRTUAL_ENV`、`OLDPWD`。
   - 重設工作與暫存路徑：`PWD = str(spec.work_dir)`、`TMPDIR = str(spec.tmp_dir)`。
   - 過濾 `PATH`：拆解既有 `PATH` 條目，移除落入任何 `deny_paths`（例如專案 `.venv/bin`）或 `HOME_REAL`（除非該條目明確位於 `extra_read_paths` 之內）的路徑，保留 `/opt/homebrew/bin`、`/usr/local/bin`、`/usr/bin`、`/bin`、`/usr/sbin`、`/sbin` 等系統工具鏈。既可避免洩漏專案路徑，也防止模型執行 `bash` 呼叫 `python3` 時誤觸被 Seatbelt 封鎖的 `.venv`。
   - 保留 `HOME`、`LANG`、`LC_*`、TLS／proxy 設定（`SSL_CERT_FILE`、`HTTPS_PROXY` 等）以及各 provider `*_API_KEY` 環境變數。

---

## 5. `run` 與 `judge` 執行資料流

所有沙箱工作區統一建立在權限 `0700` 的 `<TMPDIR>/fair-eval-sandboxes/`（實體路徑 `/private/tmp/fair-eval-sandboxes/`）之下：

```text
/private/tmp/fair-eval-sandboxes/          ← 預設禁止讀取（阻斷跨 run／judge 橫向窺探）
├── run-<uuid>/                            ← 僅當次 run 子程序可讀取
│   ├── work/                              ← --cwd 與 OS cwd（可讀寫，不含 model/trial 名稱）
│   ├── session/                           ← --session-dir（可讀寫）
│   └── tmp/                               ← TMPDIR（可讀寫）
└── judge-<uuid>/                          ← 僅當次 judge 子程序可讀取
    ├── staging/                           ← --cwd 與 OS cwd（嚴格唯讀）
    │   ├── artifacts/
    │   ├── screenshots/
    │   ├── references/                    ← 可選
    │   └── verify_summary.json
    ├── session/                           ← --session-dir（可讀寫）
    ├── tmp/                               ← TMPDIR（可讀寫）
    └── schema.json                        ← 唯讀（--output-schema）
```

### 5.1 `run` 階段流程（`omp_runner.py`）
`run_candidate` 與 `run_matrix` 新增選填參數：`sandbox: SandboxBackend | None = None`、`sandbox_cfg: SandboxConfig | None = None`、`deny_paths: Sequence[Path] = ()`。

1. **斷點續跑檢查**：維持既有邏輯，先檢查目標 `pair_dir = output/<trial>/<model>/<eval>/` 內的 `.fair-eval/run.json`；若 `not force` 且 `status == "ok"`，直接回傳快取結果。
2. **配置隔離工作區**：透過 `with sandbox_workspace("run") as ws:` 建立獨立的 `work/`、`session/`、`tmp/`。
3. **組裝並包裹命令**：
   - `build_candidate_command(..., pair_dir=ws.work_dir, session_dir=ws.session_dir)` 生成邏輯 `omp` 命令（用於 `command_args` 記錄與實際執行）。
   - 呼叫 `backend.prepare_command(cmd, spec)` 取得 `SandboxedCommand`（含 `argv`、`cwd=ws.work_dir`、`env`）。
4. **執行子程序與雙層超時**：以 `start_new_session=True`、`cwd=sandboxed.cwd`、`env=sandboxed.env` 啟動 `omp`，維持既有 `hard_timeout` 與 process group 終止保護。
5. **安全回存產物與中繼資料**（無論 `status` 為 `ok`、`max_cost`、`timeout`、`error` 皆執行）：
   - 檢查並清空重建目標 `pair_dir`（`ensure_within_dir(pair_dir, output_dir)`）。
   - 使用既有的 `iter_safe_pair_files(ws.work_dir)` 遍歷受測模型產生的檔案（自動拒絕 symlink 與任何越界目標，防止符號連結逃逸），安全複製回 `pair_dir`。
   - 建立 `pair_dir / ".fair-eval"`，寫入 `omp-events.jsonl`、`stderr.log`、`session.jsonl` 與 `run.json`（含 `sandbox_backend=backend.name`）。
6. **清理沙箱**：離開 `with sandbox_workspace(...)` 時保證清除 `run-<uuid>/`。

### 5.2 `judge` 階段流程（`judge.py`）
`judge_candidate` 與 `judge_matrix` 新增選填參數：`sandbox: SandboxBackend | None = None`、`sandbox_cfg: SandboxConfig | None = None`、`deny_paths: Sequence[Path] = ()`。

1. **前置檢查與快取**：維持既有的 `verify.json` 檢查、`judge.json` 快取判斷，以及無 HTML 時跳過評分的邏輯（跳過評分時 `sandbox_backend` 可為 `None`）。
2. **配置唯讀評審工作區**：透過 `with sandbox_workspace("judge") as ws:` 建立 `staging/`（`ws.work_dir`）、`session/`、`tmp/`。
3. **組裝盲測包**：將 `schema.json` 寫入 `ws.run_root / "schema.json"`，呼叫 `stage_blind_bundle(..., staging_dir=ws.work_dir)` 將候選程式碼、匿名截圖、去識別 `verify_summary.json` 與 `references/` 複製至 `staging/`。
4. **包裹並執行 Judge**：
   - 建立 `SandboxSpec(..., stage="judge", work_dir=ws.work_dir, work_writable=False, extra_ro_files=(schema_path,), ...)`。
   - 最多重試兩次（每次使用 `ws.session_dir / f"attempt-{attempt}"`），每次以 `cwd=sandboxed.cwd`、`env=sandboxed.env` 啟動受沙箱保護的 `omp`。
5. **寫入與清理**：於目標 `pair_dir / ".fair-eval/judge.json"` 寫入評分結果（含 `sandbox_backend=backend.name`），離開 context manager 時自動清除 `judge-<uuid>/`。

---

## 6. 錯誤處理與 Fail-closed 策略

### 6.1 後端解析與 Fail-closed 決策矩陣

| `--no-sandbox` | `sandbox.mode` | 作業系統 | 解析結果 | `check_available()` 失敗行為 |
| :--- | :--- | :--- | :--- | :--- |
| `True` | 任意 | 任意 | `NoopSandbox`（印出黃色警告） | N/A |
| `False` | `"off"` | 任意 | `NoopSandbox`（印出黃色警告） | N/A |
| `False` | `"auto"` | `darwin` | `SeatbeltSandbox` | 拋出 `SandboxUnavailableError`，中止指令（exit 1） |
| `False` | `"auto"` | 非 `darwin` | 直接拋出 `SandboxUnavailableError`（提示需顯式使用 `--no-sandbox` 或 `sandbox.mode: "off"`） | — |
| `False` | `"seatbelt"` | `darwin` | `SeatbeltSandbox` | 拋出 `SandboxUnavailableError`，中止指令（exit 1） |
| `False` | `"seatbelt"` | 非 `darwin` | 直接拋出 `SandboxUnavailableError` | — |

### 6.2 `SeatbeltSandbox.check_available()` 真實強制力探針
`check_available()` 不僅檢查 `/usr/bin/sandbox-exec` 是否存在，還必須透過最小探針驗證核心封鎖真的有效：
- 建立一個臨時目錄，啟動 `/usr/bin/sandbox-exec` 搭配 `(version 1)(allow default)(deny file-read* (subpath "<probe_dir>"))` 嘗試讀取該目錄下的檔案。
- 必須確認該探針回傳非零退出碼（無法讀取），否則代表環境（例如受限容器內不允許巢狀 Seatbelt）無法強制隔離，立即拋出 `SandboxUnavailableError`。

### 6.3 執行期失敗分層與診斷
1. **啟動前失敗（`SandboxUnavailableError`）**：屬於基礎隔離不成立，直接中止整個 `validate`、`run` 或 `judge` 指令（由 `cli.py` 的 `_cli_error_guard` 捕捉並以 exit code 1 退出），絕不偽裝成單一模型執行失敗或靜默降級。
2. **中斷與資源回收**：若執行期間發生 `TimeoutError`、`KeyboardInterrupt` 或非預期例外，先確保透過 `_terminate_process_group`／`_kill_process_group` 終止子程序群組後，再執行 `sandbox_workspace` 的 `finally` 目錄清理。
3. **沙箱內 `EPERM` 診斷提示**：若候選模型或 Judge 的 `stderr` 出現 `Operation not permitted` 或 `EPERM`，且最後 `status == "error"`（或 Judge 失敗），在 `RunResult.error` / `JudgeResult.error` 末尾附加簡短提示，引導使用者檢查是否因嚴格白名單攔截（可於 `models.yaml` 的 `sandbox.extra_read_paths` / `extra_write_paths` 增補白名單，或以 `--no-sandbox` 除錯）。

---

## 7. 測試策略與驗證計畫

### 7.1 新增沙箱單元測試與真實 Seatbelt 整合測試（`tests/test_sandbox.py`）
1. **單元測試（跨平台離線）**：
   - SBPL profile 生成驗證：路徑 `resolve()` 正規化、特殊字元跳脫、`run`（`work/` 可寫）與 `judge`（`staging/` 不可寫）規則差異。
   - `validate_extra_paths` 安全性測試：拒絕 `/`、`~`、`/Volumes`，以及任何與 `output_dir`、`evals_dir`、`project_root`、`sandbox_parent` 重疊、包夾或子孫路徑。
   - `sanitize_env` 測試：確認刪除 `VIRTUAL_ENV`／`OLDPWD`，重寫 `PWD`／`TMPDIR`，並正確從 `PATH` 剔除 `.venv/bin` 與家目錄路徑。
   - Fail-closed 測試：模擬非 macOS 平台、模擬 `sandbox-exec` 缺失或探針放行時，必拋 `SandboxUnavailableError`；驗證 `--no-sandbox` 與 `sandbox.mode: "off"` 正確解析為 `NoopSandbox`。
2. **真實 macOS Seatbelt 探測測試（`@pytest.mark.skipif(sys.platform != "darwin", ...)`）**：
   實際啟動 `/usr/bin/sandbox-exec` 執行 Python 探針，實證以下行為全數成立：
   - 讀取模擬的 `output_root`（其他模型結果與 `_references/`）→ 觸發 `PermissionError (EPERM)`
   - 讀取模擬的 `project_root`（`evals/*/eval.yaml`）→ 觸發 `PermissionError (EPERM)`
   - 列舉 `$HOME`（`os.listdir(home)`）、列舉 `/Volumes`、讀取 `~/.omp/agent/sessions` → 觸發 `PermissionError (EPERM)`
   - **併發橫向隔離**：建立兩個相鄰沙箱 `run-A` 與 `run-B`，確認執行於 `run-A` 的子程序無法讀取 `run-B/work/secret.txt`（`PermissionError`）
   - **寫入牢籠**：`run` 階段可寫入 `work/`、`session/`、`tmp/`，但寫入外部路徑觸發 `PermissionError`；`judge` 階段連寫入 `staging/` 內的檔案也觸發 `PermissionError`
   - **中立 `cwd`**：子程序內看到的 `os.getcwd()` 為中性暫存工作路徑，不含 `model_slug`、`trial_id` 或 `output/`

### 7.2 既有模組與管線測試更新
- `tests/test_config.py`：驗證 `SandboxConfig` 預設值、合法配置與違法 `extra_read_paths`/`extra_write_paths` 拒絕邏輯。
- `tests/test_omp_runner.py`：驗證沙箱化執行後產物能正確回存 `output/`、symlink 產物被 `iter_safe_pair_files` 攔截、`sandbox_backend` 正確寫入 `run.json`，以及 `NoopSandbox` 與 `SeatbeltSandbox` 兩種路徑。
- `tests/test_judge.py`：驗證 `judge` 在沙箱下無法寫入 `staging/`、`sandbox_backend` 寫入 `judge.json`，且盲測隔離契約不變。
- `tests/test_e2e_pipeline.py`：驗證 `validate`、`run`、`judge`、`all` 與 `--no-sandbox` CLI 參數端對端行為（Mock `omp` 搭配可配置的沙箱行為或 macOS 真實沙箱執行）。

### 7.3 文件同步
- 更新 `README.md`：說明預設啟用的 macOS Seatbelt 嚴格白名單沙箱隔離邊界、`config/models.yaml` 的 `sandbox:` 區塊用法（`mode`、`extra_read_paths`、`extra_write_paths`），以及 `--no-sandbox` 除錯選項與實機相容性注意事項。
