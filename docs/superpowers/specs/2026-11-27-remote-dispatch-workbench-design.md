# 遠端選片與本地推論工作台（`/dispatch/`）設計規格

日期：2026-11-27  
狀態：實作中

## 1. 背景與目標

使用者希望在外使用個人裝置（iPhone、MacBook Air，皆已位於同一 Tailscale 私網 `100.64.0.0/10`）打開窩室夜祭配色（OURSPACE Night Festival）網頁介面：
1. **挑選或上傳比賽影片**（支援 Google Drive 資料夾 ID、WSL 本地既有批次 `~/bx/videos/*`、以及手機／瀏覽器直接上傳 `.mp4`）；
2. **將重算力推論留在本地 WSL + RTX 3090**，以單一背景佇列依序執行，避免並發搶占 VRAM；
3. **推論完成後直接在 `/judge/` 唯讀檢視原片、即時疊加框、軌跡與覆核原因**，並可切換歷史 `web-*` run 或刪除舊 `web-*` run 釋放硬碟空間。

---

## 2. Grill-Me 對齊決策紀錄

| 決策面向 | 使用者選定方案 |
|---|---|
| **對外連線與權限範圍** | 僅使用者本人使用；伺服器僅綁定／允許 Loopback（`127.0.0.1`、`localhost`）與 Tailscale 介面（`100.64.0.0/10` CGNAT 網段、本機 `100.100.10.20` 及 `*.ts.net`），拒絕一般區網 `192.168.*` 與公網直連。 |
| **視覺主題** | 全面採用窩室 OURSPACE 夜祭配色（深藍夜底 `#14213a` / `#0f1a2e`、夜色卡片 `#1d2f4f`、和紙暖白 `#f1e6d2`、朱紅 `#c23a2e`、提燈金 `#d9a441` / `#e9b95a`、襯線標題 `Noto Serif TC`）。 |
| **影片來源入口（三合一）** | 1. **Google Drive**：貼上資料夾網址或 Folder ID 列出 `.mp4`（自動保存常用資料夾書籤，並支援設定預設比賽根目錄 ID；維持 `rclone` `drive.readonly`）。<br>2. **WSL 本地批次**：瀏覽 `~/bx/videos/*` 子目錄與 `.mp4`。<br>3. **手機／網頁直傳**：串流上傳 `.mp4`（附即時進度條與 `ffprobe` 驗證）。 |
| **`/judge/` 互動邊界** | **維持純唯讀檢視**（只看原片疊加框、軌跡與 AI 結果／覆核原因，不在網頁提供改判存檔）。 |
| **Run 與影片存放結構** | 每次送件建立獨立目錄 `runs/web-YYYYMMDD-HHMMSS-<slug>/`，雲端下載與網頁上傳的 `.mp4` 存於該 run 內部的 `videos/`（WSL 本地批次選片則建立唯讀 symlink 不重複佔空間），方便連同該次 `web-*` run 一併刪除以省硬碟空間。 |
| **歷史 Run 切換與清理** | `/judge/` 支援切換查看不同歷史 run；`/dispatch/` 歷史列表提供「刪除此 web run」按鈕（前端二次確認，後端嚴格限制僅能刪除 `runs/web-*` 且含有 `.bx-web-run` 標記檔之目錄，絕不觸碰舊實驗 `runs/`、`calib/` 或 `~/bx/videos/`）。 |
| **推論管線參數與開關** | 預設採用高速標準管線（TensorRT 優先、動態校準、兩顆追蹤、場地關鍵點、關閉 VLM）；內建 **「穩定預設」** 與 **「實驗全開 (E1~E4c+E9)」** 一鍵切換，展開進階選單可單獨勾選 `E1`、`E1b`、`E1c`、`E1d`、`E4`、`E4b`、`E4c`、`E9` 與 `VLM`。 |
| **任務控制** | 單一 GPU Worker 佇列；支援取消 `queued` 任務，並支援「中止執行中推論」（對整個子行程群組發送 `SIGTERM` → 逾時 `SIGKILL`，連同 `ffmpeg` 解碼子行程一併安全釋放 RTX 3090）。 |

---

## 3. 目錄結構與不可變護欄

每個由網頁建立的推論批次位於 `<runs_root>/web-<YYYYMMDD>-<HHMMSS>-<slug>/`：

```text
runs/
├── _web_dispatch/
│   └── bookmarks.json          # Google Drive 常用資料夾書籤 (id, label, added_at)
└── web-20261127-164000-match1/
    ├── .bx-web-run             # 標記檔（刪除 API 必須驗明此檔與目錄前綴 web- 才允許刪除）
    ├── job.json                # 任務狀態、來源清單、勾選的實驗開關、時間戳、錯誤訊息
    ├── configs/                # 依本次勾選開關產生的獨立 YAML（絕不修改 config/*.yaml 原檔）
    │   ├── dynamic_calibration.yaml
    │   ├── identity.yaml
    │   ├── finish_fusion.yaml
    │   └── stadium_finder.yaml
    ├── videos/                 # rclone 拉取或上傳的 .mp4（WSL 本地選片則為指向 ~/bx/videos/... 的 symlink）
    ├── result/                 # bxjudge run --out 輸出目錄（與 calib/ 完全分離）
    └── run.log                 # 即時標準輸出／錯誤日誌（供解析已完成支數與顯示尾端進度）
```

### 安全與正確性護欄
1. **零污染既有設定與研究資料**：
   - 專案 `config/*.yaml`、`calib/`、`~/bx/videos/` 與非 `web-*` 的 `runs/*` 一律唯讀。
   - 刪除 API 雙重驗證：`run_id` 必須符合 `^web-[0-9]{8}-[0-9]{6}-[a-z0-9_-]{1,32}$`，解析後路徑必須位於 `runs_root` 底下，具有 `.bx-web-run` 標記檔，且狀態不得為執行中（執行中須先中止）。
2. **檔名與 Folder ID 消毒**：
   - Google Drive Folder ID 支援從完整網址 `https://drive.google.com/drive/folders/<ID>?...` 自動擷取，並嚴格驗證 `^[A-Za-z0-9_-]{10,120}$`（絕不允許 `-` 開頭變成 `rclone` 旗標）。
   - 上傳與雲端挑選的檔名一律取純 basename、過濾非法字元、強制 `.mp4` 副檔名；上傳完成後執行 `ffprobe` 確認至少含有一條有效視訊軌才允許排入推論（無效檔案立即移除並回報 422）。
3. **網路來源檢查**：
   - `workbench_server.py` 支援 `--bind`（預設 `127.0.0.1`，傳入 `--tailscale` 時自動偵測本機 `100.64.0.0/10` Tailscale IP 額外啟動或綁定）與嚴格的 Client IP + `Host` / `Origin` 驗證：僅允許 `127.0.0.1`、`::1`、`100.64.0.0/10`（CGNAT Tailscale 網段），且 `Origin`（若有）必須與請求 `Host` 同源，阻絕跨站請求偽造（CSRF）與區網 `192.168.*` 存取。

---

## 4. API 介面設計

所有選片與佇列端點掛載於 `/api/dispatch/` 下：

| 方法與路徑 | 用途 |
|---|---|
| `GET /api/dispatch/config` | 取得預設實驗開關狀態、預設 Google Drive 根目錄 ID（若有）、可用本地批次摘要 |
| `GET /api/dispatch/gdrive?folder=<url_or_id>` | 呼叫 `rclone lsjson` 唯讀列出該資料夾下的子資料夾與 `.mp4`（含大小、修改時間） |
| `GET /api/dispatch/bookmarks` / `POST /api/dispatch/bookmarks` | 讀取／新增或移除常用 Google Drive 資料夾書籤 |
| `GET /api/dispatch/local?batch=<name>` | 列出 `~/bx/videos/` 下的批次資料夾與 `.mp4` 清單 |
| `POST /api/dispatch/jobs` | 建立新推論任務（來源可為 `gdrive` 檔案清單或 `local` 檔案清單，含 `label` 與 `flags` 設定），排入單一佇列 |
| `POST /api/dispatch/upload?label=<slug>&flags=<json>` | 串流上傳 1～多個 `.mp4`（或單檔多次附加至草稿批），驗證 `ffprobe` 後排入單一佇列 |
| `GET /api/dispatch/jobs` | 列出所有佇列中／執行中／歷史 `web-*` 任務狀態、進度（`done_videos / total_videos`）與日誌摘要 |
| `POST /api/dispatch/jobs/<id>/cancel` | 取消 `queued` 任務，或安全中止 `fetching` / `running` 子行程群組 |
| `DELETE /api/dispatch/jobs/<id>` | 刪除已結束之 `web-*` 目錄（含其 `videos/` 與 `result/`）釋放磁碟空間 |
| `GET /api/dispatch/runs` | 列出可供 `/judge/` 切換檢視的已完成 runs（含初始 `--judge-run` 與所有已完成 `web-*` runs） |
| `GET /api/dispatch/runs/<id>/index.json` | 動態回傳指定 run 的 `judge_view` 索引（快取於記憶體，run 不變不重算） |
| `GET /api/dispatch/runs/<id>/data/<key>.json` | 動態回傳指定 run 單一回合之檢視 payload（影片 `src` 自動對應 `/video/<id>/<name>`） |

---

## 5. 前端與 Storybook 狀態設計

1. **導覽列擴充（`workbench_theme.py`）**：
   - `NAV` 新增 `("/dispatch/", "選片推論", "dispatch")`，置於「總覽」與「回合裁判」之間。
2. **`/dispatch/` 頁面結構（`dispatch.html` + `dispatch.css` + `dispatch.js`）**：
   - **左欄：影片來源挑選器**（三個切換頁籤：`Google Drive 雲端`、`WSL 本地批次`、`手機／電腦直傳`）＋ 批次名稱輸入框 ＋ 預設組按鈕（`穩定預設` / `實驗全開`）與摺疊進階實驗開關（`E1`、`E1b`、`E1c`、`E1d`、`E4`、`E4b`、`E4c`、`E9`、`VLM`）＋「送交 RTX 3090 推論」主按鈕。
   - **右欄：GPU 佇列與歷史紀錄**（即時輪詢顯示目前執行中進度條、即時 log 尾端、`中止推論` 按鈕；歷史卡片提供 `查看判決 →` 跳轉 `/judge/?run=<id>` 與二次確認 `刪除釋放空間` 按鈕）。
3. **`/judge/` 歷史 Run 切換列與可開關參考圖遮罩（`judge_view.js`）**：
   - **歷史 Run 切換列**：若 `GET /api/dispatch/runs` 可用且有資料，自動在回合清單上方顯示夜祭風格「檢視批次」下拉選單，切換後更新 `?run=<id>` 載入對應回合與原片串流；靜態環境無此 API 時自動隱藏，100% 相容既有測試與靜態部署。
   - **可開關戰鬥盤參考圖遮罩（`#show-ref-mask` / `#g-ref-mask`）**：
     - 播放器控制列提供 `☑ 參考圖遮罩` 勾選開關，隨時可在原片或無影片舞台上開啟／關閉。
     - 遮罩圖層置於 `<video>` 之上、陀螺追蹤框與軌跡之下：場地外框以外以 `evenodd` 半透明壓暗凸顯盤面，內部繪製 **綠色 Xtreme 加速齒軌（依 ③ Xtreme 口袋對向自動定位 U 形缺口）**、**① 戰鬥區（Spin 1 分／Burst 2 分）**、**② 左右 Over 口袋（2 分）**、**③ 中央 Xtreme 口袋（3 分）** 與 ①②③ 圓標。
     - 若該回合具可用發射參照區域（`geometry.zones`），遮罩自動依該鏡位多邊形投射；若無可用幾何則退回標準正射遮罩並於右下角明確標註「非逐格對位／無可用場地幾何」。
   - 中欄另附可展開之「場地分區參考圖」靜態向量圖與計分規則對照說明。
4. **Storybook 合成狀態（`storybook/stories/`）**：
   - `工作台/選片推論`（`dispatch.stories.js`）：`雲端硬碟選片與推論佇列`、`展開實驗全開設定`、`WSL本地批次選片`、`手機直傳面板`、`雲端資料夾讀取失敗`。
   - `工作台/回合裁判`（`judge.stories.js`）：新增 `歷史批次切換`，且合成 `ZONES` 與可開關參考圖遮罩 1:1 對齊。
   - `主題/HUD 元件`（`theme.stories.js`）：新增互動式 `場地分區參考圖`（含 Mask 開關預覽）。
