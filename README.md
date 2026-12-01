# bxjudge

**Beyblade X 比賽影片的本機 AI 裁判系統（Local AI Referee for Beyblade X）**

![Platform](https://img.shields.io/badge/Platform-WSL2%20Ubuntu-orange?logo=ubuntu)
![Python](https://img.shields.io/badge/Python-3.12%20(uv%20%2F%20Hatchling)-blue?logo=python)
![GPU](https://img.shields.io/badge/Inference-RTX%203090%20%2F%20CUDA-76B900?logo=nvidia)
![Privacy](https://img.shields.io/badge/Privacy-100%25%20Local-success)

> 全流程於本機 **WSL2 Ubuntu + GPU** 執行，影片、影格、標註與模型權重皆不上傳雲端。證據不足、身分不明或低信心（`< 0.55`）回合一律標記 `needs_review` 交由人工覆核，不跳過覆核硬判 X／B。

---

## 核心特色

- **全本機與隱私保護**：`rclone` 唯讀同步（`drive.readonly`）、本機解碼推論、本機 Ollama VLM 輔助；`data/`、`runs/`、`weights/`、`calib/`、`results/` 皆排除於 Git 之外。
- **動態場地校準與遮罩追蹤**：支援手動校準、自動對位（`autocalib`）與 YOLO26-pose 10 關鍵點集成逐格追蹤，精準標定戰鬥區、Over 過界口、Xtreme 極限區與齒軌（Rail）。
- **雙陀螺追蹤與事件判定**：結合 RF-DETR / YOLO26 偵測、雙目標追蹤、碰撞局部 Re-ID 與 Python/OpenCV 幾何判定，分析 Spin / Over / Burst / Xtreme 終結與發射檢查。
- **證據分層與人工覆核工作台**：低信心或有阻斷原因的片段自動進入覆核清單（`bxjudge review` / Workbench UI），並支援隨機抽樣稽核（`audit-sample`）與門檻校正（`tune`）。

---

## 系統架構與流程

![bxjudge 系統架構圖](https://raw.githubusercontent.com/Anxin10/bxjudge/demo-verdicts/screenshots/architecture.png)

---

## 演示與判例展示

以下演示短片擷取自 `web-20261130-163717-20261119` 與 `web-20261130-155002-20261119`（設定：`all_on` + 舊版場地關鍵點 `stadium-keypoints-20261112`，`review_confidence = 0.55`）。純 MP4 短片與完整 `metadata.json` 存放於 [`demo-verdicts`](https://github.com/Anxin10/bxjudge/tree/demo-verdicts) 分支（無 GIF）。畫面皆疊加 **場地分區遮罩**（綠：戰鬥區／橘：Over／紅：Xtreme／亮綠：Rail）、**陀螺偵測框與信心值**、**軌跡線**，以及頂部的 **場地校正與判決信心值 HUD**。

### 1. 產出終結判決範例（[`success/`](https://github.com/Anxin10/bxjudge/tree/demo-verdicts/success)）

| Xtreme 終結 (`20261119_235715` R1) | Spin 終結 (`20261119_235507` R1) |
| :---: | :---: |
| ![20261119_235715_r1_xtreme_B](https://raw.githubusercontent.com/Anxin10/bxjudge/demo-verdicts/screenshots/20261119_235715_r1_xtreme_B.png) | ![20261119_235507_r1_spin_B](https://raw.githubusercontent.com/Anxin10/bxjudge/demo-verdicts/screenshots/20261119_235507_r1_spin_B.png) |
| `163717` (`20261112` 關鍵點)：勝方 `B` · 信心 `0.92` (`needs_review=False`) · 場地 `keypoints 0.83`<br>[觀看 MP4 (`2.81s–8.31s`)](https://github.com/Anxin10/bxjudge/blob/demo-verdicts/success/20261119_235715_r1_xtreme_B.mp4) | `163717` (`20261112` 關鍵點)：勝方 `B` · 信心 `0.93` (`needs_review=True`) · 場地 `keypoints 0.80`<br>[觀看 MP4 (`20.67s–26.17s`)](https://github.com/Anxin10/bxjudge/blob/demo-verdicts/success/20261119_235507_r1_spin_B.mp4) |

- 其他判例（`155002`，`all_on` + `20261112` 關鍵點）：
  - [`20261119_201809_r1_over_X.mp4`](https://github.com/Anxin10/bxjudge/blob/demo-verdicts/success/20261119_201809_r1_over_X.mp4) — `over` / 勝方 `X`（信心 `0.57` · `needs_review=True` · 場地 `keypoints 0.97` · `3.93s–9.43s`）
  - [`20261119_201843_r2_spin_B.mp4`](https://github.com/Anxin10/bxjudge/blob/demo-verdicts/success/20261119_201843_r2_spin_B.mp4) — `spin` / 勝方 `B`（信心 `0.72` · `needs_review=True` · 場地 `keypoints 0.98` · `7.49s–12.99s`）

### 2. 未判定／交由人工覆核範例（[`failed/`](https://github.com/Anxin10/bxjudge/tree/demo-verdicts/failed)）

| 未判定範例 (`20261119_235318` R1) | 其他未判定清單 |
| :---: | :--- |
| ![20261119_235318_r1_undetermined](https://raw.githubusercontent.com/Anxin10/bxjudge/demo-verdicts/screenshots/20261119_235318_r1_undetermined.png)<br>場地 `keypoints 0.96` · [觀看 MP4 (`20.00s–25.50s`)](https://github.com/Anxin10/bxjudge/blob/demo-verdicts/failed/20261119_235318_r1_undetermined.mp4) | - [`20261119_235401_r1_undetermined.mp4`](https://github.com/Anxin10/bxjudge/blob/demo-verdicts/failed/20261119_235401_r1_undetermined.mp4)（場地 `0.88` · `39.36s–44.86s`）<br>- [`20261119_235650_r1_undetermined.mp4`](https://github.com/Anxin10/bxjudge/blob/demo-verdicts/failed/20261119_235650_r1_undetermined.mp4)（場地 `0.85` · `7.83s–13.33s`）<br>- [`20261118_015548_r2_undetermined.mp4`](https://github.com/Anxin10/bxjudge/blob/demo-verdicts/failed/20261118_015548_r2_undetermined.mp4)（場地 `0.99` · `11.41s–16.91s`） |

---

## 競品比較與技術定位

依據 [`docs/COMPETITIVE_GAP_ANALYSIS.md`](docs/COMPETITIVE_GAP_ANALYSIS.md) 對 7 個 GitHub 開源競品（唯讀原始碼查核）與商業產品 Axis 的逐項盤點結果：

### 1. 逐專案能力與數據對照表

| 專案 | 偵測模型與類別 | 場地定位與動態校準 | 追蹤與身分隔離 | 停轉與終結判定 | 測試數 | 覆核與本機隱私 |
| --- | --- | --- | --- | --- | :---: | --- |
| **bxjudge（本專案）** | **RF-DETR Nano（TRT 單幀 `13.84 ms` / `72 FPS`）** + YOLO26 備援；`bey` / `bey_part` / `launcher` | **手動 + `autocalib` + YOLO26-pose 10 關鍵點逐格動態跟隨**（含遮擋偵測 `bridged`） | **`entity_id` 與 `native_id` 獨立**、發射器錨定、碰撞局部 Re-ID、顯式標記 `identity_unknown` | **Spin / Over / Burst / Xtreme**；跨 `30/60/120/240 fps` 物理時間門檻一致 | **387**（核心領域；全庫 **1,978+**） | **100% 本機**；Web 覆核工作台 + Ollama VLM 備註 + `audit-sample` 稽核 |
| `Trafitto/open-beybladex-ar-core` | Hough 圓 + 輪廓（HSV CLAHE） | 一次性 ROI / Hough 參考對位，無動態追焦 | 自製 Kalman + 圓弧預測 + 中心色相配對 | **無**（AR 特效系統，不判勝負） | `0` | 無覆核／無 LICENSE |
| `Efradgalio/Beyblade-Battle-Video-Analysis-System` | YOLO11（`beyblade` / `broken beyblade`） | 無動態場地校準 | BoT-SORT 直接當玩家（`assign_stable_id`） | 固定 30 幀位移；原始碼註明停轉「not yet implemented」 | `0` | 無覆核／無 LICENSE |
| `ds-raw/BeybladeDetection` | YOLO（`Beyblade` / `hand`） | 無動態場地校準 | BoT-SORT 直接當玩家 | 框內 `absdiff` 平均 `< 1` 判停（無跨 fps 換算） | `0` | 無覆核／無 LICENSE |
| `ihsanabdulhakim/beyblade-battle-tracking` | YOLO（`'0'` / `'1'` / `'2'`） | 無動態場地校準 | Ultralytics 預設追蹤 | 位置差 `< 1` 且外觀差 `< 0.2` 判先停者輸 | `0` | 無覆核／無 LICENSE |
| `AndreaBContarini/Computer_Vision_Beyblade` | YOLOv8（`SPINNING` / `STILL` 單幀分類） | 無動態場地校準 | `filterpy` Kalman + 顏色配對 | 僅依單幀分類類別 + 生命值條 | `0` | 無覆核／無 LICENSE |
| `ammarmuflih/AssistX_Assessment` | YOLO11 / v8（`Beyblade`） | 無動態場地校準 | ByteTrack | Laplacian 變異數 `< 5500` 連續固定 6 幀（無碰撞偵測） | `0` | 無覆核／無 LICENSE |
| `RaffelRavionaldo/Beyblade-Battle` | YOLOv8 | 手動框選 `create_region`（一次性） | BoT-SORT | `check_spin_status`（notebook 腳本） | `0` | 無覆核／無 LICENSE |
| **Axis (`inertia.cx`)** *(商業產品)* | 未公開 | 宣稱 `<10 min calibration`（`UNVERIFIED`） | 未公開 | 宣稱 Spin / KO / Burst / Extreme（無公開準確率） | 未公開 | 封閉商業產品（技術細節 `UNVERIFIED`） |

### 2. bxjudge 核心優勢摘要

| 優勢維度 | 具體數據與機制說明 |
| --- | --- |
| **工程與測試覆蓋率** | 7 個開源競品合計 **0 個測試檔**；bxjudge 具備 **387 項裁判核心測試**（校準 113 / 發射 86 / 終結 61 / 雙追蹤 48 / Re-ID 36 / 身分 30 / 時間軸 7 / 碰撞 6），全庫逾 **1,978 項 pytest**。 |
| **不硬判的證據安全邊界** | 競品普遍將追蹤器 ID 直接當成選手；bxjudge 將 `entity_id` 與 `native_id` 解耦，身分不明、幾何缺損或低信心（`< 0.55`）一律標記 `needs_review` 交由人工覆核。 |
| **跨幀率物理時間一致性** | 競品多採寫死格數（如 6 幀、30 幀），換成 120/240 fps 高速攝影即失效；bxjudge 透過 `timebase.py` 以物理毫秒換算門檻。 |
| **動態場地追焦與低機位適應** | 具備手動、自動對位與 YOLO26-pose 10 關鍵點 4 模型集成，低機位驗證集像素誤差由 `59.81 px` 降至 **`18.90 px`（-68.4%）**，並主動偵測遮擋（`bridged`）。 |
| **端到端本機閉環** | 從 `rclone` 唯讀同步、TRT 推論（`72 FPS`）、本機 Ollama VLM 備註（永不覆蓋勝負）到 Web 覆核與 `audit-sample` 抽樣稽核，全部在 WSL2 本機完成。 |

> **備註**：未直接載入開源競品 `.pt` 權重於同一測試集跑分，原因為各競品類別定義不相容（例如 `SPINNING/STILL`、`hand`、`broken beyblade`）且 Ultralytics `.pt` 反序列化存在執行來源不明程式碼之安全風險（詳見 `docs/COMPETITIVE_GAP_ANALYSIS.md` §1.12）。

---

## 已訓練模型與實測數據

以下數據皆取自本機 `weights/selected.json`、`runs/compare.json`、`runs/stadium-kp-*` 與既有評估檔：

### 1. 模型總覽與資料集規模

| 模型 / 用途 | 狀態 | 資料集規模與類別 | 實測指標 | 混淆矩陣 |
| --- | --- | --- | --- | --- |
| **RF-DETR Nano (`colab-nano-b8x2-e100`)**<br>陀螺／發射器偵測（TRT 部署） | **現役預設** (`selected.json`) | `dataset-v7-120fps-clean-20261129`<br>Train **1,087** 張（1,874 框）／Val **65** 張（109 框）／Test **68** 張（130 框）<br>類別：`bey`、`bey_part`、`launcher` | `120fps_val`（92 張，排除驗收片）：<br>`mAP50:95` **0.6058** · `bey F1` **0.941** · `launcher F1` **0.857** · `launcher Recall` **0.909** | 見下方 **68 張 Test 集實測混淆矩陣** |
| **RF-DETR vs YOLO26 基準比較**<br>（`runs/compare.json`, 1280px） | **基準對照**（RF-DETR 勝出） | 同一批 `136` 張驗證集<br>類別：`bey`、`bey_part`、`launcher` | **RF-DETR**：`mAP50:95` **0.4926**（`bey` 0.6264 / `launcher` 0.5010 / `bey_part` 0.3505），`68.2 ms/img`<br>**YOLO26**：`mAP50:95` **0.4035**（`bey` 0.5444 / `launcher` 0.3879 / `bey_part` 0.2782），`8.3 ms/img` | 見下方折疊區 `hard-cases v2` |
| **YOLO26n-Pose 4-Model Ensemble**<br>（`stadium-kp-20261130-low4x`）<br>場地 10 關鍵點定位 | **現役預設** (`weights/stadium-keypoints-20261130`) | **獨立原圖 147 張**（原視角 123 + 低機位 24；低機位 4× 過採樣後訓練清單共 219 筆）<br>驗證集：原視角 `val` **24** 張 + 低機位 `val_lowcam` **8** 張，960px | 單一子模型於原視角 `val`（24 張）訓練最佳：`mAP50(P)` **0.9950**、`mAP50-95(P)` **0.9578–0.9950**<br>4 模型集成關鍵點像素誤差見下方專表 | **不適用**（單類別 10 關鍵點 Pose 模型，無多類別分類混淆矩陣） |

#### 場地關鍵點模型（4 模型集成）低機位改善實測（像素誤差，越低越好）

在完全相同的原視角 `val`（24 張）與低機位 `val_lowcam`（8 張）驗證影像上，比對舊版 `stadium-keypoints-20261112` 與新版 `stadium-keypoints-20261130-low4x`（皆以 4 模型集成中位數座標計算可見關鍵點歐氏誤差）：

| 驗證子集 | 舊版 `20261112` (mean / median / p90) | 新版 `20261130-low4x` (mean / median / p90) | 改善幅度（mean） |
| --- | --- | --- | --- |
| 原視角 `val`（24 張，全檢出） | `19.58 px` / `14.78 px` / `38.12 px` | **`17.55 px`** / **`11.75 px`** / **`34.96 px`** | `-10.4%`（未退化且略改善） |
| 低機位 `val_lowcam`（8 張，全檢出） | `59.81 px` / `56.99 px` / `107.57 px` | **`18.90 px`** / **`16.94 px`** / **`36.76 px`** | **`-68.4%`**（中位數 `-70.3%`） |

### 2. 偵測器混淆矩陣（實測輸出）

> **標註版本說明**：兩張圖使用相同的 68 張測試影像，但標註版本不同——舊版 `811` 基準評估於 `dataset-811-20261101`（共 **132 框**：`bey 106`、`launcher 21`、`bey_part 5`），現役 `colab-nano-b8x2-e100` 評估於 `dataset-v7-120fps-clean-20261129`（經 `relabel-v6` 修正移除 2 個框，共 **130 框**：`bey 105`、`launcher 20`、`bey_part 5`）。因分母相差 1 個 `bey` 與 1 個 `launcher`，以下並排僅供趨勢參考，非完全相同標註分母之嚴格對照。

| 現役 `colab-nano-b8x2-e100`（68 張 / 130 框，conf `0.3` / IoU `0.5`） | `811` 基準對照（同 68 張 / 132 框，conf `0.3` / IoU `0.5`） |
| :---: | :---: |
| ![confusion-colab-nano-test](https://raw.githubusercontent.com/Anxin10/bxjudge/demo-verdicts/screenshots/confusion-colab-nano-test.png) | ![confusion-811-test](https://raw.githubusercontent.com/Anxin10/bxjudge/demo-verdicts/screenshots/confusion-811-test.png) |
| `bey` 召回 `83.8%`（88/105）、`launcher` 召回 `75.0%`（15/20） | `mAP50:95 = 0.3210`；`bey` 召回 `82.1%`（87/106）、`launcher` 召回 `47.6%`（10/21） |

<details>
<summary>展開查看 hard-cases v2 驗證集混淆矩陣（同 136 張驗證集，mAP50:95 0.4926 → 0.5181）</summary>

![confusion-hardcases-v2](https://raw.githubusercontent.com/Anxin10/bxjudge/demo-verdicts/screenshots/confusion-hardcases-v2.png)

</details>

### 3. 20261119 批次端到端管線實測（`stable` vs `all_on + low4x`）

> **重要區分（覆蓋率 ≠ 正確率）**：本批次（7 支影片、8 回合）**尚未建立人工真值**，因此下表呈現的是「系統產出候選勝負（`finish + winner`）的覆蓋率」與「是否觸發人工覆核（`needs_review`）」，**不代表裁判正確率**。
>
> **覆核觸發條件與 `235715 R1` 信心值差異說明**：系統在信心值 `< 0.55` 或存在任何非豁免阻斷／警訊原因時皆會標記 `needs_review = True`。`20261119_235715 R1` 在上方展示區（`web-20261130-163717`，`all_on` + 舊版 `20261112` 關鍵點）為 `xtreme / B`、信心 `0.92`（`needs_review=False`）；但在下方新版批次（`eval-20261201-all_on-20261119`，`all_on` + 新版 `20261130-low4x` 關鍵點）因觸發 `pocket_corner_jitter@X`，信心降為 `0.46` 並被系統標記 `needs_review=True` 送交人工覆核（並未跳過覆核自動計分）。

![eval-20261119-stable-vs-allon](https://raw.githubusercontent.com/Anxin10/bxjudge/demo-verdicts/screenshots/eval-20261119-stable-vs-allon.png)

#### 批次總覽（共 8 回合，詳細 JSON 見 [`eval-20261119-summary.json`](https://github.com/Anxin10/bxjudge/blob/demo-verdicts/screenshots/eval-20261119-summary.json)）

| 指標（共 8 回合） | `stable` (`web-20261201-054416`) | `all_on + low4x` (`eval-20261201`) |
| --- | --- | --- |
| `identity_unanchored`（開局未錨定） | `4 / 8` | **`0 / 8`** |
| `identity_after_merge_unknown`（交會後身分未知） | `7 / 8` | **`0 / 8`**（7 個實戰回合皆執行 `identity_relinked`） |
| `two_bey_unassigned_identity_unknown` | `8 / 8` | **`1 / 8`**（僅剩 `234510 R1` 1.37s 起手短片段） |
| 候選判決覆蓋率（同時產出 `finish` & `winner`） | `0 / 8` (0%) | **`4 / 8` (50%)** |
| 免覆核直接通過（`needs_review = False`） | `0 / 8` | **`0 / 8`**（8 回合皆觸發人工覆核） |

#### `eval-20261201-all_on-20261119` 逐回合明細（8 列）

| 影片 / 回合 | 時間區間 | 系統候選判決 | 信心值 | `needs_review` | 主要送審／備註原因 | 人工真值核對 |
| --- | --- | --- | --- | --- | --- | --- |
| `20261119_225642.mp4` R1 | `8.04s–30.08s` | `spin / X` | `0.87` | `True` | `id_swap_risk`, `identity_relinked`, `after_finish:calibration_geometry_missing` | 待人工核對 |
| `20261119_233524.mp4` R1 | `1.91s–37.15s` | `spin / B` | `0.94` | `True` | `id_swap_risk`, `identity_relinked`, `identity_recovered_after_merge` | 待人工核對 |
| `20261119_234510.mp4` R1 | `0.00s–1.37s` | 未判定 (`None`) | `0.00` | `True` | `two_bey_unassigned_identity_unknown`（起手 1.37s 短片段） | 待人工核對 |
| `20261119_234510.mp4` R2 | `1.66s–42.39s` | 未判定 (`None`) | `0.00` | `True` | `calibration_geometry_missing`, `id_swap_risk`, `identity_relinked` | 待人工核對 |
| `20261119_235401.mp4` R1 | `4.46s–43.36s` | 未判定 (`None`) | `0.00` | `True` | `id_swap_risk`, `calibration_relocated`, `identity_relinked` | 待人工核對 |
| `20261119_235507.mp4` R1 | `6.11s–24.67s` | `spin / B` | `0.93` | `True` | `id_swap_risk`, `identity_relinked`, `after_finish:calibration_geometry_missing` | 待人工核對 |
| `20261119_235650.mp4` R1 | `3.12s–11.83s` | 未判定 (`None`) | `0.00` | `True` | `calibration_geometry_missing`, `id_swap_risk`, `identity_relinked` | 待人工核對 |
| `20261119_235715.mp4` R1 | `3.47s–6.85s` | `xtreme / B` | `0.46` | `True` | `pocket_corner_jitter@X`（低於 `0.55` 門檻）, `id_swap_risk`, `identity_relinked` | 待人工核對 |

---

## 快速開始（WSL2 Ubuntu）

本公開版本以純 Python（`pyproject.toml` 使用 **Hatchling** 建置）搭配 `uv` 管理依賴，`scripts/setup_wsl.sh` 會安裝 `ffmpeg`、`rclone`、`uv` 與 Python 並執行 `uv sync`：

```bash
cd ~/bxjudge
bash scripts/setup_wsl.sh      # 安裝 ffmpeg、rclone、uv 與 Python 依賴（uv sync）
export PATH="$HOME/.local/bin:$PATH"
uv run pytest                  # 驗證環境與單元測試
```

### 常用工作流指令

```bash
# 1. 唯讀同步影片並掃描新影片
scripts/sync_videos.sh <drive_folder_id> <batch_name>
uv run bxjudge scan ~/bx/videos/<batch_name>

# 2. 場地校準與預覽驗證
uv run bxjudge calibrate ~/bx/videos/<batch_name>/<video>.mp4 --name <calib_name> --at 1.0
uv run bxjudge autocalib ~/bx/videos/<batch_name>/*.mp4 --calib calib --out runs/autocalib-check

# 3. 執行自動裁判（加 --no-vlm 可跳過 Ollama VLM）
uv run bxjudge run ~/bx/videos/<batch_name> --calib calib

# 4. 啟動人工覆核介面（http://127.0.0.1:8501）與抽樣稽核／評估
uv run bxjudge review results/<batch_name>
uv run bxjudge audit-sample results/<batch_name> --n 80 --seed 1
uv run bxjudge eval results/<batch_name>
uv run bxjudge tune results/<batch_name>
```

<details>
<summary>展開完整操作細節（rclone 授權、標註訓練、Ollama VLM、autocalib 驗收與否決機制）</summary>

1. **rclone 唯讀授權**：執行 `rclone config` 建立名為 `gdrive` 的 remote，scope 選 `drive.readonly`。若 WSL 無瀏覽器，需完整複製 `rclone authorize "drive" "<encoded JSON>"` 到有瀏覽器的機器執行（不可省略第二個參數）。
2. **本機標註與模型訓練**：
   ```bash
   bash scripts/setup_labeling.sh
   uv run bxjudge label sample ~/bx/videos/<batch> --out data/labeling --per-video 8
   uv run bxjudge label prelabel --out data/labeling
   uv run bxjudge label export human-export.json --out data/dataset
   uv run bxjudge train --kind rfdetr --dataset data/dataset --out runs/train-rfdetr
   uv run bxjudge train --kind yolo26 --dataset data/dataset --out runs/train-yolo26
   uv run bxjudge compare --dataset data/dataset \
     --rfdetr runs/train-rfdetr/fit/checkpoint_best_total.pth \
     --yolo26 runs/train-yolo26/fit/weights/best.pt
   ```
3. **本機 Ollama VLM（`127.0.0.1:11435`、`OLLAMA_NO_CLOUD=1`）**：
   ```bash
   uv run --no-project --with zstandard python scripts/setup_ollama.py
   scripts/serve_ollama.sh
   OLLAMA_HOST=127.0.0.1:11435 weights/ollama-runtime/bin/ollama pull qwen3.8:27b
   OLLAMA_HOST=127.0.0.1:11435 weights/ollama-runtime/bin/ollama pull qwen3-vl:8b
   ```
   VLM 僅寫入 `vlm_note`，永不覆蓋 `finish` / `winner`；離線時可先 `--no-vlm` 執行，之後用 `uv run bxjudge vlm results/<batch>` 補問。
4. **`autocalib --truth` 驗收與 `review` 否決**：
   - `manual`（相似度 ≥ 0.8）、`auto`（對位 ≥ `min_score` 0.6；低於 `auto_review_score` 0.75 則標 `calibration_low_score` 進覆核）、`recalibrate`（無法對位時不硬判）。
   - 用 `--truth` 驗收時需將真值存於 `calib/` 以外資料夾；`review` 介面可針對 `auto` 校準組進行「不採用此組校準」否決。
5. **錯誤診斷**：指令失敗時預設印一行 `error: …` 並回傳 exit code `2`；在子指令前加 `--debug` 可印出完整 traceback。

</details>

---

## 目錄結構與文件

| 路徑 | 說明 |
| --- | --- |
| `src/bxjudge/` | 核心裁判與工作台程式（CLI 入口 `bxjudge.cli:main`） |
| `config/` | 規則與門檻設定（`rules.yaml`、`thresholds.yaml`、`autocalib.yaml`、`vlm.yaml`） |
| `tests/` | `pytest` 單元測試與合成軌跡 fixture |
| `scripts/` | 環境建置、同步、匯出與實驗腳本 |
| `docs/` | 設計規格、實作計畫與操作指南 |
| `reports/` | 實驗評估報告（E0–E13、holdout-21） |

### 延伸閱讀

- [設計規格 (`docs/spec.md`)](docs/spec.md) · [實作計畫 (`docs/plan.md`)](docs/plan.md)
- [標註、評估與規則核對](docs/guide/labeling-eval-rules.md) · [進階功能與設定](docs/guide/advanced-features.md)
- [競品差距分析與實驗路線](docs/COMPETITIVE_GAP_ANALYSIS.md) · [設計與實作計畫 (`superpowers`)](docs/superpowers/)
- [工作台 Storybook](storybook/README.md) · [2026-10 開發日誌](docs/history/dev-log-2026-10.md)
