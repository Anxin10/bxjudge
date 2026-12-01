# bxjudge

**Beyblade X 比賽影片的本機 AI 裁判系統（Local AI Referee for Beyblade X）**

![Platform](https://img.shields.io/badge/Platform-WSL2%20Ubuntu-orange?logo=ubuntu)
![Python](https://img.shields.io/badge/Python-3.12%20(uv)-blue?logo=python)
![Rust](https://img.shields.io/badge/Geometry-Rust%201.83%2B-black?logo=rust)
![GPU](https://img.shields.io/badge/Inference-RTX%203090%20%2F%20CUDA-76B900?logo=nvidia)
![Privacy](https://img.shields.io/badge/Privacy-100%25%20Local-success)

> 全流程於本機 **WSL2 Ubuntu + GPU** 執行，影片、影格、標註與模型權重皆不上傳雲端。證據不足或低信心回合一律交由人工覆核，不對不確定身分硬判 X／B。

---

## 核心特色

- **全本機與隱私保護**：`rclone` 唯讀同步（`drive.readonly`）、本機解碼推論、本機 Ollama VLM 輔助；`data/`、`runs/`、`weights/`、`calib/`、`results/` 皆排除於 Git 之外。
- **動態場地校準與遮罩追蹤**：支援手動校準、自動對位（`autocalib`）與關鍵點逐格追蹤，精準標定戰鬥區、Over 過界口、Xtreme 極限區與齒軌（Rail）。
- **雙陀螺追蹤與事件判定**：結合 RF-DETR / YOLO26 偵測與雙目標追蹤、碰撞局部 re-ID、Rust 幾何引擎，判定 Spin / Over / Burst / Xtreme 終結與發射檢查。
- **證據分層與人工覆核工作台**：低信心或遮蔽片段自動進入覆核清單（`bxjudge review` / Workbench UI），並支援隨機抽樣稽核（`audit-sample`）與門檻校正（`tune`）。

---

## 系統架構與流程

![bxjudge 系統架構圖](https://raw.githubusercontent.com/Anxin10/bxjudge/demo-verdicts/screenshots/architecture.png)

---

## 演示與判例展示

以下展示擷取自近期 `all_on` 測試批次（純 MP4 演示短片與完整 `metadata.json` 存放於 [`demo-verdicts`](https://github.com/Anxin10/bxjudge/tree/demo-verdicts) 分支，無 GIF）。畫面皆疊加 **場地分區遮罩**（綠：戰鬥區／橘：Over／紅：Xtreme／亮綠：Rail）、**陀螺偵測框與信心值**、**軌跡線**，以及頂部的 **場地校正與自動判決信心值 HUD**。

### 1. 成功自動判決（[`success/`](https://github.com/Anxin10/bxjudge/tree/demo-verdicts/success)）

| Xtreme 終結 (`20261119_235715` R1) | Spin 終結 (`20261119_235507` R1) |
| :---: | :---: |
| ![20261119_235715_r1_xtreme_B](https://raw.githubusercontent.com/Anxin10/bxjudge/demo-verdicts/screenshots/20261119_235715_r1_xtreme_B.png) | ![20261119_235507_r1_spin_B](https://raw.githubusercontent.com/Anxin10/bxjudge/demo-verdicts/screenshots/20261119_235507_r1_spin_B.png) |
| 勝方 `B` · 判決 `0.92` · 場地 `keypoints 0.83`<br>[觀看 MP4 (`2.81s–8.31s`)](https://github.com/Anxin10/bxjudge/blob/demo-verdicts/success/20261119_235715_r1_xtreme_B.mp4) | 勝方 `B` · 判決 `0.93` · 場地 `keypoints 0.80`<br>[觀看 MP4 (`20.67s–26.17s`)](https://github.com/Anxin10/bxjudge/blob/demo-verdicts/success/20261119_235507_r1_spin_B.mp4) |

- 其他成功判例：
  - [`20261119_201809_r1_over_X.mp4`](https://github.com/Anxin10/bxjudge/blob/demo-verdicts/success/20261119_201809_r1_over_X.mp4) — `over` / 勝方 `X`（判決 `0.57` · 場地 `keypoints 0.97` · `3.93s–9.43s`）
  - [`20261119_201843_r2_spin_B.mp4`](https://github.com/Anxin10/bxjudge/blob/demo-verdicts/success/20261119_201843_r2_spin_B.mp4) — `spin` / 勝方 `B`（判決 `0.72` · 場地 `keypoints 0.98` · `7.49s–12.99s`）

### 2. 未判定／交由人工覆核（[`failed/`](https://github.com/Anxin10/bxjudge/tree/demo-verdicts/failed)）

| 未判定範例 (`20261119_235318` R1) | 其他未判定清單 |
| :---: | :--- |
| ![20261119_235318_r1_undetermined](https://raw.githubusercontent.com/Anxin10/bxjudge/demo-verdicts/screenshots/20261119_235318_r1_undetermined.png)<br>場地 `keypoints 0.96` · [觀看 MP4 (`20.00s–25.50s`)](https://github.com/Anxin10/bxjudge/blob/demo-verdicts/failed/20261119_235318_r1_undetermined.mp4) | - [`20261119_235401_r1_undetermined.mp4`](https://github.com/Anxin10/bxjudge/blob/demo-verdicts/failed/20261119_235401_r1_undetermined.mp4)（場地 `0.88` · `39.36s–44.86s`）<br>- [`20261119_235650_r1_undetermined.mp4`](https://github.com/Anxin10/bxjudge/blob/demo-verdicts/failed/20261119_235650_r1_undetermined.mp4)（場地 `0.85` · `7.83s–13.33s`）<br>- [`20261118_015548_r2_undetermined.mp4`](https://github.com/Anxin10/bxjudge/blob/demo-verdicts/failed/20261118_015548_r2_undetermined.mp4)（場地 `0.99` · `11.41s–16.91s`） |

---

## 競品比較與技術定位

依據 [`docs/COMPETITIVE_GAP_ANALYSIS.md`](docs/COMPETITIVE_GAP_ANALYSIS.md) 對 7 個 GitHub 開源競品與商業產品 Axis 的盤點結果：

| 比較項目 | 7 個開源競品（合計） | Axis（商業產品，官方宣稱） | bxjudge（本專案） |
| --- | --- | --- | --- |
| 工程規模與測試 | 單一腳本／Colab 原型，**0 個測試檔** | 未公開技術文件與準確率（`UNVERIFIED`） | 模組化管線，**387 項相關領域單元測試**（校準 113 / 發射 86 / 終結 61 / 雙追蹤 48 / Re-ID 36 / 身分 30 / 時間軸 7 / 碰撞 6） |
| 場地定位與動態追蹤 | 多為手動框選區域（如 `create_region`），無動態追焦 | 宣稱 `<10 min calibration` | 支援手動、自動對位（`autocalib`）與 YOLO26-pose 關鍵點逐格動態跟隨，含遮擋檢測（`bridged`） |
| 雙陀螺身分與碰撞 | 無獨立身分追蹤或僅單幀 `SPINNING`/`STILL` 分類 | — | 發射器／開局錨定 + 碰撞局部 Re-ID + 身分未知區間顯式標記（不硬判 X／B） |
| 規則、覆核與隱私 | 無人工覆核工作台與抽樣稽核；授權多數缺失 | 雲端／商業封閉產品，宣稱 `60–120 FPS capture` | 100% 本機 WSL2 執行（Rust 幾何 + YAML 規則 + 本機 Ollama VLM 備註 + Web 覆核與 `audit-sample` 稽核） |

---

## 已訓練模型與實測數據

以下數據皆取自本機 `weights/selected.json`、`runs/compare.json`、`runs/stadium-kp-*` 與既有評估檔：

### 1. 模型總覽、資料集大小與實測分數

| 模型 / 用途 | 狀態 | 資料集規模與類別 | 實測指標 | 混淆矩陣 |
| --- | --- | --- | --- | --- |
| **RF-DETR Nano (`colab-nano-b8x2-e100`)**<br>陀螺／發射器偵測（TRT 部署） | **現役預設** (`selected.json`) | `dataset-v7-120fps-clean-20261129`<br>Train **1,087** 張（1,874 框）／Val **65** 張（109 框）／Test **68** 張（130 框）<br>類別：`bey`、`bey_part`、`launcher` | `120fps_val`（92 張，排除驗收片）：<br>`mAP50:95` **0.6058** · `bey F1` **0.941** · `launcher F1` **0.857** · `launcher Recall` **0.909** | 見下方 **68 張 Test 集實測混淆矩陣** |
| **RF-DETR vs YOLO26 基準比較**<br>（`runs/compare.json`, 1280px） | **基準對照**（RF-DETR 勝出） | 同一批 `136` 張驗證集<br>類別：`bey`、`bey_part`、`launcher` | **RF-DETR**：`mAP50:95` **0.4926**（`bey` 0.6264 / `launcher` 0.5010 / `bey_part` 0.3505），`68.2 ms/img`<br>**YOLO26**：`mAP50:95` **0.4035**（`bey` 0.5444 / `launcher` 0.3879 / `bey_part` 0.2782），`8.3 ms/img` | 見下方 `hard-cases v2` 評估圖 |
| **YOLO26n-Pose 4-Model Ensemble**<br>（`stadium-kp-20261130-low4x`）<br>場地 10 關鍵點定位 | **現役預設** (`weights/stadium-keypoints-20261130`) | Train **219** 張（原視角 123 + 低機位 24 張 ×4 過採樣 = 96）<br>Val **24** 張（原視角）+ **8** 張（低機位 `val_lowcam`），960px | 4 模型集成（`run` / `run_aug` / `run_s1` / `run_s2`）：<br>`mAP50(P)` 皆達 **0.9950**<br>`mAP50-95(P)` **0.9578 – 0.9950**（`run_aug` 500 epochs 達 0.9950） | **不適用**（單類別 10 關鍵點 Pose 模型，無多類別分類混淆矩陣） |

### 2. 偵測器混淆矩陣（實測輸出）

| 現役 `colab-nano-b8x2-e100`（68 張 Test 集，conf `0.3` / IoU `0.5`） | `811` 基準測試集對照（同 68 張 Test 集，conf `0.3` / IoU `0.5`） |
| :---: | :---: |
| ![confusion-colab-nano-test](https://raw.githubusercontent.com/Anxin10/bxjudge/demo-verdicts/screenshots/confusion-colab-nano-test.png) | ![confusion-811-test](https://raw.githubusercontent.com/Anxin10/bxjudge/demo-verdicts/screenshots/confusion-811-test.png) |
| `bey` 召回 **`83.8%`**（88/105）、`launcher` 召回提升至 **`75.0%`**（15/20） | `mAP50:95 = 0.3210`；`bey` 召回 `82.1%`（87/106）、`launcher` 召回 `47.6%`（10/21） |

<details>
<summary>展開查看 hard-cases v2 驗證集混淆矩陣（136 張，mAP50:95 0.4926 → 0.5181）</summary>

![confusion-hardcases-v2](https://raw.githubusercontent.com/Anxin10/bxjudge/demo-verdicts/screenshots/confusion-hardcases-v2.png)

</details>

### 3. 20261119 批次端到端管線實測對照（`stable` vs `all_on + low4x`）

以下為同一批 `20261119`（7 支影片、8 回合）的**端到端裁判管線實測**（包含身分錨定、交會後追蹤與自動判決率；詳細逐回合 JSON 見 [`eval-20261119-summary.json`](https://github.com/Anxin10/bxjudge/blob/demo-verdicts/screenshots/eval-20261119-summary.json)）：

![eval-20261119-stable-vs-allon](https://raw.githubusercontent.com/Anxin10/bxjudge/demo-verdicts/screenshots/eval-20261119-stable-vs-allon.png)

| 指標（共 8 回合） | `stable`（舊預設） | `all_on + low4x`（新預設） |
| --- | --- | --- |
| `identity_unanchored`（開局未錨定） | `4 / 8` | **`0 / 8`** |
| `identity_after_merge_unknown`（交會後身分未知） | `7 / 8` | **`0 / 8`**（7 個實戰回合皆成功 `identity_relinked`） |
| `two_bey_unassigned_identity_unknown` | `8 / 8` | **`1 / 8`**（僅剩 1.37s 起手短片段） |
| 自動判決數（`finish` & `winner`） | `0 / 8` | **`4 / 8`**（`225642` `spin/X` `0.87`、`233524` `spin/B` `0.94`、`235507` `spin/B` `0.93`、`235715` `xtreme/B` `0.46`） |

---

## 快速開始（WSL2 Ubuntu）

需具備 **Rust 1.83+** 與 C 編譯工具（`uv sync` 時會編譯幾何擴充模組）：

```bash
cd ~/bxjudge
bash scripts/setup_wsl.sh      # 安裝 ffmpeg、rclone、uv、Rust 與 Python 依賴
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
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
| `rust/` | Rust 幾何擴充（多邊形判定、接觸、整框入袋、軌跡速度） |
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
