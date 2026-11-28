# 工作台 Storybook

用來單獨檢視本機工作台頁面的各種狀態，不需要跑 pipeline 或開 `bxjudge` 伺服器。

| 分類 | 頁面 | 狀態 |
|---|---|---|
| 工作台/總覽 | 首頁（`render_hub`） | 有判定 run、尚無判定 run |
| 工作台/選片推論 | `/dispatch/`（`dispatch.js`） | 雲端硬碟選片與推論佇列、展開實驗全開設定、WSL 本地批次選片、手機直傳面板、手機直傳已選影片、雲端資料夾讀取失敗 |
| 工作台/回合裁判 | `/judge/`（`judge_view.js`） | 待覆核、已判定、已人工覆核、場地幾何不可用、沒有回合、讀不到資料、歷史批次切換 |
| 工作台/斷點核對 | `/reid-review/`（`reid_review.js`） | 空白草稿、有已存版本、瀏覽器草稿進行中、草稿無法驗證、保存失敗 |
| 主題/HUD 元件 | `bx_theme.css` | 色彩與標籤、按鈕與表單、面板與狀態、場地分區參考圖 |
| 本機/回合裁判 | `/judge/` + 真實 run | 見下方「本機模式」 |

## 執行

在 WSL 的專案根目錄：

```bash
npm install
npm run storybook          # http://127.0.0.1:6006
npm run build-storybook    # 輸出靜態檔到 storybook-static/
```

兩個指令都會先執行 `npm run fixtures`，也就是 `python3 storybook/build_fixtures.py`。這一步用**真正的** Python 渲染函式（`workbench_theme.py`）產生頁面骨架，放到 `storybook/generated/`。這個資料夾不進 git。只需要系統內建的 Python，不需要專案的 venv。

## 本機模式：真實 run 與影片

「本機/回合裁判（真實 run 與影片）」可以用真的 run 結果和原影片檢視回合裁判頁，疊加框和軌跡會跟影片同步。

```bash
PYTHONPATH=src ~/bxjudge/.venv/bin/python storybook/build_local.py runs/<run 資料夾> [更多 run…]
npm run storybook   # 在頁面上方切換 run；網址參數 ?localRun=<run> 可直接開某個 run
```

- `build_local.py` 用工作台本身的 `judge_view.build_view` 產生資料，放到 `storybook/local/`。這個資料夾不進 git。
- 影片只建立符號連結，指向該 run 的 `videos.json` 記錄的原檔，不會複製。
- 只有開發伺服器（`storybook dev`）會提供 `storybook/local/`。`npm run build-storybook` 產生的靜態網站（Artifact、CI 用的那份）**不會**包含任何本機資料，這個 story 在靜態網站上只會顯示操作說明。
- 影片、畫面和 run 資料都只留在本機，不會上傳。

## 運作方式

- 頁面骨架來自 Python 渲染函式，頁面程式直接載入 `src/bxjudge/web/` 的原始檔，所以畫面和實際工作台一致。
- 頁面程式在載入時就會開始執行，所以每個 story 都重新載入一份新的（blob URL），並移除上一個 story 加在 `window`／`document` 的事件。
- `fetch` 在 story 內被替換成假資料（`storybook/harness.js`），不會連到任何伺服器，也不會寫入專案。頁面相對路徑（如 `index.json`）去掉頁面前綴比對，伺服器 API（`/api/...`）保留完整路徑。
- 保存、送出佇列、中止、刪除、上傳、書籤都有假回應，而且在同一個 story 內會記住結果（例如保存後版本清單會多一筆）；換 story 就重來。
- 頁面頂部的導覽連結會開對應的 story；沒有 story 的頁面（挑戰核對、逐格核對、兩顆軌跡）只顯示提示。

## 資料

**全部都是合成資料**（`storybook/fixtures/`）：

- 影片名稱、軌跡、框和場地區域都是程式產生的；
- 斷點核對的「來源影格」是畫出來的 SVG，不是影片畫面；前後片段是 `fixtures/synthetic_clip.mp4`，用 ffmpeg 畫的色塊動畫（2 秒、2.5 KB），不是比賽影片；
- 手機直傳的「已選影片」是程式產生的 16 位元組假檔案；
- 回合裁判沒有附影片，所以會顯示「找不到原影片」。疊加框畫在 t = 1.0 秒（用負的 `media_offset` 達成）。

不要把 `data/`、`runs/`、`calib/` 或影片畫面放進這裡。這些資料不能上傳到任何雲端。
