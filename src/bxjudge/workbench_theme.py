"""HUD shell shared by the local workbench pages (pure HTML rendering, no I/O)."""

from __future__ import annotations

import html
import json
import re

NAV = (
    ("/", "總覽", "home"),
    ("/dispatch/", "選片推論", "dispatch"),
    ("/judge/", "回合裁判", "judge"),
    ("/reid-review/", "斷點核對", "reid-review"),
    ("/reid-challenge/", "挑戰核對", "reid-challenge"),
    ("/identity-audit/", "逐格核對", "identity-audit"),
    ("/two-bey/", "兩顆軌跡", "two-bey"),
)
ASSETS = '<link rel="stylesheet" href="/_theme/bx_theme.css"><script defer src="/_theme/bx_fx.js"></script>'
_SHELL = re.compile(r"<!--bx-shell-->.*?<!--/bx-shell-->", re.DOTALL)


def esc(value) -> str:
    return html.escape(str(value), quote=True)


def json_script(element_id: str, data) -> str:
    """Embed JSON safely inside a <script> element."""
    text = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    return f'<script id="{esc(element_id)}" type="application/json">{text}</script>'


def top_strip(title: str, active: str) -> str:
    links = "".join(
        f'<a href="{href}"{" aria-current=page" if key == active else ""}>{label}</a>'
        for href, label, key in NAV
    )
    return (
        f'<header class="bx-top" data-bx-workbench="1"><div class="brand">BX<b>JUDGE</b></div>'
        f'<h1 id="bx-title">{esc(title)}</h1><nav aria-label="工作台導覽">{links}</nav>'
        '<button type="button" class="fx-toggle" aria-pressed="false">動效</button></header>'
    )


def status_bar(items: list[tuple[str, str]], state: str | None = None, element_id: str = "bx-status") -> str:
    attr = f' data-state="{esc(state)}"' if state else ""
    parts = "".join(f"<span>{esc(k)} <b>{esc(v)}</b></span>" for k, v in items)
    return f'<footer class="bx-status" id="{esc(element_id)}" role="status"{attr}>{parts}</footer>'


def page(title: str, active: str, body: str, *, status: str = "", head: str = "") -> str:
    return (
        '<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{esc(title)} · BXJUDGE</title>{ASSETS}{head}</head>"
        f'<body class="bx">{top_strip(title, active)}<main class="bx-shell">{body}</main>{status}</body></html>'
    )


def inject_shell(document: str, title: str, active: str) -> str:
    """Add the theme top strip to an older generated page without touching its own markup/JS."""
    clean = _SHELL.sub("", document)
    block = f"<!--bx-shell-->{ASSETS}{top_strip(title, active)}<!--/bx-shell-->"
    match = re.search(r"<body\b[^>]*>", clean, flags=re.IGNORECASE)
    if match:
        return clean[: match.end()] + block + clean[match.end():]
    if "</style>" in clean:
        return clean.replace("</style>", "</style>" + block, 1)
    match = re.search(r"<meta[^>]*viewport[^>]*>", clean, flags=re.IGNORECASE)
    if match is None:
        raise ValueError("no safe insertion point for workbench shell")
    return clean[: match.end()] + block + clean[match.end():]


REID_IDS = ("saved", "restore", "cases", "progress", "save", "export", "status", "error", "data")


def render_reid_page(manifest: dict, digest: str, *, page_key: str = "reid-review") -> str:
    """Review page for a reid manifest; element ids and data contract match reid_review.js."""
    count = len(manifest["cases"])
    is_challenge = page_key == "reid-challenge"
    page_title = "挑戰核對" if is_challenge else "斷點局部核對"
    active_nav = "reid-challenge" if is_challenge else "reid-review"
    heading = (
        f"核對 {count} 組挑戰斷點（重疊／相似／模糊）"
        if is_challenge
        else f"只核對新增的 {count} 組斷點"
    )
    body = f"""
<section class="bx-block"><header><span class="block-label live">Review · 人工核對</span><h2>{esc(heading)}</h2></header>
<p class="notice">不用重做原本三回合覆核。這裡沒有預填人工真值，也不改勝負。看不清可直接選「看不清／無法判定」；X／B 與可見性屬選填，沒把握可留空。</p>
<p class="muted"><strong>片段 ①② 來源說明：</strong>每一組的青框 ① 與珊瑚框 ② <strong>皆源自同一支原片與該組同一支短片</strong>（部分組別是同一張影格 Δ=0 格的兩個框，其餘為同片段前後相隔數格；每張卡片頂部都會標註原片、短片區間與格差，並可直接按按鈕跳轉播放）。</p>
<div class="panel load controls-row"><span class="tag c-gold">已存版本</span><select id="saved" aria-label="已存專案版本"><option>讀取已存版本</option></select><button type="button" id="restore" disabled>載入選定版本</button></div>
<nav class="case-jump-bar" id="case-jumps" aria-label="快速跳轉組別"></nav>
</section>
<div id="cases"></div>
<section class="panel toolbar focus"><strong id="progress"></strong><div class="buttons controls-row"><button type="button" id="save" class="primary">保存到專案</button><button type="button" id="export">匯出 JSON 備份</button><button type="button" id="top-btn" onclick="window.scrollTo({{top:0,behavior:'smooth'}})">↑ 回到頂部</button></div><p id="status" role="status">尚未保存；草稿僅在此瀏覽器。</p><p id="error" role="alert" class="c-orange"></p></section>
<p><small class="mono">manifest SHA-256 {esc(digest)} · 新核對獨立保存；原提交與判決保留。</small></p>
{json_script("data", {"manifest": manifest, "sha": digest})}
<script type="module" src="reid_review.js"></script>"""
    status = status_bar([("核對", f"0／{count}"), ("manifest", digest[:12])], "review", "reid-status")
    return page(page_title, active_nav, body,
                status=status, head='<link rel="stylesheet" href="reid_review.css">')


def stadium_reference_svg(
    *, show_badges: bool = True, backdrop: bool = False, view_box: str = "0 0 1280 720"
) -> str:
    """Top-down Beyblade X Xtreme Stadium reference diagram in canonical 1280x720 stage coords.

    Geometry matches the official orthographic diagram: chamfered square shell (x=338..942,
    y=58..662), green Xtreme gear rail (cx=640, cy=323, r_out=243, r_in=220) with the top
    U-shaped Xtreme Dash detour notch, (1) central battle bowl, (2) bottom-left/right Over
    pockets separated by angled white divider bridges, and (3) bottom-center Xtreme pocket.
    """
    bg_opacity = "0.42" if backdrop else "1"
    # Outer green rail arc from right of notch (x=706,y=102) clockwise around to left (x=574,y=102),
    # joined with the top U-shaped notch and inner circular arc (even-odd / closed ring).
    rail_path = (
        "M 574 90 L 598 90 L 617 136 L 663 136 L 682 90 L 706 90 "
        "A 243 243 0 1 1 574 90 Z "
        "M 588 113 A 220 220 0 1 0 692 113 "
        "L 675 156 L 605 156 L 588 113 Z"
    )
    badges = ""
    if show_badges:
        badges = (
            '<g font-family="Noto Sans TC, system-ui, sans-serif" font-weight="900" text-anchor="middle">'
            '<circle cx="640" cy="330" r="34" fill="#f1e6d2" stroke="#c23a2e" stroke-width="5"/>'
            '<text x="640" y="344" font-size="40" fill="#c23a2e">1</text>'
            '<circle cx="418" cy="534" r="30" fill="#f1e6d2" stroke="#c23a2e" stroke-width="5"/>'
            '<text x="418" y="547" font-size="35" fill="#c23a2e">2</text>'
            '<circle cx="862" cy="534" r="30" fill="#f1e6d2" stroke="#c23a2e" stroke-width="5"/>'
            '<text x="862" y="547" font-size="35" fill="#c23a2e">2</text>'
            '<circle cx="640" cy="618" r="30" fill="#f1e6d2" stroke="#c23a2e" stroke-width="5"/>'
            '<text x="640" y="631" font-size="35" fill="#c23a2e">3</text>'
            "</g>"
        )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{esc(view_box)}" '
        f'preserveAspectRatio="xMidYMid meet" class="stadium-ref-svg" opacity="{bg_opacity}">'
        '<rect width="1280" height="720" fill="#0f1a2e"/>'
        # Outer chamfered stadium housing
        '<polygon points="376,58 904,58 942,96 942,624 904,662 376,662 338,624 338,96" '
        'fill="#1d2f4f" stroke="rgba(241,230,210,0.42)" stroke-width="3"/>'
        '<polygon points="392,74 888,74 924,110 924,610 888,646 392,646 356,610 356,110" '
        'fill="#23375c" stroke="rgba(241,230,210,0.2)" stroke-width="1.5"/>'
        # Lower pocket tray shading
        '<polygon points="356,418 468,504 560,566 720,566 812,504 924,418 924,610 888,646 392,646 356,610" '
        'fill="#16243f" stroke="rgba(241,230,210,0.22)" stroke-width="1.5"/>'
        # (2) Over Left & Over Right pockets
        '<polygon points="370,446 456,512 422,630 396,630 370,602" '
        'fill="rgba(233,163,160,0.16)" stroke="rgba(233,163,160,0.55)" stroke-width="2"/>'
        '<polygon points="910,446 824,512 858,630 884,630 910,602" '
        'fill="rgba(233,163,160,0.16)" stroke="rgba(233,163,160,0.55)" stroke-width="2"/>'
        # (3) Xtreme central pocket
        '<polygon points="496,556 566,576 714,576 784,556 812,640 468,640" '
        'fill="rgba(217,164,65,0.18)" stroke="rgba(233,185,90,0.6)" stroke-width="2"/>'
        # Angled white divider walls between Over (2) and Xtreme (3)
        '<polygon points="464,512 494,524 456,646 422,646" fill="#f1e6d2" opacity="0.88" stroke="#14213a" stroke-width="1.5"/>'
        '<polygon points="816,512 786,524 824,646 858,646" fill="#f1e6d2" opacity="0.88" stroke="#14213a" stroke-width="1.5"/>'
        # (1) Central circular battle bowl + concentric slope rings
        '<circle cx="640" cy="323" r="218" fill="#e9dec8" fill-opacity="0.13" stroke="rgba(241,230,210,0.28)" stroke-width="1.5"/>'
        '<circle cx="640" cy="328" r="154" fill="none" stroke="rgba(241,230,210,0.16)" stroke-width="1.2"/>'
        '<circle cx="640" cy="330" r="98" fill="none" stroke="rgba(241,230,210,0.12)" stroke-width="1.2"/>'
        # Green Xtreme Line gear rail with top U-notch
        f'<path d="{rail_path}" fill="#6ee05a" fill-rule="evenodd" stroke="#2c7a24" stroke-width="3" stroke-linejoin="round"/>'
        f"{badges}</svg>"
    )


def render_judge_page() -> str:
    diagram_svg = stadium_reference_svg(show_badges=True, view_box="326 46 628 628")
    body = f"""
<section class="bx-block" id="run-switcher-block" hidden><div class="panel controls-row" style="margin:0"><span class="tag c-gold">檢視批次</span><select id="run-select" aria-label="切換判定批次"></select><a href="/dispatch/" class="muted" style="margin-left:auto">前往選片推論台 →</a></div></section>
<section class="bx-block"><div class="round-list" id="round-list" role="tablist" aria-label="回合清單"></div></section>
<section class="bx-block" id="live" data-state="review">
 <header><span class="block-label live">Live · 本回合判定</span><h2 id="round-title">載入中…</h2><span class="tag state-text" id="state-tag">—</span></header>
 <div class="live-grid">
  <div class="panel video-panel focus">
   <div class="stage" id="stage"><video id="video" preload="metadata" playsinline muted></video><div class="empty" id="video-empty" hidden><span class="empty-note" id="video-empty-msg"></span></div><div class="scan" aria-hidden="true"></div>
    <svg class="overlay" id="overlay" aria-hidden="true"></svg></div>
   <div class="scrubber-row" id="scrubber-row"><div class="scrubber-track"><div class="scrubber-span" id="scrubber-span" aria-hidden="true"></div><input type="range" id="scrubber" class="scrubber" min="0" max="1" step="0.001" value="0" aria-label="影片時間軸" disabled></div><span class="mono scrubber-time" id="scrubber-time">0.00 / 0.00s</span></div>
   <div class="controls-row"><button id="play" type="button" class="primary">播放回合</button><button id="step-prev" type="button" title="上一格 (←)">← 上一格</button><button id="step-next" type="button" title="下一格 (→)">下一格 →</button><button id="to-launch" type="button">跳到發射</button><button id="to-end" type="button">跳到終結</button>
    <span class="rate-group" id="rate-group" role="group" aria-label="播放倍速"><button type="button" class="rate-btn" data-rate="0.25">0.25×</button><button type="button" class="rate-btn" data-rate="0.5">0.5×</button><button type="button" class="rate-btn active" data-rate="1">1×</button><button type="button" class="rate-btn" data-rate="2">2×</button><button type="button" class="rate-btn" data-rate="4">4×</button></span>
    <span class="mono" id="clock">--</span>
    <label><input type="checkbox" id="show-ref-mask" checked>參考圖遮罩</label><label><input type="checkbox" id="show-bey-mask" checked>陀螺遮罩</label><label><input type="checkbox" id="show-candidates" checked>候選框</label><label><input type="checkbox" id="show-zones" checked>發射參照區域（非逐格對位）</label><label><input type="checkbox" id="show-trails" checked>軌跡</label></div>
   <div class="legend"><span class="c-cyan">主目標（X／B）</span><span class="c-grey">未採用候選</span><span class="c-coral">軌跡</span><span class="c-purple">場地幾何（鎖定）</span><span class="c-orange">待覆核</span></div>
  </div>
  <div class="panel" id="details"><h3>模型 / 偵測</h3><dl class="kv" id="detail-kv"></dl><h3 style="margin-top:14px">逐項檢查</h3><ul class="checklist" id="checks"></ul>
   <details class="stadium-ref"><summary>場地分區參考圖（① 戰鬥區 · ② Over · ③ Xtreme）</summary>
    <div class="stadium-ref-body">{diagram_svg}
     <ul class="stadium-ref-key">
      <li><b class="ref-num">1</b><span><strong>戰鬥區（Battle Area）</strong>：耐久 Spin（1 分）／爆裂 Burst（2 分），外圍綠圈為 Xtreme 加速齒軌（上方缺口定方向）</span></li>
      <li><b class="ref-num">2</b><span><strong>超出區（Over Zone 左右袋）</strong>：陀螺擊入左右兩側口袋得 2 分</span></li>
      <li><b class="ref-num">3</b><span><strong>極限區（Xtreme Zone 中袋）</strong>：陀螺擊入下方中央極限袋得 3 分</span></li>
     </ul>
    </div>
   </details>
  </div>
  <div class="decision">
   <div class="panel out-card"><h3>Output · 判定</h3><div class="big" id="out-main">—</div><div id="out-sub" class="muted"></div>
    <div class="meter" id="meter"><i></i><b></b></div><div class="mono"><span id="conf">0.00</span> <span class="threshold" id="th-sign">≥</span> 門檻 <span id="th">—</span></div></div>
   <div class="panel fb-card"><h3>Fallback · 人工覆核</h3><div class="state-text" id="fb-state">—</div><ul class="checklist" id="reasons"></ul><details class="reason-notes" id="reason-notes" hidden><summary id="reason-notes-summary">過程紀錄與備註</summary><ul class="checklist notes-list" id="reason-notes-list"></ul></details></div>
  </div>
 </div>
</section>
<section class="bx-block"><header><span class="block-label">Background · 流程與證據</span></header>
 <div class="bg-grid"><div class="panel"><svg class="flow" id="flow" viewBox="0 0 760 210" role="img" aria-label="判定流程節點"></svg></div>
 <div class="panel"><h3>證據庫</h3><ul class="store-list" id="stores"></ul><p class="muted" id="top-reasons"></p></div></div>
</section>
<noscript><p class="notice">本頁需要 JavaScript 讀取 run 輸出。</p></noscript>
<script type="module" src="judge_view.js"></script>"""
    status = status_bar([("回合", "—"), ("信心", "—"), ("Fallback", "—"), ("證據庫", "—")], "review", "bx-status")
    return page("回合裁判", "judge", body, status=status)


def render_dispatch_page() -> str:
    """Remote video picker, uploader, and local RTX 3090 dispatch queue page."""
    body = """
<section class="bx-block">
 <header><span class="block-label live">Dispatch · 遠端選片與本地推論</span><h2>挑選雲端／本地影片或直傳，交由本機 RTX 3090 排隊判讀</h2></header>
 <div class="dispatch-grid">
  <div class="panel focus">
   <div class="source-tabs" role="tablist" aria-label="影片來源">
    <button type="button" role="tab" class="tab-btn" data-tab="gdrive" aria-selected="true">Google 雲端硬碟</button>
    <button type="button" role="tab" class="tab-btn" data-tab="local" aria-selected="false">WSL 本地批次</button>
    <button type="button" role="tab" class="tab-btn" data-tab="upload" aria-selected="false">手機／電腦直傳</button>
   </div>

   <div class="tab-pane" id="pane-gdrive">
    <div class="field-row">
     <input type="text" id="gdrive-input" placeholder="貼上 Google Drive 資料夾網址或 Folder ID…">
     <button type="button" id="gdrive-load">讀取清單</button>
     <button type="button" id="gdrive-bookmark-add" title="存為常用書籤">＋書籤</button>
    </div>
    <div class="bookmark-chips" id="gdrive-bookmarks"></div>
    <div class="subfolder-chips" id="gdrive-subfolders"></div>
    <div class="file-toolbar controls-row"><label><input type="checkbox" id="gdrive-all"> 全選 .mp4</label><small class="muted" id="gdrive-summary">尚未載入雲端資料夾</small></div>
    <div class="file-list" id="gdrive-files"></div>
   </div>

   <div class="tab-pane" id="pane-local" hidden>
    <div class="field-row">
     <select id="local-batch" aria-label="WSL 本地影片批次"><option value="">選擇本地影片批次…</option></select>
     <button type="button" id="local-refresh">重新整理</button>
    </div>
    <div class="file-toolbar controls-row"><label><input type="checkbox" id="local-all"> 全選 .mp4</label><small class="muted" id="local-summary">選取時僅建立唯讀連結，不重複佔用硬碟空間</small></div>
    <div class="file-list" id="local-files"></div>
   </div>

   <div class="tab-pane" id="pane-upload" hidden>
    <label class="dropzone" id="upload-dropzone">
     <input type="file" id="upload-input" accept="video/mp4,.mp4" multiple hidden>
     <strong>點此選擇手機相簿或拖放 .mp4 影片</strong>
     <small class="muted">透過本機／Tailscale 私網直傳 WSL 原生磁碟，自動經 ffprobe 驗證視訊流</small>
    </label>
    <div class="file-list" id="upload-files"></div>
    <div class="upload-progress" id="upload-progress" hidden>
     <div class="controls-row"><span id="upload-progress-text" class="mono">上傳中…</span></div>
     <div class="meter"><i id="upload-progress-bar"></i></div>
    </div>
   </div>

   <hr class="sep">
   <div class="dispatch-config">
    <div class="field-row">
     <label for="job-label" class="muted">批次標籤</label>
     <input type="text" id="job-label" placeholder="例如：窩室週賽-A組（選填）" maxlength="32">
    </div>
    <div class="preset-row controls-row">
     <span class="muted">推論模式</span>
     <button type="button" class="preset-btn active" data-preset="stable">穩定預設（Production）</button>
     <button type="button" class="preset-btn" data-preset="all_on">實驗全開（E1~E13）</button>
    </div>
    <details id="adv-flags">
     <summary>展開進階實驗與 VLM 開關</summary>
     <div class="flag-grid">
      <label><input type="checkbox" data-flag="e1"> E1 固定機位短缺口補齊</label>
      <label><input type="checkbox" data-flag="e1b"> E1b 發射準備空域錨定</label>
      <label><input type="checkbox" data-flag="e1c"> E1c 放手時鐘裁切準備段</label>
      <label><input type="checkbox" data-flag="e1d"> E1d 階段放手證據與落地窗</label>
      <label><input type="checkbox" data-flag="e4"> E4 停轉多特徵融合</label>
      <label><input type="checkbox" data-flag="e4b"> E4b 停轉前連續觀察防護</label>
      <label><input type="checkbox" data-flag="e4c"> E4c 傾倒形變／嚴格靜止閘門</label>
      <label><input type="checkbox" data-flag="e9"> E9 開頭遮擋往後找場地</label>
      <label><input type="checkbox" data-flag="e9b"> E9b 關鍵點對（1,2／3,4）＋綠軌保底找場地</label>
      <label><input type="checkbox" data-flag="e11"> E11 全程身分接回（顏色＋軌跡）</label>
      <label><input type="checkbox" data-flag="e12"> E12 比賽起點／落地備援</label>
      <label><input type="checkbox" data-flag="e13"> E13 分級覆核</label>
      <label><input type="checkbox" data-flag="vlm"> 開啟本地 Ollama VLM 覆核註記</label>
     </div>
    </details>
    <p id="dispatch-error" role="alert" class="notice" hidden></p>
    <div class="submit-row controls-row">
     <button type="button" id="submit-job" class="primary">送交本機 RTX 3090 推論</button>
     <span class="muted" id="selected-count">已選 0 支影片</span>
    </div>
   </div>
  </div>

  <div class="queue-col">
   <div class="panel">
    <header class="sub-head"><h3>RTX 3090 佇列與歷史 web-* 批次</h3><button type="button" id="jobs-refresh">更新狀態</button></header>
    <p class="muted" style="margin:0 0 10px">單一 GPU 佇列依序執行；刪除歷史紀錄會一併清除該次 <code>runs/web-*/videos/</code> 釋放空間。</p>
    <div class="job-list" id="job-list"><p class="muted">載入佇列狀態中…</p></div>
   </div>
  </div>
 </div>
</section>
<script type="module" src="dispatch.js"></script>"""
    status = status_bar(
        [("GPU 佇列", "待命"), ("已完成批次", "0"), ("網路邊界", "Loopback / Tailscale")],
        "judged",
        "dispatch-status",
    )
    return page("選片與本地推論", "dispatch", body, status=status, head='<link rel="stylesheet" href="dispatch.css">')


def _stat(label, value, note, colour="c-cyan"):
    return (f'<article class="panel"><h3>{esc(label)}</h3><div class="big {colour}">{esc(value)}</div>'
            f'<small>{esc(note)}</small></article>')


def render_hub(snapshot: dict, judge: dict | None, *, previous_hub: str | None = None) -> str:
    """Overview page from the validated hub snapshot plus the current judge index."""
    rows = snapshot.get("rounds") or []
    side = snapshot.get("side_assignment") or {}
    cont = snapshot.get("continuation") or {}
    two = (snapshot.get("two_bey_preview") or {}).get("previews") or []
    speed_ok = snapshot.get("speed_gate") == "PASS"
    cards = [
        _stat("核心速度（兩支開發原片）", f"{snapshot.get('speed_gate')} · {snapshot.get('speed_ratio', 0):.3f}×",
              "關閉 VLM；不代表整批或準確率", "c-cyan" if speed_ok else "c-orange"),
        _stat("前輪人工紀錄", f"{snapshot.get('human_reviewed_rows_in_previous_results', 0)} 回合",
              "已覆核；沒有被新試跑覆寫", "c-gold"),
        _stat("身分指派（開發樣本）", f"{side.get('correct', 0)}✓ {side.get('wrong', 0)}✗ {side.get('unknown', 0)}?",
              "未知沒有算成判對", "c-purple"),
    ]
    if judge:
        review, total = judge["review_count"], judge["round_count"]
        cards.insert(0, _stat("目前判定 run", f"{review}／{total} 待覆核",
                              "點進回合裁判看每回合原因", "c-orange" if review else "c-cyan"))
        stage_names = {"detect": "偵測", "track": "兩顆追蹤", "geometry": "場地幾何",
                       "identity": "身分", "finish": "終結判定", "other": "其他"}
        reasons = "".join(
            f'<li><span>{esc(code)} <small class="c-grey">{esc(stage_names.get(stage, stage))}</small></span><b>{n}</b></li>'
            for code, n, stage in judge["top_reasons"])
        stores = "".join(f"<li><span>{esc(k)}</span><b>{v}</b></li>" for k, v in judge["stores"].items())
        judge_block = f"""<section class="bx-block"><header><span class="block-label live">Live · 目前判定</span><h2><a href="/judge/">回合裁判台 →</a></h2>
<span class="tag {'c-orange' if review else 'c-cyan'}">{'REVIEW' if review else 'EMIT'}</span></header>
<div class="bg-grid"><div class="panel focus"><h3>主要覆核原因</h3><ul class="store-list">{reasons or '<li>無</li>'}</ul>
<p class="muted mono">run：{esc(judge['run'])}</p></div><div class="panel"><h3>證據庫</h3><ul class="store-list">{stores or '<li>無</li>'}</ul></div></div></section>"""
    else:
        review = total = 0
        judge_block = '<p class="notice">尚未產生回合裁判資料（/judge/）。</p>'
    result_rows = "".join(
        f'<tr><td>{esc(r["video"])}<br><small>第 {esc(r["round"])} 回合</small></td>'
        f'<td>{esc(r["ai_outcome"])}<br><span class="tag {"c-orange" if r["ai_needs_review"] else "c-cyan"}">'
        f'{"待覆核" if r["ai_needs_review"] else "AI 未標覆核"}</span></td>'
        f'<td>{esc(r["human_outcome_recorded"])}<br><span class="tag {"c-gold" if r["human_reviewed_in_previous_results"] else "c-grey"}">'
        f'{"已覆核（原紀錄）" if r["human_reviewed_in_previous_results"] else "無已完成覆核紀錄"}</span></td></tr>'
        for r in rows)
    previews = "".join(
        f'<li><span>{esc(p["video"])} · 第 {esc(p["round"])} 段</span><b>{esc(p.get("entity_count"))} 實體</b></li>'
        for p in two)
    history = [("/identity-audit/", "逐格核對與儲存（保留草稿）"), ("/reid-appearance/", "外觀診斷"),
               ("/reid-contrast/", "不同顆對照"), ("/fragment-refinement/", "碎片接回對照"),
               ("/batch-outcomes/", "批次結果"), ("/launch-motion/", "發射動作"), ("/launch-state/", "發射狀態"),
               ("/launch-diagnostics/", "發射診斷"), ("/optimization/", "速度與驗收記錄"),
               ("/index-before-unified.html", "統一前舊首頁")]
    if previous_hub:
        history.append(("/" + previous_hub, "上一版工作台總覽"))
    links = "".join(f'<li><a href="{href}">{esc(label)}</a></li>' for href, label in history)
    body = f"""
<section class="bx-block"><div class="cards">{''.join(cards)}</div></section>
<section class="bx-block"><div class="panel focus controls-row" style="justify-content:space-between"><div><span class="block-label live">Dispatch · 遠端送件</span><h2 style="margin:4px 0 2px"><a href="/dispatch/">選片與本地 RTX 3090 推論台 →</a></h2><small class="muted">從 Google 雲端硬碟、WSL 本地批次或手機直傳 .mp4 排入本機推論佇列</small></div><a href="/dispatch/"><button type="button" class="primary">前往選片推論</button></a></div></section>
{judge_block}
<section class="bx-block" id="review"><header><span class="block-label">Review · 待你核對</span></header><div class="cards">
<article class="panel"><h3>斷點核對</h3><p><a href="/reid-review/">{esc((snapshot.get('local_reid_review') or {}).get('case_count', 0))} 組：同一顆／不同顆／看不清</a></p><small>獨立保存，不改判決</small></article>
<article class="panel"><h3>挑戰核對</h3><p><a href="/reid-challenge/">重疊／相似／模糊 挑戰組</a></p><small>{esc(', '.join(f'{k} {v}' for k, v in ((snapshot.get('challenge_review') or {}).get('selected_by_category') or {}).items()))}</small></article>
<article class="panel"><h3>兩顆連續軌跡</h3><ul class="store-list">{previews or '<li>無</li>'}</ul><p><a href="/two-bey/">播放兩實體影片</a></p></article>
</div></section>
<section class="bx-block" id="results"><header><span class="block-label">Background · 前輪裁判紀錄</span></header><div class="panel">
<p class="notice">「原紀錄已覆核」與「新 AI 試跑待覆核」是兩組不同資料；未填的終結欄位不會擅自當作平手或重賽。</p>
<div style="overflow-x:auto"><table><thead><tr><th>來源回合</th><th>AI 試跑</th><th>先前人工紀錄</th></tr></thead><tbody>{result_rows}</tbody></table></div>
<p class="muted">軌跡 {esc(cont.get('before_tracks'))} → {esc(cont.get('after_tracks'))} 條，接回 {esc(cont.get('applied_joins'))} 次；人工標記衝突 {esc(snapshot.get('identity_label_conflicts'))} 筆。<a href="/_workbench/snapshot.json">資料來源與雜湊</a></p></div></section>
<section class="bx-block" id="history"><header><span class="block-label">Archive · 研究紀錄</span></header><div class="panel"><ul class="store-list">{links}</ul></div></section>"""
    status = status_bar([("待覆核", f"{review}／{total}" if judge else "—"),
                         ("速度", str(snapshot.get("speed_gate"))),
                         ("人工紀錄", str(snapshot.get("human_reviewed_rows_in_previous_results", 0))),
                         ("core", str(snapshot.get("core_commit", ""))[:10])],
                        "review" if review else "judged")
    return page("工作台總覽", "home", body, status=status)
