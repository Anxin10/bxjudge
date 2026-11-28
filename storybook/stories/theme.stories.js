import stadiumSvg from '../generated/stadium-ref.html?raw';
import { page } from '../harness.js';

export default { title: '主題/HUD 元件' };

const colours = ['cyan', 'orange', 'purple', 'gold', 'coral', 'grey'];

export const 色彩與標籤 = {
  render: () => page(`<main class="bx-shell"><section class="bx-block"><header><span class="block-label">Tokens · 色彩</span></header>
<div class="cards">${colours.map((c) => `<article class="panel"><h3>--${c}</h3><div class="big c-${c}">${c}</div><span class="tag c-${c}">tag c-${c}</span></article>`).join('')}</div></section></main>`),
};

export const 按鈕與表單 = {
  render: () => page(`<main class="bx-shell"><section class="bx-block"><header><span class="block-label live">Controls · 控制項</span></header>
<div class="panel"><div class="controls-row"><button type="button">一般</button><button type="button" class="primary">主要</button><button type="button" disabled>停用</button>
<select><option>選項</option></select><label><input type="checkbox" checked> 勾選</label></div>
<p class="notice">notice：提醒文字。</p><p class="muted">muted：次要說明。<code>mono</code></p></div></section></main>`),
};

export const 面板與狀態 = {
  render: () => page(`<main class="bx-shell"><section class="bx-block" data-state="review"><header><span class="block-label live">Live · 狀態</span><h2>review / judged</h2></header>
<div class="cards"><article class="panel focus"><h3>focus 面板</h3><ul class="checklist"><li>通過的項目</li><li class="flag">需要覆核 <small class="c-orange">2 項</small></li><li class="idle">未觸發</li></ul></article>
<article class="panel"><h3>清單</h3><ul class="store-list"><li><span>reid-review</span><b>1</b></li><li><span>identity-audit</span><b>2</b></li></ul></article></div></section>
<footer class="bx-status" role="status" data-state="review"><span>回合 <b>R1</b></span><span>信心 <b>0.41 &lt; 0.80</b></span><span>Fallback <b>ON · 3</b></span></footer></main>`),
};

export const 場地分區參考圖 = {
  render: () => page(`<main class="bx-shell"><section class="bx-block"><header><span class="block-label">Reference · Beyblade X 標準戰鬥盤分區遮罩</span><h2>Xtreme Stadium 俯視幾何與可開關遮罩（Mask）</h2></header>
<div class="bg-grid"><div class="panel focus">
<div class="stage" style="max-width:640px;margin:0 auto"><div id="demo-mask" style="position:absolute;inset:0;display:grid;place-items:center">${stadiumSvg}</div></div>
<div class="controls-row" style="justify-content:center;margin-top:10px"><label><input type="checkbox" id="demo-mask-toggle" checked> 顯示參考圖遮罩（Mask）</label></div>
</div>
<div class="panel"><h3>區域與計分規則對照</h3><ul class="stadium-ref-key" style="font-size:15px;gap:14px">
<li><b class="ref-num">1</b><span><strong>戰鬥區（Battle Area · battle_area）</strong><br>外圍綠圈為 Xtreme 加速齒軌（上方 U 形缺口用以辨識 0°/180° 方向）。對手先停轉為<strong>耐久 Spin（1 分）</strong>，對手解體為<strong>爆裂 Burst（2 分）</strong>。</span></li>
<li><b class="ref-num">2</b><span><strong>超出區（Over Zone · over_left / over_right）</strong><br>下方左右兩側角落口袋，由兩道白色隔板與中央袋分隔；擊入得 <strong>2 分</strong>。</span></li>
<li><b class="ref-num">3</b><span><strong>極限區（Xtreme Zone · xtreme）</strong><br>下方正中央寬口袋；擊入得 <strong>3 分</strong>。</span></li>
</ul></div></div></section></main>`, {
    before: (root) => {
      const cb = root.querySelector('#demo-mask-toggle');
      const mask = root.querySelector('#demo-mask');
      cb?.addEventListener('change', () => { mask.hidden = !cb.checked; });
    },
  }),
};
