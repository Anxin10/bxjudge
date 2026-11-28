import shell from '../generated/judge.html?raw';
import script from '../../src/bxjudge/web/judge_view.js?raw';
import { page, realFetch } from '../harness.js';

// Real runs prepared by storybook/build_local.py, fetched at runtime from the dev server.
// Nothing here is bundled: in a static build /local/ does not exist and the story says so.
export default {
  title: '本機/回合裁判（真實 run 與影片）',
  parameters: {
    docs: { description: { component: '只在 `npm run storybook` 時可用，讀 `storybook/local/`（不進 git、不上傳）。' } },
  },
};

const HELP = `<main class="bx-shell"><section class="bx-block"><div class="panel">
<h3>沒有本機資料</h3>
<p>這個分類只在本機開發伺服器上有資料。在 WSL 的 repo 根目錄執行：</p>
<pre class="mono">PYTHONPATH=src ~/bxjudge/.venv/bin/python storybook/build_local.py runs/&lt;run 資料夾&gt;
npm run storybook</pre>
<p class="muted">影片只建立連結、不複製；靜態建置（Artifact、CI）不會包含任何本機資料。</p></div></section></main>`;

async function json(url) {
  const r = await realFetch(url, { cache: 'no-store' });
  if (!r.ok) throw Error(`${url} ${r.status}`);
  return r.json();
}

function localRun(run) {
  const base = `/local/judge/${encodeURIComponent(run)}`;
  return async (path) => {
    if (path === 'index.json') return { body: await json(`${base}/index.json`) };
    const m = path.match(/^data\/(.+)\.json$/);
    if (!m) return undefined;
    const d = await json(`${base}/data/${encodeURIComponent(m[1])}.json`);
    // The workbench serves videos at /video/<name>; here they are linked under /local/video/.
    if (d.src) d.src = d.src.replace(/^\/video\//, '/local/video/');
    return { body: d };
  };
}

// The judge page itself reads ?run= (server history runs), so this story uses ?localRun= and
// switches runs in place instead of reloading.
const PARAM = 'localRun';

function mount(root, runs, run) {
  const bar = `<div class="panel controls-row" style="margin:8px 16px"><span class="tag c-gold">本機 run</span>
<select id="local-run">${runs.map((r) => `<option${r === run ? ' selected' : ''}>${r}</option>`).join('')}</select>
<small class="muted">${runs.length} 個 run · 資料在 storybook/local/</small></div>`;
  root.replaceChildren(page(bar + shell, { script, routes: localRun(run) }));
  root.querySelector('#local-run').addEventListener('change', (e) => {
    const url = new URL(location.href);
    url.searchParams.set(PARAM, e.target.value);
    url.hash = '';
    history.replaceState(null, '', url);
    mount(root, runs, e.target.value);
  });
}

export const 真實_run = {
  name: '真實 run',
  render: () => {
    const root = document.createElement('div');
    realFetch('/local/runs.json', { cache: 'no-store' })
      .then((r) => (r.ok ? r.json() : Promise.reject()))
      .then((runs) => {
        if (!runs.length) throw Error('empty');
        const pick = new URLSearchParams(location.search).get(PARAM);
        mount(root, runs, runs.includes(pick) ? pick : runs[runs.length - 1]);
      })
      .catch(() => { root.innerHTML = HELP; });
    return root;
  },
};
