// Runs a workbench page script against a page shell inside a story.
// The page scripts run their setup at import time, so each story loads a fresh copy
// (blob URL) and removes the window/document listeners and intervals the previous story added.

const tracked = [];
for (const target of [window, document]) {
  const add = target.addEventListener.bind(target);
  target.addEventListener = (type, listener, options) => {
    tracked.push([target, type, listener, options]);
    return add(type, listener, options);
  };
}
const intervals = [];
const realSetInterval = window.setInterval.bind(window);
window.setInterval = (fn, delay, ...args) => {
  const id = realSetInterval(fn, delay, ...args);
  intervals.push(id);
  return id;
};

/** The browser's own fetch; stories that read real local files use this, not the mock. */
export const realFetch = window.fetch.bind(window);

function reset() {
  for (const [target, type, listener, options] of tracked.splice(0)) {
    target.removeEventListener(type, listener, options);
  }
  for (const id of intervals.splice(0)) {
    clearInterval(id);
  }
  window.fetch = realFetch;
  history.replaceState(null, '', location.pathname + location.search);
}

function respond(result) {
  const { status = 200, body = {} } = result;
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

function parseLogBody(raw) {
  if (typeof raw !== 'string') return raw ? '[binary]' : undefined;
  try { return JSON.parse(raw); } catch { return raw; }
}

/**
 * routes(path, init, url) → {status?, body} | Promise<…> | undefined (404).
 * `path` is the request path relative to the page, e.g. 'index.json', 'data/x.json';
 * server API calls keep their absolute path, e.g. '/api/dispatch/jobs'.
 */
export function requestPath(url, baseURI = document.baseURI) {
  if (url.pathname.startsWith('/api/')) return decodeURIComponent(url.pathname);
  const base = new URL('.', baseURI).pathname;
  return decodeURIComponent(url.pathname.startsWith(base) ? url.pathname.slice(base.length) : url.pathname);
}

function mockFetch(routes, log) {
  window.fetch = async (input, init = {}) => {
    const url = new URL(typeof input === 'string' ? input : input.url, document.baseURI);
    const path = requestPath(url);
    log?.push({ method: init.method || 'GET', path, search: url.search, body: parseLogBody(init.body) });
    const result = await routes(path, init, url);
    if (result === undefined) return respond({ status: 404, body: { error: `${path} not mocked` } });
    return respond(result);
  };
}

// Workbench links point at server paths. Inside Storybook they open the matching story instead;
// pages without a story only show a notice (they would otherwise 404 or nest Storybook in itself).
const LINK_STORIES = {
  '/': '工作台-總覽--有判定-run',
  '/dispatch/': '工作台-選片推論--雲端硬碟選片與推論佇列',
  '/judge/': '工作台-回合裁判--待覆核',
  '/reid-review/': '工作台-斷點核對--空白草稿',
};

function openStory(storyId) {
  const inManager = window.parent !== window;
  const target = inManager
    ? `${window.parent.location.pathname}?path=/story/${encodeURIComponent(storyId)}`
    : `${location.pathname}?viewMode=story&id=${encodeURIComponent(storyId)}`;
  (inManager ? window.parent : window).location.href = target;
}

function routeLinks(root) {
  root.addEventListener('click', (event) => {
    const a = event.target.closest?.('a[href]');
    if (!a || a.target === '_blank' || a.hasAttribute('download')) return;
    const href = a.getAttribute('href');
    if (!href.startsWith('/') || href.startsWith('//')) return;
    event.preventDefault();
    const storyId = LINK_STORIES[new URL(href, location.origin).pathname];
    if (storyId) return openStory(storyId);
    const note = document.createElement('div');
    note.className = 'bx-story-note';
    note.textContent = `Storybook 沒有 ${href} 這一頁；請在本機工作台開啟。`;
    note.style.cssText = 'position:fixed;left:50%;bottom:24px;transform:translateX(-50%);z-index:9999;'
      + 'padding:10px 16px;border-radius:10px;background:#1d2f4f;color:#f1e6d2;border:1px solid #d9a441;';
    document.body.appendChild(note);
    setTimeout(() => note.remove(), 2400);
  });
}

/**
 * @param {string} shell      page body HTML from storybook/generated/
 * @param {object} opts
 * @param {string} [opts.script]   page script source (imported with ?raw)
 * @param {Function} [opts.routes] fetch mock, see mockFetch
 * @param {string} [opts.hash]     location hash to start from
 * @param {Function} [opts.before] runs after the shell is in the document, before the script
 */
export function page(shell, opts = {}) {
  reset();
  const root = document.createElement('div');
  root.className = 'bx-story';
  root.innerHTML = shell;
  routeLinks(root);
  if (opts.routes) mockFetch(opts.routes, (window.__bxRequests = []));
  if (opts.hash) history.replaceState(null, '', '#' + encodeURIComponent(opts.hash));
  // Run once the story root is attached: the scripts look elements up by id.
  setTimeout(async () => {
    opts.before?.(root);
    if (opts.script) {
      const url = URL.createObjectURL(new Blob([opts.script], { type: 'text/javascript' }));
      try {
        await import(/* @vite-ignore */ url);
      } finally {
        URL.revokeObjectURL(url);
      }
    }
  });
  return root;
}
