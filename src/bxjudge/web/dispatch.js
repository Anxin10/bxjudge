// /dispatch/ page: Google Drive picker, WSL local batch picker, direct .mp4 uploader, and RTX 3090 job queue.
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

const EXP_FLAGS = ['e1', 'e1b', 'e1c', 'e1d', 'e4', 'e4b', 'e4c', 'e9', 'e9b', 'e11', 'e12', 'e13', 'vlm'];
const STATUS_LABEL = {
  uploading: ['傳片中', 'c-gold'],
  queued: ['排隊中', 'c-purple'],
  fetching: ['雲端下載中', 'c-gold'],
  running: ['RTX 3090 推論中', 'c-gold'],
  done: ['已完成', 'c-cyan'],
  cancelled: ['已中止', 'c-grey'],
  failed: ['失敗', 'c-orange'],
};

let activeTab = 'gdrive';
let activePreset = 'stable';
let gdriveFolderId = '';
let gdriveFiles = [];
let localFiles = [];
let uploadFiles = [];
let confirmDeleteId = null;
let pollTimer = 0;

function fmtBytes(n) {
  const v = Number(n) || 0;
  if (v >= 1024 ** 3) return (v / 1024 ** 3).toFixed(2) + ' GB';
  if (v >= 1024 ** 2) return (v / 1024 ** 2).toFixed(1) + ' MB';
  if (v >= 1024) return (v / 1024).toFixed(0) + ' KB';
  return v + ' B';
}

function showError(msg) {
  const el = $('dispatch-error');
  if (!el) return;
  if (!msg) { el.hidden = true; el.textContent = ''; return; }
  el.textContent = msg;
  el.hidden = false;
}

async function api(path, opts = {}) {
  const headers = { ...(opts.headers || {}) };
  if (opts.json !== undefined) headers['Content-Type'] = 'application/json';
  const res = await fetch(path, {
    method: opts.method || 'GET',
    headers,
    body: opts.json !== undefined ? JSON.stringify(opts.json) : opts.body,
    cache: 'no-store',
  });
  const payload = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(payload.error || `${path} (${res.status})`);
  return payload;
}

function currentFlags() {
  const overrides = {};
  for (const k of EXP_FLAGS) {
    const box = document.querySelector(`input[data-flag="${k}"]`);
    if (box) overrides[k] = box.checked;
  }
  return { preset: activePreset, overrides };
}

function applyPreset(preset) {
  activePreset = preset;
  for (const btn of document.querySelectorAll('.preset-btn')) {
    btn.classList.toggle('active', btn.dataset.preset === preset);
  }
  const on = preset === 'all_on';
  for (const k of EXP_FLAGS) {
    const box = document.querySelector(`input[data-flag="${k}"]`);
    if (box && k !== 'vlm') box.checked = on;
  }
}

function checkedNames(containerId) {
  return [...document.querySelectorAll(`#${containerId} input[type=checkbox]:checked`)].map((el) => el.value);
}

function updateSelectedCount() {
  let n = 0;
  if (activeTab === 'gdrive') n = checkedNames('gdrive-files').length;
  else if (activeTab === 'local') n = checkedNames('local-files').length;
  else n = uploadFiles.length;
  $('selected-count').textContent = `已選 ${n} 支影片`;
  $('submit-job').disabled = n === 0;
}

function renderFileRows(containerId, files, checkAllId) {
  const box = $(containerId);
  if (!files.length) {
    box.innerHTML = '';
    if ($(checkAllId)) $(checkAllId).checked = false;
    updateSelectedCount();
    return;
  }
  box.innerHTML = files.map((f) => `<label class="file-row">
    <input type="checkbox" value="${esc(f.name)}" checked>
    <span class="fname">${esc(f.name)}</span>
    <span class="fsize">${esc(fmtBytes(f.size))}</span>
  </label>`).join('');
  if ($(checkAllId)) $(checkAllId).checked = true;
  box.querySelectorAll('input[type=checkbox]').forEach((cb) => cb.addEventListener('change', updateSelectedCount));
  updateSelectedCount();
}

function renderBookmarks(items) {
  const box = $('gdrive-bookmarks');
  box.innerHTML = (items || []).map((b) => `<span class="chip-pill" data-fid="${esc(b.id)}">
    <span class="pick">${esc(b.label)}</span>
    <button type="button" class="rm" data-rm="${esc(b.id)}" aria-label="移除書籤">×</button>
  </span>`).join('');
  box.querySelectorAll('.pick').forEach((el) => el.addEventListener('click', () => {
    const fid = el.closest('.chip-pill').dataset.fid;
    $('gdrive-input').value = fid;
    loadGdrive(fid);
  }));
  box.querySelectorAll('.rm').forEach((btn) => btn.addEventListener('click', async (e) => {
    e.stopPropagation();
    try {
      const out = await api('/api/dispatch/bookmarks', { method: 'POST', json: { action: 'remove', id: btn.dataset.rm } });
      renderBookmarks(out.bookmarks);
    } catch (err) { showError(err.message); }
  }));
}

async function loadGdrive(folderRaw) {
  showError('');
  const q = folderRaw ?? $('gdrive-input').value.trim();
  $('gdrive-summary').textContent = '讀取雲端資料夾中…';
  try {
    const out = await api(`/api/dispatch/gdrive?folder=${encodeURIComponent(q)}`);
    gdriveFolderId = out.folder_id;
    gdriveFiles = out.files || [];
    $('gdrive-summary').textContent = `資料夾 ${out.folder_id.slice(0, 12)}… · 共 ${gdriveFiles.length} 支 .mp4`;
    $('gdrive-subfolders').innerHTML = (out.folders || []).map((f) =>
      `<button type="button" class="chip-pill folder" data-sub="${esc(f.id)}">📁 ${esc(f.name)}</button>`
    ).join('');
    $('gdrive-subfolders').querySelectorAll('button').forEach((btn) => btn.addEventListener('click', () => {
      $('gdrive-input').value = btn.dataset.sub;
      loadGdrive(btn.dataset.sub);
    }));
    renderFileRows('gdrive-files', gdriveFiles, 'gdrive-all');
  } catch (err) {
    $('gdrive-summary').textContent = '無法讀取雲端清單';
    showError(err.message);
  }
}

async function loadLocalBatch(batch) {
  showError('');
  try {
    const url = batch ? `/api/dispatch/local?batch=${encodeURIComponent(batch)}` : '/api/dispatch/local';
    const out = await api(url);
    const sel = $('local-batch');
    const cur = batch || sel.value;
    const rootLabel = out.root || '本地影片';
    sel.innerHTML = `<option value="">選擇 ${esc(rootLabel)} 批次…</option>` +
      (out.batches || []).map((b) => `<option value="${esc(b.name)}"${b.name === cur ? ' selected' : ''}>${esc(b.name)}（${b.video_count} 支）</option>`).join('');
    localFiles = out.files || [];
    $('local-summary').textContent = cur ? `批次 ${cur} · 共 ${localFiles.length} 支 .mp4（唯讀連結不佔空間）` : '請選擇本地批次資料夾';
    renderFileRows('local-files', localFiles, 'local-all');
  } catch (err) { showError(err.message); }
}

function setUploadList(fileList) {
  uploadFiles = [...fileList].filter((f) => f.name.toLowerCase().endsWith('.mp4'));
  $('upload-files').innerHTML = uploadFiles.map((f, idx) => `<div class="file-row">
    <span class="fname">${esc(f.name)}</span>
    <span class="fsize">${esc(fmtBytes(f.size))}</span>
    <button type="button" data-rm-up="${idx}">移除</button>
  </div>`).join('');
  $('upload-files').querySelectorAll('button[data-rm-up]').forEach((btn) => btn.addEventListener('click', () => {
    uploadFiles.splice(Number(btn.dataset.rmUp), 1);
    setUploadList(uploadFiles);
  }));
  updateSelectedCount();
}

function updateStatusStrip(jobs) {
  const bar = $('dispatch-status');
  if (!bar) return;
  const active = jobs.find((j) => j.status === 'running' || j.status === 'fetching');
  const queued = jobs.filter((j) => j.status === 'queued').length;
  const done = jobs.filter((j) => j.status === 'done').length;
  const stateLabel = active ? `執行中 (${active.done_videos}/${active.total_videos}) · 排隊 ${queued}` : (queued ? `排隊 ${queued}` : '待命');
  bar.dataset.state = active ? 'review' : 'judged';
  bar.innerHTML = `<span>GPU 佇列 <b>${esc(stateLabel)}</b></span><span>已完成批次 <b>${done}</b></span><span>網路邊界 <b>Loopback / Tailscale</b></span>`;
}

function renderJobs(jobs) {
  updateStatusStrip(jobs);
  const box = $('job-list');
  if (!jobs.length) {
    box.innerHTML = '<p class="muted">尚無 web-* 推論紀錄。從左側挑選或上傳影片即可排入本機 RTX 3090。</p>';
    return;
  }
  box.innerHTML = jobs.map((j) => {
    const [stText, stCls] = STATUS_LABEL[j.status] || [j.status, 'c-grey'];
    const total = Math.max(1, j.total_videos || 1);
    const pct = j.status === 'done' ? 100 : Math.min(98, Math.round(((j.done_videos || 0) / total) * 100));
    const active = j.status === 'running' || j.status === 'fetching' || j.status === 'queued' || j.status === 'uploading';
    const logHtml = (j.log_tail && j.log_tail.length) ? `<pre class="job-log">${esc(j.log_tail.join('\n'))}</pre>` : '';
    const errHtml = j.error ? `<p class="notice" style="margin:0">${esc(j.error)}</p>` : '';
    const roundSummary = j.round_count != null ? ` · 產出 ${j.round_count} 回合（${j.review_count || 0} 待覆核）` : '';
    const confirming = confirmDeleteId === j.id;
    return `<article class="job-card" data-status="${esc(j.status)}">
      <div class="job-head">
        <div>
          <div class="job-title">${esc(j.label || j.id)}</div>
          <div class="job-meta">${esc(j.id)} · ${esc(j.source_detail || j.source)} · ${j.done_videos || 0}/${j.total_videos || 0} 支${esc(roundSummary)}</div>
        </div>
        <span class="tag ${stCls}">${esc(stText)}</span>
      </div>
      ${(j.status === 'running' || j.status === 'fetching') ? `<div class="meter"><i style="width:${pct}%"></i></div>` : ''}
      ${errHtml}${logHtml}
      <div class="job-actions">
        ${j.status === 'done' ? `<a href="/judge/?run=${encodeURIComponent(j.id)}"><button type="button" class="primary">查看判決 →</button></a>` : ''}
        ${active ? `<button type="button" class="btn-danger" data-cancel="${esc(j.id)}">${j.status === 'queued' ? '取消排隊' : '中止推論'}</button>` : ''}
        ${!active ? `<button type="button" class="btn-danger${confirming ? ' confirming' : ''}" data-delete="${esc(j.id)}">${confirming ? '確定刪除（含影片）？' : '刪除此 web run'}</button>` : ''}
      </div>
    </article>`;
  }).join('');

  box.querySelectorAll('button[data-cancel]').forEach((btn) => btn.addEventListener('click', async () => {
    btn.disabled = true;
    try {
      await api(`/api/dispatch/jobs/${encodeURIComponent(btn.dataset.cancel)}/cancel`, { method: 'POST', json: {} });
      await refreshJobs();
    } catch (err) { showError(err.message); btn.disabled = false; }
  }));

  box.querySelectorAll('button[data-delete]').forEach((btn) => btn.addEventListener('click', async () => {
    const id = btn.dataset.delete;
    if (confirmDeleteId !== id) {
      confirmDeleteId = id;
      renderJobs(jobs);
      return;
    }
    confirmDeleteId = null;
    btn.disabled = true;
    try {
      await api(`/api/dispatch/jobs/${encodeURIComponent(id)}`, { method: 'DELETE' });
      await refreshJobs();
    } catch (err) { showError(err.message); btn.disabled = false; }
  }));
}

async function refreshJobs() {
  try {
    const out = await api('/api/dispatch/jobs');
    renderJobs(out.jobs || []);
  } catch (err) {
    $('job-list').innerHTML = `<p class="notice">${esc(err.message)}</p>`;
  }
}

async function uploadBatch(files, label, flags) {
  const prog = $('upload-progress');
  const bar = $('upload-progress-bar');
  const txt = $('upload-progress-text');
  prog.hidden = false;
  let runId = null;
  for (let i = 0; i < files.length; i++) {
    const file = files[i];
    const isLast = i === files.length - 1;
    txt.textContent = `上傳 (${i + 1}/${files.length}) ${file.name}…`;
    bar.style.width = `${Math.round((i / files.length) * 100)}%`;
    const params = new URLSearchParams({
      filename: file.name,
      preset: flags.preset,
      flags: JSON.stringify(flags.overrides),
      finalize: isLast ? '1' : '0',
    });
    if (label) params.set('label', label);
    if (runId) params.set('run_id', runId);
    const out = await api(`/api/dispatch/upload?${params}`, {
      method: 'POST',
      headers: { 'Content-Type': 'video/mp4' },
      body: file,
    });
    runId = out.job.id;
    bar.style.width = `${Math.round(((i + 1) / files.length) * 100)}%`;
  }
  txt.textContent = '上傳完成，已排入 RTX 3090 佇列！';
  setUploadList([]);
  setTimeout(() => { prog.hidden = true; bar.style.width = '0'; }, 1800);
}

async function submitCurrent() {
  showError('');
  const label = $('job-label').value.trim();
  const flags = currentFlags();
  const btn = $('submit-job');
  btn.disabled = true;
  try {
    if (activeTab === 'gdrive') {
      const files = checkedNames('gdrive-files');
      const folder = gdriveFolderId || $('gdrive-input').value.trim();
      await api('/api/dispatch/jobs', { method: 'POST', json: { source: 'gdrive', folder, files, label, flags } });
    } else if (activeTab === 'local') {
      const batch = $('local-batch').value;
      const files = checkedNames('local-files');
      await api('/api/dispatch/jobs', { method: 'POST', json: { source: 'local', batch, files, label, flags } });
    } else {
      await uploadBatch(uploadFiles, label, flags);
    }
    await refreshJobs();
  } catch (err) {
    showError(err.message);
  } finally {
    updateSelectedCount();
  }
}

function switchTab(tab) {
  activeTab = tab;
  document.querySelectorAll('.tab-btn').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.tab === tab)));
  for (const name of ['gdrive', 'local', 'upload']) {
    $(`pane-${name}`).hidden = name !== tab;
  }
  updateSelectedCount();
}

async function main() {
  document.querySelectorAll('.tab-btn').forEach((btn) => btn.addEventListener('click', () => switchTab(btn.dataset.tab)));
  document.querySelectorAll('.preset-btn').forEach((btn) => btn.addEventListener('click', () => applyPreset(btn.dataset.preset)));
  applyPreset('stable');

  $('gdrive-load').addEventListener('click', () => loadGdrive());
  $('gdrive-bookmark-add').addEventListener('click', async () => {
    const folder = $('gdrive-input').value.trim() || gdriveFolderId;
    if (!folder) return showError('請先輸入 Google Drive 資料夾網址或 ID');
    const label = $('job-label').value.trim() || folder.slice(0, 14);
    try {
      const out = await api('/api/dispatch/bookmarks', { method: 'POST', json: { folder, label } });
      renderBookmarks(out.bookmarks);
    } catch (err) { showError(err.message); }
  });

  $('gdrive-all').addEventListener('change', (e) => {
    document.querySelectorAll('#gdrive-files input[type=checkbox]').forEach((cb) => { cb.checked = e.target.checked; });
    updateSelectedCount();
  });
  $('local-all').addEventListener('change', (e) => {
    document.querySelectorAll('#local-files input[type=checkbox]').forEach((cb) => { cb.checked = e.target.checked; });
    updateSelectedCount();
  });
  $('local-batch').addEventListener('change', (e) => loadLocalBatch(e.target.value));
  $('local-refresh').addEventListener('click', () => loadLocalBatch($('local-batch').value));

  const dz = $('upload-dropzone');
  const upIn = $('upload-input');
  upIn.addEventListener('change', () => setUploadList(upIn.files));
  dz.addEventListener('dragover', (e) => { e.preventDefault(); dz.classList.add('drag'); });
  dz.addEventListener('dragleave', () => dz.classList.remove('drag'));
  dz.addEventListener('drop', (e) => { e.preventDefault(); dz.classList.remove('drag'); setUploadList(e.dataTransfer.files); });

  $('submit-job').addEventListener('click', submitCurrent);
  $('jobs-refresh').addEventListener('click', refreshJobs);

  try {
    const cfg = await api('/api/dispatch/config');
    renderBookmarks(cfg.bookmarks || []);
    if (cfg.default_gdrive_folder) {
      $('gdrive-input').value = cfg.default_gdrive_folder;
      await loadGdrive(cfg.default_gdrive_folder);
    }
    if (cfg.local && cfg.local.batches) {
      const rootLabel = cfg.local.root || '本地影片';
      $('local-batch').innerHTML = `<option value="">選擇 ${esc(rootLabel)} 批次…</option>` +
        cfg.local.batches.map((b) => `<option value="${esc(b.name)}">${esc(b.name)}（${b.video_count} 支）</option>`).join('');
    }
  } catch { /* offline / empty config ok */ }

  await refreshJobs();
  pollTimer = window.setInterval(refreshJobs, 3000);
  window.addEventListener('beforeunload', () => clearInterval(pollTimer));
}

main();
