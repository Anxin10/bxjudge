import shell from '../generated/dispatch.html?raw';
import script from '../../src/bxjudge/web/dispatch.js?raw';
import { page } from '../harness.js';

export default {
  title: '工作台/選片推論',
  parameters: {
    docs: {
      description: {
        component: '`/dispatch/`：從 Google 雲端硬碟、WSL 本地批次或手機直傳 `.mp4` 排入本機 RTX 3090 單一佇列，並支援中止與釋放 `web-*` 空間。合成假資料。',
      },
    },
  },
};

const BOOKMARKS = [
  { id: '1SyntheticOurspaceCup1124A', label: '窩室週五夜祭賽 (11/24)' },
  { id: '1SyntheticOurspaceCup1117B', label: '窩室爭霸決選 (11/17)' },
];

const GDRIVE_FILES = [
  { name: 'synthetic_20261124_201500.mp4', size: 248_500_000 },
  { name: 'synthetic_20261124_201832.mp4', size: 192_100_000 },
  { name: 'synthetic_20261124_202210.mp4', size: 315_400_000 },
];

const LOCAL_BATCHES = [
  { name: '20261108', video_count: 6 },
  { name: '20261101', video_count: 4 },
];

const SAMPLE_JOBS = [
  {
    id: 'web-20261127-163512-night-cup',
    label: '窩室週五夜祭賽-A組',
    source: 'gdrive',
    source_detail: '1SyntheticOu…',
    status: 'running',
    done_videos: 2,
    total_videos: 3,
    log_tail: [
      'INFO loading the stadium keypoint ensemble on device cuda:0',
      'INFO synthetic_20261124_201500.mp4: processing 48.210s / playback 24.500s',
      'INFO synthetic_20261124_201832.mp4: processing 41.905s / playback 21.100s',
    ],
  },
  {
    id: 'web-20261127-163800-phone-upload',
    label: 'iPhone 現場補拍',
    source: 'upload',
    source_detail: '網頁上傳',
    status: 'queued',
    done_videos: 0,
    total_videos: 1,
    log_tail: [],
  },
  {
    id: 'web-20261127-155010-finals',
    label: '四強決賽批次',
    source: 'local',
    source_detail: '~/bx/videos/20261108',
    status: 'done',
    done_videos: 4,
    total_videos: 4,
    round_count: 4,
    review_count: 1,
    log_tail: ['INFO batch finished: 4 videos processed'],
  },
];

function makeRoutes({ jobs = SAMPLE_JOBS, failGdrive = false } = {}) {
  let stateJobs = jobs.map((j) => ({ ...j }));
  let stateBookmarks = [...BOOKMARKS];
  return (path, init, url) => {
    if (path === '/api/dispatch/config') {
      return {
        body: {
          default_gdrive_folder: '1SyntheticOurspaceCup1124A',
          bookmarks: stateBookmarks,
          local: { batches: LOCAL_BATCHES, files: [] },
        },
      };
    }
    if (path === '/api/dispatch/gdrive') {
      if (failGdrive) return { status: 502, body: { error: '模擬：rclone 無法存取該 Google Drive 資料夾 ID' } };
      const fid = url?.searchParams.get('folder') || '1SyntheticOurspaceCup1124A';
      return {
        body: {
          folder_id: fid,
          folders: [{ id: '1SyntheticSubFinals00001', name: '決賽桌次' }],
          files: GDRIVE_FILES,
        },
      };
    }
    if (path === '/api/dispatch/local') {
      const batch = url?.searchParams.get('batch') || '';
      return {
        body: {
          batches: LOCAL_BATCHES,
          batch,
          files: batch
            ? [
                { name: `${batch}_match_01.mp4`, size: 164_000_000 },
                { name: `${batch}_match_02.mp4`, size: 209_000_000 },
              ]
            : [],
        },
      };
    }
    if (path === '/api/dispatch/bookmarks' && init.method === 'POST') {
      const b = JSON.parse(init.body || '{}');
      if (b.action === 'remove') stateBookmarks = stateBookmarks.filter((x) => x.id !== b.id);
      else stateBookmarks = [{ id: b.folder, label: b.label || b.folder }, ...stateBookmarks];
      return { body: { bookmarks: stateBookmarks } };
    }
    if (path === '/api/dispatch/jobs' && (!init.method || init.method === 'GET')) {
      return { body: { jobs: stateJobs } };
    }
    if (path === '/api/dispatch/jobs' && init.method === 'POST') {
      const b = JSON.parse(init.body || '{}');
      const created = {
        id: 'web-20261127-164500-new',
        label: b.label || '新送出批次',
        source: b.source,
        source_detail: b.batch ? `~/bx/videos/${b.batch}` : (b.folder || '雲端'),
        status: 'queued',
        done_videos: 0,
        total_videos: (b.files || []).length,
        log_tail: [],
      };
      stateJobs = [created, ...stateJobs];
      return { status: 201, body: { job: created } };
    }
    if (path === '/api/dispatch/upload' && init.method === 'POST') {
      // One request per file; the first creates the run, the last (finalize=1) queues it.
      const q = url.searchParams;
      const runId = q.get('run_id') || 'web-20261127-165000-upload';
      let job = stateJobs.find((j) => j.id === runId);
      if (!job) {
        job = { id: runId, label: q.get('label') || '網頁直傳', source: 'upload', source_detail: '網頁上傳',
          status: 'uploading', done_videos: 0, total_videos: 0, log_tail: [] };
        stateJobs = [job, ...stateJobs];
      }
      job.total_videos += 1;
      if (q.get('finalize') === '1') job.status = 'queued';
      return { status: 201, body: { job: { ...job } } };
    }
    const mCancel = path.match(/^\/api\/dispatch\/jobs\/(.+)\/cancel$/);
    if (mCancel && init.method === 'POST') {
      const id = decodeURIComponent(mCancel[1]);
      stateJobs = stateJobs.map((j) => (j.id === id ? { ...j, status: 'cancelled' } : j));
      return { body: { job: stateJobs.find((j) => j.id === id) } };
    }
    const mDel = path.match(/^\/api\/dispatch\/jobs\/(.+)$/);
    if (mDel && init.method === 'DELETE') {
      const id = decodeURIComponent(mDel[1]);
      stateJobs = stateJobs.filter((j) => j.id !== id);
      return { body: { deleted: true } };
    }
    return undefined;
  };
}

export const 雲端硬碟選片與推論佇列 = {
  render: () => page(shell, { script, routes: makeRoutes() }),
};

export const 展開實驗全開設定 = {
  render: () =>
    page(shell, {
      script,
      routes: makeRoutes(),
      before: (root) => {
        root.querySelector('#adv-flags').open = true;
        setTimeout(() => root.querySelector('[data-preset="all_on"]')?.click(), 30);
      },
    }),
};

export const WSL本地批次選片 = {
  render: () =>
    page(shell, {
      script,
      routes: makeRoutes(),
      before: (root) => {
        setTimeout(() => {
          root.querySelector('[data-tab="local"]')?.click();
          const sel = root.querySelector('#local-batch');
          if (sel) {
            sel.value = '20261108';
            sel.dispatchEvent(new Event('change'));
          }
        }, 40);
      },
    }),
};

export const 手機直傳面板 = {
  render: () =>
    page(shell, {
      script,
      routes: makeRoutes({ jobs: [] }),
      before: (root) => {
        setTimeout(() => root.querySelector('[data-tab="upload"]')?.click(), 30);
      },
    }),
};

// Two tiny synthetic File objects (a few bytes, not videos) stand in for a phone pick.
function pickSyntheticFiles(root) {
  const input = root.querySelector('#upload-input');
  if (!input) return;
  const dt = new DataTransfer();
  for (const name of ['synthetic_phone_01.mp4', 'synthetic_phone_02.mp4']) {
    dt.items.add(new File([new Uint8Array(16)], name, { type: 'video/mp4' }));
  }
  input.files = dt.files;
  input.dispatchEvent(new Event('change'));
}

export const 手機直傳已選影片 = {
  name: '手機直傳已選影片（按送交會模擬上傳）',
  render: () =>
    page(shell, {
      script,
      routes: makeRoutes({ jobs: [] }),
      before: (root) => {
        setTimeout(() => {
          root.querySelector('[data-tab="upload"]')?.click();
          pickSyntheticFiles(root);
        }, 40);
      },
    }),
};

export const 雲端資料夾讀取失敗 = {
  render: () => page(shell, { script, routes: makeRoutes({ failGdrive: true, jobs: [] }) }),
};
