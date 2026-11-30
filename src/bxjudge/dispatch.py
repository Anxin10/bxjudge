"""Remote video selection, upload staging, and single-worker local GPU queue.

All web-submitted runs live under ``<runs_root>/web-<YYYYMMDD>-<HHMMSS>-<slug>/``
with a ``.bx-web-run`` marker file. Shipped ``config/*.yaml``, ``calib/``,
``~/bx/videos/``, and non-web ``runs/*`` are strictly read-only.
"""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import yaml

from .judge_view import build_view

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_DIR = PROJECT_ROOT / "config"
WEB_RUN_MARKER = ".bx-web-run"
WEB_RUN_RE = re.compile(r"^web-\d{8}-\d{6}-[a-z0-9][a-z0-9_-]{0,31}$")
FOLDER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{9,119}$")
BATCH_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
LOG_DONE_RE = re.compile(r"^INFO\s+\S+\.mp4:\s+processing\s+", re.MULTILINE)

EXPERIMENT_KEYS = ("e1", "e1b", "e1c", "e1d", "e4", "e4b", "e4c", "e9", "e9b", "e11", "e12", "e13", "vlm")


def _rclone_env() -> dict[str, str]:
    env = dict(os.environ)
    local_bin = str(Path.home() / ".local" / "bin")
    parts = env.get("PATH", "").split(os.pathsep)
    if local_bin not in parts:
        env["PATH"] = local_bin + os.pathsep + env.get("PATH", "")
    return env


def parse_gdrive_folder_id(raw: str) -> str:
    """Extract and validate a Google Drive folder ID from a URL or bare token."""
    if not isinstance(raw, str):
        raise ValueError("Google Drive 資料夾 ID 必須為字串")
    text = raw.strip()
    if not text:
        raise ValueError("請輸入 Google Drive 資料夾網址或 ID")
    if "://" in text:
        parsed = urlparse(text)
        if parsed.hostname not in {"drive.google.com", "www.drive.google.com"}:
            raise ValueError("僅支援 Google Drive 資料夾網址")
        match = re.search(r"/folders/([A-Za-z0-9_-]+)", parsed.path)
        if match:
            text = match.group(1)
        else:
            qs = parse_qs(parsed.query)
            if "id" in qs and qs["id"]:
                text = qs["id"][0]
            else:
                raise ValueError("無法從網址解析 Google Drive 資料夾 ID")
    if not FOLDER_ID_RE.fullmatch(text):
        raise ValueError("無效的 Google Drive 資料夾 ID 格式")
    return text


def sanitize_slug(raw: str | None, fallback: str = "batch") -> str:
    if not raw:
        return fallback
    cleaned = re.sub(r"[^a-z0-9_-]+", "-", raw.strip().lower()).strip("-_")
    return (cleaned[:28] or fallback).rstrip("-_") or fallback


def sanitize_mp4_name(raw: str) -> str:
    """Return a safe ``*.mp4`` basename, rejecting empty or traversal names."""
    name = Path(str(raw).replace("\\", "/")).name.strip()
    if not name or name in {".", ".."} or not name.lower().endswith(".mp4"):
        raise ValueError(f"僅支援 .mp4 影片檔名：{raw!r}")
    stem = re.sub(r"[^\w.\-\u4e00-\u9fff]+", "_", name[:-4]).strip("._")
    if not stem:
        stem = "video"
    return f"{stem[:96]}.mp4"


def default_validate_mp4(path: Path) -> bool:
    """Verify via ffprobe that ``path`` has at least one decodable video stream."""
    if not path.is_file() or path.suffix.lower() != ".mp4" or path.stat().st_size < 64:
        return False
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "default=nw=1:nk=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    return proc.returncode == 0 and "video" in proc.stdout


def resolve_flags(
    preset: str = "stable", overrides: dict[str, Any] | None = None
) -> dict[str, bool]:
    if preset not in {"stable", "all_on"}:
        raise ValueError(f"未知的參數預設組：{preset!r}")
    all_enabled = preset == "all_on"
    flags: dict[str, bool] = {
        key: (False if key == "vlm" else all_enabled) for key in EXPERIMENT_KEYS
    }
    for key, value in (overrides or {}).items():
        if key not in EXPERIMENT_KEYS:
            raise ValueError(f"未知的實驗開關：{key!r}")
        if type(value) is not bool:
            raise ValueError(f"實驗開關 {key} 必須為布林值")
        flags[key] = value
    return flags


def build_experiment_configs(
    out_dir: Path,
    flags: dict[str, bool],
    *,
    repo_config_dir: Path = DEFAULT_CONFIG_DIR,
) -> dict[str, Path]:
    """Write isolated per-job YAML configs without mutating shipped configs."""
    out_dir.mkdir(parents=True, exist_ok=True)

    dyn = yaml.safe_load((repo_config_dir / "dynamic_calibration.yaml").read_text(encoding="utf-8"))
    dyn["conditional_gap_enabled"] = bool(flags["e1"])

    ident = yaml.safe_load((repo_config_dir / "identity.yaml").read_text(encoding="utf-8"))
    ident["prelaunch_setup_anchor_enabled"] = bool(flags["e1b"])
    ident["release_clock_trim_enabled"] = bool(flags["e1c"])
    ident["phase_release_evidence_enabled"] = bool(flags["e1d"])
    ident["geometry_window_from_landing_enabled"] = bool(flags["e1d"])
    ident["identity_relink_enabled"] = bool(flags["e11"])
    ident["geometry_window_from_battle_start_enabled"] = bool(flags["e12"])
    ident["tiered_review_enabled"] = bool(flags["e13"])
    if flags["e12"]:
        # Settings the E12 dev runs used with E1 gap bridging (playback seconds / px).
        dyn["conditional_gap_max_s"] = 2.0
        dyn["conditional_gap_max_error_px"] = 8.0

    ff_src = "finish_fusion_enabled.yaml" if flags["e4"] else "finish_fusion.yaml"
    ff = yaml.safe_load((repo_config_dir / ff_src).read_text(encoding="utf-8"))
    ff["enabled"] = bool(flags["e4"])
    ff["continuous_approach_guard_enabled"] = bool(flags["e4b"])
    if "tilt_gate_enabled" in ff or flags.get("e4c"):
        ff["tilt_gate_enabled"] = bool(flags["e4c"])

    sf = yaml.safe_load((repo_config_dir / "stadium_finder.yaml").read_text(encoding="utf-8"))
    sf["later_windows_enabled"] = bool(flags["e9"])
    sf["keypoint_pair_rail_fallback_enabled"] = bool(flags["e9b"])

    written = {
        "dynamic_calibration": out_dir / "dynamic_calibration.yaml",
        "identity": out_dir / "identity.yaml",
        "finish_fusion": out_dir / "finish_fusion.yaml",
        "stadium_finder": out_dir / "stadium_finder.yaml",
    }
    for key, data in (
        ("dynamic_calibration", dyn),
        ("identity", ident),
        ("finish_fusion", ff),
        ("stadium_finder", sf),
    ):
        written[key].write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return written


def _default_subprocess_runner(
    job_dir: Path, videos: list[Path], log_path: Path, stop_event: threading.Event
) -> int:
    del videos
    env = _rclone_env()
    src_dir = str(PROJECT_ROOT / "src")
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    with log_path.open("a", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            [sys.executable, "-u", "-m", "bxjudge.dispatch_runner", str(job_dir)],
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        while proc.poll() is None:
            if stop_event.is_set():
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                for _ in range(30):
                    if proc.poll() is not None:
                        break
                    time.sleep(0.1)
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                proc.wait(timeout=5)
                return -15
            time.sleep(0.2)
        return proc.returncode


RunnerFn = Callable[[Path, list[Path], Path, threading.Event], int]


def default_local_videos_root() -> Path:
    """Prefer /mnt/d/bxvideos when present, falling back to ~/bx/videos."""
    d_root = Path("/mnt/d/bxvideos")
    if d_root.is_dir():
        return d_root.resolve()
    return (Path.home() / "bx" / "videos").resolve()


class DispatchManager:
    """Thread-safe single-GPU-worker dispatch queue and web-run lifecycle store."""

    def __init__(
        self,
        runs_root: Path,
        *,
        local_videos_root: Path | None = None,
        default_gdrive_folder: str | None = None,
        base_judge_run: Path | None = None,
        review_stores: dict[str, Path] | None = None,
        view_runs: list[Path] | None = None,
        review_confidence: float = 0.55,
        runner: RunnerFn | None = None,
        rclone_cmd: Callable[[list[str]], subprocess.CompletedProcess[str]] | None = None,
        video_validator: Callable[[Path], bool] | None = None,
    ) -> None:
        self.runs_root = Path(runs_root).expanduser().resolve()
        self.runs_root.mkdir(parents=True, exist_ok=True)
        self.meta_dir = self.runs_root / "_web_dispatch"
        self.meta_dir.mkdir(parents=True, exist_ok=True)
        self.bookmarks_path = self.meta_dir / "bookmarks.json"
        self.local_videos_root = (
            Path(local_videos_root).expanduser().resolve()
            if local_videos_root is not None
            else default_local_videos_root()
        )
        self.default_gdrive_folder = (
            parse_gdrive_folder_id(default_gdrive_folder) if default_gdrive_folder else None
        )
        self.base_judge_run = Path(base_judge_run).resolve() if base_judge_run else None
        self.review_stores = dict(review_stores or {})
        # Read-only result folders (experiments, holdout, ...) shown in /judge/ by folder name.
        self.view_runs: dict[str, Path] = {}
        for folder in view_runs or ():
            folder = Path(folder).expanduser().resolve()
            name = folder.name
            if (
                not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name)
                or name == "default"
                or WEB_RUN_RE.fullmatch(name)
                or name in self.view_runs
            ):
                raise ValueError(f"view run needs a unique plain folder name: {folder}")
            if not (folder / "rounds.json").is_file():
                raise ValueError(f"view run has no rounds.json: {folder}")
            self.view_runs[name] = folder
        self.review_confidence = review_confidence
        self._runner = runner or _default_subprocess_runner
        self._rclone_cmd = rclone_cmd or self._default_rclone
        self._validate_video = video_validator or default_validate_mp4

        self._lock = threading.Lock()
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._stop_events: dict[str, threading.Event] = {}
        self._active_proc: subprocess.Popen[str] | None = None
        self._view_cache: dict[tuple[str, int], dict[str, Any]] = {}
        self._closed = False
        self._recover_interrupted_jobs()
        self._worker = threading.Thread(target=self._worker_loop, name="bx-dispatch-gpu", daemon=True)
        self._worker.start()

    def shutdown(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for ev in self._stop_events.values():
                ev.set()
        self._queue.put(None)
        self._worker.join(timeout=5.0)

    def _default_rclone(self, args: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["rclone", *args],
            env=_rclone_env(),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

    def _recover_interrupted_jobs(self) -> None:
        for job_dir in sorted(self.runs_root.glob("web-*")):
            job_file = job_dir / "job.json"
            if not (job_dir / WEB_RUN_MARKER).is_file() or not job_file.is_file():
                continue
            try:
                data = yaml.safe_load(job_file.read_text(encoding="utf-8")) or {}
            except Exception:
                continue
            if data.get("status") in {"queued", "fetching", "running"}:
                data["status"] = "cancelled"
                data["error"] = "伺服器重啟，未完成任務已中止"
                self._write_job(job_dir, data)

    def _allocate_run_dir(self, label: str | None) -> tuple[str, Path]:
        slug = sanitize_slug(label)
        for _ in range(20):
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            run_id = f"web-{stamp}-{slug}"
            target = self.runs_root / run_id
            if not target.exists():
                target.mkdir(parents=True)
                (target / WEB_RUN_MARKER).write_text(f"{run_id}\n", encoding="utf-8")
                (target / "videos").mkdir()
                (target / "result").mkdir()
                return run_id, target
            time.sleep(0.05)
        raise RuntimeError("無法建立唯一 run 目錄，請稍後再試")

    def _write_job(self, job_dir: Path, data: dict[str, Any]) -> None:
        tmp = job_dir / "job.json.tmp"
        tmp.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
        tmp.replace(job_dir / "job.json")

    def _read_job(self, run_id: str) -> tuple[Path, dict[str, Any]]:
        if not WEB_RUN_RE.fullmatch(run_id):
            raise ValueError(f"無效的 web run ID：{run_id!r}")
        job_dir = (self.runs_root / run_id).resolve()
        if job_dir.parent != self.runs_root or not (job_dir / WEB_RUN_MARKER).is_file():
            raise ValueError(f"找不到受管理的 web run：{run_id}")
        data = yaml.safe_load((job_dir / "job.json").read_text(encoding="utf-8")) or {}
        return job_dir, self._enrich_job(job_dir, data)

    def _enrich_job(self, job_dir: Path, data: dict[str, Any]) -> dict[str, Any]:
        out = dict(data)
        log_path = job_dir / "run.log"
        if log_path.is_file():
            text = log_path.read_text(encoding="utf-8", errors="replace")
            done = len(LOG_DONE_RE.findall(text))
            if out.get("status") == "done":
                done = max(done, out.get("total_videos", 0))
            out["done_videos"] = min(done, out.get("total_videos", done))
            lines = [ln for ln in text.splitlines() if ln.strip()]
            out["log_tail"] = lines[-8:]
        else:
            out.setdefault("done_videos", out.get("total_videos", 0) if out.get("status") == "done" else 0)
            out.setdefault("log_tail", [])
        rounds_file = job_dir / "result" / "rounds.json"
        if rounds_file.is_file():
            try:
                rows = json.loads(rounds_file.read_text(encoding="utf-8")) or []
                out["round_count"] = len(rows)
                out["review_count"] = sum(1 for r in rows if r.get("needs_review"))
            except Exception:
                pass
        return out

    # --- Bookmarks & Source Browsing ---

    def list_bookmarks(self) -> list[dict[str, str]]:
        if not self.bookmarks_path.is_file():
            return []
        try:
            items = yaml.safe_load(self.bookmarks_path.read_text(encoding="utf-8")) or []
            return items if isinstance(items, list) else []
        except Exception:
            return []

    def add_bookmark(self, folder_url_or_id: str, label: str) -> list[dict[str, str]]:
        folder_id = parse_gdrive_folder_id(folder_url_or_id)
        clean_label = (label or "").strip()[:80] or folder_id[:12]
        with self._lock:
            items = [b for b in self.list_bookmarks() if b.get("id") != folder_id]
            items.insert(
                0,
                {
                    "id": folder_id,
                    "label": clean_label,
                    "added_at": datetime.now().isoformat(timespec="seconds"),
                },
            )
            self.bookmarks_path.write_text(
                yaml.safe_dump(items[:30], sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
            return items[:30]

    def remove_bookmark(self, folder_id: str) -> list[dict[str, str]]:
        fid = parse_gdrive_folder_id(folder_id)
        with self._lock:
            items = [b for b in self.list_bookmarks() if b.get("id") != fid]
            self.bookmarks_path.write_text(
                yaml.safe_dump(items, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
            return items

    def list_gdrive_folder(self, folder_url_or_id: str | None = None) -> dict[str, Any]:
        target = folder_url_or_id or self.default_gdrive_folder
        if not target:
            raise ValueError("請貼上 Google Drive 資料夾網址或 Folder ID")
        folder_id = parse_gdrive_folder_id(target)
        res = self._rclone_cmd(["lsjson", "gdrive:", "--drive-root-folder-id", folder_id])
        if res.returncode != 0:
            detail = (res.stderr or res.stdout or "rclone 讀取失敗").strip().splitlines()[-1]
            raise RuntimeError(f"無法讀取雲端資料夾：{detail}")
        entries = json.loads(res.stdout or "[]") or []
        folders = []
        files = []
        for item in entries:
            name = str(item.get("Name") or "")
            if item.get("IsDir"):
                if item.get("ID"):
                    folders.append({"id": item["ID"], "name": name})
            elif name.lower().endswith(".mp4"):
                files.append(
                    {
                        "name": name,
                        "size": int(item.get("Size") or 0),
                        "mod_time": item.get("ModTime"),
                    }
                )
        folders.sort(key=lambda x: x["name"])
        files.sort(key=lambda x: x["name"])
        return {"folder_id": folder_id, "folders": folders, "files": files}

    def list_local_batches(self, batch: str | None = None) -> dict[str, Any]:
        if not self.local_videos_root.is_dir():
            return {"root": str(self.local_videos_root), "batches": [], "files": []}
        batches = []
        for sub in sorted(self.local_videos_root.iterdir()):
            if sub.is_dir() and not sub.name.startswith("."):
                count = sum(1 for f in sub.iterdir() if f.is_file() and f.suffix.lower() == ".mp4")
                batches.append({"name": sub.name, "video_count": count})
        files = []
        if batch:
            if not BATCH_NAME_RE.fullmatch(batch):
                raise ValueError(f"無效的本地批次名稱：{batch!r}")
            target = (self.local_videos_root / batch).resolve()
            if target.parent != self.local_videos_root or not target.is_dir():
                raise ValueError(f"找不到本地批次目錄：{batch}")
            for mp4 in sorted(target.iterdir()):
                if mp4.is_file() and mp4.suffix.lower() == ".mp4":
                    stat = mp4.stat()
                    files.append({"name": mp4.name, "size": stat.st_size})
        return {"root": str(self.local_videos_root), "batches": batches, "batch": batch, "files": files}

    # --- Job Creation & Queue ---

    def _parse_job_flags(self, raw_flags: dict[str, Any] | None) -> tuple[str, dict[str, bool]]:
        payload = dict(raw_flags or {})
        preset = str(payload.pop("preset", "stable"))
        overrides = payload.pop("overrides", payload)
        return preset, resolve_flags(preset=preset, overrides=overrides)

    def submit_local_job(
        self,
        *,
        batch: str,
        filenames: list[str],
        label: str | None = None,
        flags: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not BATCH_NAME_RE.fullmatch(batch):
            raise ValueError(f"無效的本地批次名稱：{batch!r}")
        batch_dir = (self.local_videos_root / batch).resolve()
        if batch_dir.parent != self.local_videos_root or not batch_dir.is_dir():
            raise ValueError(f"找不到本地批次：{batch}")
        if not filenames:
            raise ValueError("請至少勾選一支 .mp4 影片")

        preset, resolved = self._parse_job_flags(flags)
        with self._lock:
            run_id, job_dir = self._allocate_run_dir(label or batch)
            staged = []
            for raw_name in dict.fromkeys(filenames):
                safe = sanitize_mp4_name(raw_name)
                src = (batch_dir / raw_name).resolve()
                if src.parent != batch_dir or not src.is_file() or src.suffix.lower() != ".mp4":
                    shutil.rmtree(job_dir, ignore_errors=True)
                    raise ValueError(f"找不到本地影片：{raw_name}")
                dst = job_dir / "videos" / safe
                dst.symlink_to(src)
                staged.append(safe)
            build_experiment_configs(job_dir / "configs", resolved)
            meta = {
                "id": run_id,
                "label": (label or batch).strip()[:64],
                "source": "local",
                "source_detail": f"{self.local_videos_root}/{batch}",
                "preset": preset,
                "flags": resolved,
                "status": "queued",
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "total_videos": len(staged),
                "videos": staged,
            }
            self._write_job(job_dir, meta)
            self._stop_events[run_id] = threading.Event()
            self._queue.put(run_id)
            return self._enrich_job(job_dir, meta)

    def submit_gdrive_job(
        self,
        *,
        folder_url_or_id: str,
        filenames: list[str],
        label: str | None = None,
        flags: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        folder_id = parse_gdrive_folder_id(folder_url_or_id)
        if not filenames:
            raise ValueError("請至少勾選一支雲端 .mp4 影片")
        clean_names = []
        for raw_name in dict.fromkeys(filenames):
            base = Path(str(raw_name).replace("\\", "/")).name
            if base != raw_name or not base.lower().endswith(".mp4") or base.startswith("-"):
                raise ValueError(f"不安全的雲端影片檔名：{raw_name!r}")
            clean_names.append(base)

        preset, resolved = self._parse_job_flags(flags)
        with self._lock:
            run_id, job_dir = self._allocate_run_dir(label or "gdrive")
            build_experiment_configs(job_dir / "configs", resolved)
            meta = {
                "id": run_id,
                "label": (label or f"gdrive-{folder_id[:8]}").strip()[:64],
                "source": "gdrive",
                "source_detail": folder_id,
                "gdrive_folder_id": folder_id,
                "gdrive_files": clean_names,
                "preset": preset,
                "flags": resolved,
                "status": "queued",
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "total_videos": len(clean_names),
                "videos": clean_names,
            }
            self._write_job(job_dir, meta)
            self._stop_events[run_id] = threading.Event()
            self._queue.put(run_id)
            return self._enrich_job(job_dir, meta)

    def stage_upload(
        self,
        *,
        stream: Any,
        content_length: int,
        filename: str,
        run_id: str | None = None,
        label: str | None = None,
        flags: dict[str, Any] | None = None,
        finalize: bool = True,
    ) -> dict[str, Any]:
        """Stream an uploaded ``.mp4`` into a staging ``web-*`` run and optionally enqueue it."""
        safe_name = sanitize_mp4_name(filename)
        preset, resolved = self._parse_job_flags(flags)

        with self._lock:
            if run_id is None:
                run_id, job_dir = self._allocate_run_dir(label or Path(safe_name).stem)
                build_experiment_configs(job_dir / "configs", resolved)
                meta: dict[str, Any] = {
                    "id": run_id,
                    "label": (label or Path(safe_name).stem).strip()[:64],
                    "source": "upload",
                    "source_detail": "網頁上傳",
                    "preset": preset,
                    "flags": resolved,
                    "status": "uploading",
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                    "total_videos": 0,
                    "videos": [],
                }
                self._write_job(job_dir, meta)
            else:
                job_dir, meta = self._read_job(run_id)
                if meta.get("status") != "uploading":
                    raise ValueError("此上傳批次已封裝送出，無法再附加檔案")

        target = job_dir / "videos" / safe_name
        if target.exists():
            stem = target.stem
            idx = 2
            while (job_dir / "videos" / f"{stem}_{idx}.mp4").exists():
                idx += 1
            target = job_dir / "videos" / f"{stem}_{idx}.mp4"

        remaining = content_length
        with target.open("wb") as out_f:
            while remaining > 0:
                chunk = stream.read(min(1 << 20, remaining))
                if not chunk:
                    target.unlink(missing_ok=True)
                    raise ValueError("影片上傳中斷，檔案未傳完整")
                out_f.write(chunk)
                remaining -= len(chunk)

        if not self._validate_video(target):
            target.unlink(missing_ok=True)
            with self._lock:
                _, cur = self._read_job(run_id)
                if not cur.get("videos"):
                    shutil.rmtree(job_dir, ignore_errors=True)
            raise ValueError(f"檔案不是有效的 MP4 視訊：{safe_name}")

        with self._lock:
            job_dir, meta = self._read_job(run_id)
            videos = list(meta.get("videos") or [])
            videos.append(target.name)
            meta["videos"] = videos
            meta["total_videos"] = len(videos)
            if finalize:
                meta["status"] = "queued"
                self._write_job(job_dir, meta)
                self._stop_events[run_id] = threading.Event()
                self._queue.put(run_id)
            else:
                self._write_job(job_dir, meta)
            return self._enrich_job(job_dir, meta)

    def finalize_upload_job(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            job_dir, meta = self._read_job(run_id)
            if meta.get("status") != "uploading":
                return meta
            if not meta.get("videos"):
                shutil.rmtree(job_dir, ignore_errors=True)
                raise ValueError("沒有任何有效上傳影片")
            meta["status"] = "queued"
            self._write_job(job_dir, meta)
            self._stop_events[run_id] = threading.Event()
            self._queue.put(run_id)
            return self._enrich_job(job_dir, meta)

    # --- Queue Execution, Cancellation & Cleanup ---

    def _worker_loop(self) -> None:
        while True:
            run_id = self._queue.get()
            if run_id is None:
                return
            try:
                self._execute_job(run_id)
            except Exception as exc:
                try:
                    job_dir, meta = self._read_job(run_id)
                    meta["status"] = "failed"
                    meta["error"] = str(exc)
                    meta["finished_at"] = datetime.now().isoformat(timespec="seconds")
                    self._write_job(job_dir, meta)
                except Exception:
                    pass

    def _execute_job(self, run_id: str) -> None:
        with self._lock:
            try:
                job_dir, meta = self._read_job(run_id)
            except ValueError:
                return
            stop_ev = self._stop_events.setdefault(run_id, threading.Event())
            if meta.get("status") == "cancelled" or stop_ev.is_set():
                meta["status"] = "cancelled"
                self._write_job(job_dir, meta)
                return

        log_path = job_dir / "run.log"
        if meta.get("source") == "gdrive":
            meta["status"] = "fetching"
            meta["started_at"] = datetime.now().isoformat(timespec="seconds")
            self._write_job(job_dir, meta)
            folder_id = meta["gdrive_folder_id"]
            for name in meta.get("gdrive_files") or []:
                if stop_ev.is_set():
                    meta["status"] = "cancelled"
                    meta["finished_at"] = datetime.now().isoformat(timespec="seconds")
                    self._write_job(job_dir, meta)
                    return
                with log_path.open("a", encoding="utf-8") as log_f:
                    log_f.write(f"INFO rclone downloading {name} ...\n")
                res = self._rclone_cmd(
                    [
                        "copyto",
                        f"gdrive:{name}",
                        str(job_dir / "videos" / sanitize_mp4_name(name)),
                        "--drive-root-folder-id",
                        folder_id,
                    ]
                )
                if res.returncode != 0:
                    detail = (res.stderr or res.stdout or "rclone 下載失敗").strip().splitlines()[-1]
                    meta["status"] = "failed"
                    meta["error"] = f"下載 {name} 失敗：{detail}"
                    meta["finished_at"] = datetime.now().isoformat(timespec="seconds")
                    self._write_job(job_dir, meta)
                    return

        if stop_ev.is_set():
            meta["status"] = "cancelled"
            meta["finished_at"] = datetime.now().isoformat(timespec="seconds")
            self._write_job(job_dir, meta)
            return

        videos = sorted(p for p in (job_dir / "videos").iterdir() if p.suffix.lower() == ".mp4")
        meta["status"] = "running"
        meta.setdefault("started_at", datetime.now().isoformat(timespec="seconds"))
        self._write_job(job_dir, meta)

        code = self._runner(job_dir, videos, log_path, stop_ev)
        meta["finished_at"] = datetime.now().isoformat(timespec="seconds")
        if stop_ev.is_set() or code in {-15, -9, 137, 143}:
            meta["status"] = "cancelled"
        elif code == 0 and (job_dir / "result" / "rounds.json").is_file():
            meta["status"] = "done"
        else:
            meta["status"] = "failed"
            meta["error"] = f"推論程序異常結束（exit {code}）"
        self._write_job(job_dir, meta)

    def get_job(self, run_id: str) -> dict[str, Any]:
        _, data = self._read_job(run_id)
        return data

    def list_jobs(self) -> list[dict[str, Any]]:
        jobs = []
        for job_dir in sorted(self.runs_root.glob("web-*"), reverse=True):
            if not (job_dir / WEB_RUN_MARKER).is_file() or not (job_dir / "job.json").is_file():
                continue
            try:
                raw = yaml.safe_load((job_dir / "job.json").read_text(encoding="utf-8")) or {}
                jobs.append(self._enrich_job(job_dir, raw))
            except Exception:
                continue
        return jobs

    def cancel_job(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            job_dir, meta = self._read_job(run_id)
            ev = self._stop_events.setdefault(run_id, threading.Event())
            ev.set()
            if meta.get("status") in {"queued", "uploading"}:
                meta["status"] = "cancelled"
                meta["finished_at"] = datetime.now().isoformat(timespec="seconds")
                self._write_job(job_dir, meta)
                return self._enrich_job(job_dir, meta)

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            _, cur = self._read_job(run_id)
            if cur.get("status") in {"cancelled", "done", "failed"}:
                return cur
            time.sleep(0.05)
        return self.get_job(run_id)

    def delete_run(self, run_id: str) -> None:
        if not WEB_RUN_RE.fullmatch(run_id):
            raise ValueError("僅允許刪除由網頁建立的 web-* 批次")
        with self._lock:
            job_dir = (self.runs_root / run_id).resolve()
            if job_dir.parent != self.runs_root or not job_dir.is_dir():
                raise ValueError(f"找不到 web run：{run_id}")
            if not (job_dir / WEB_RUN_MARKER).is_file():
                raise ValueError("目錄缺少 .bx-web-run 標記，拒絕刪除")
            if (job_dir / "job.json").is_file():
                raw = yaml.safe_load((job_dir / "job.json").read_text(encoding="utf-8")) or {}
                if raw.get("status") in {"running", "fetching"}:
                    raise ValueError("任務仍在 running 執行中，請先中止推論再刪除")
            self._stop_events.pop(run_id, None)
            shutil.rmtree(job_dir)

    # --- Dynamic /judge/ Multi-Run View & Scoped Video Lookup ---

    def _run_result_dir(self, run_id: str) -> Path:
        if run_id == "default" and self.base_judge_run is not None:
            return self.base_judge_run
        if run_id in self.view_runs:
            return self.view_runs[run_id]
        job_dir, meta = self._read_job(run_id)
        if meta.get("status") != "done":
            raise ValueError(f"批次尚未完成推論：{run_id}")
        return job_dir / "result"

    def list_viewable_runs(self) -> dict[str, Any]:
        runs: list[dict[str, Any]] = []
        if self.base_judge_run is not None and (self.base_judge_run / "rounds.json").is_file():
            # json, not yaml: the pure-Python YAML parser takes ~45 s on a large rounds.json.
            rows = json.loads((self.base_judge_run / "rounds.json").read_text(encoding="utf-8")) or []
            runs.append(
                {
                    "id": "default",
                    "label": f"基準 ({self.base_judge_run.name})",
                    "created_at": None,
                    "round_count": len(rows),
                    "review_count": sum(1 for r in rows if r.get("needs_review")),
                    "web_managed": False,
                }
            )
        for job in self.list_jobs():
            if job.get("status") == "done":
                runs.append(
                    {
                        "id": job["id"],
                        "label": f"{job.get('label') or job['id']} ({job['id'][:19]})",
                        "created_at": job.get("created_at"),
                        "round_count": job.get("round_count", 0),
                        "review_count": job.get("review_count", 0),
                        "web_managed": True,
                    }
                )
        active = runs[-1]["id"] if len(runs) > 1 and runs[0]["id"] == "default" else (runs[0]["id"] if runs else None)
        if runs and runs[0]["web_managed"]:
            active = runs[0]["id"]
        elif len(runs) > 1:
            active = runs[1]["id"]
        for name, folder in self.view_runs.items():
            rows = json.loads((folder / "rounds.json").read_text(encoding="utf-8")) or []
            runs.append(
                {
                    "id": name,
                    "label": f"{name} ({folder.parent.name})",
                    "created_at": None,
                    "round_count": len(rows),
                    "review_count": sum(1 for r in rows if r.get("needs_review")),
                    "web_managed": False,
                }
            )
        return {"active": active, "runs": runs}

    def get_run_view(self, run_id: str) -> dict[str, Any]:
        result_dir = self._run_result_dir(run_id)
        rounds_file = result_dir / "rounds.json"
        if not rounds_file.is_file():
            raise FileNotFoundError(rounds_file)
        mtime = rounds_file.stat().st_mtime_ns
        key = (run_id, mtime)
        with self._lock:
            cached = self._view_cache.get(key)
        if cached is not None:
            return cached
        view = build_view(result_dir, self.review_confidence, self.review_stores)
        rewritten_rounds = {}
        for rkey, payload in view["rounds"].items():
            item = dict(payload)
            if item.get("src"):
                vname = item["src"].removeprefix("/video/")
                item["src"] = f"/video/{run_id}/{vname}"
            rewritten_rounds[rkey] = item
        packed = {"index": view["index"], "rounds": rewritten_rounds}
        with self._lock:
            self._view_cache[key] = packed
        return packed

    def resolve_video(self, run_id: str, video_name: str) -> Path | None:
        if Path(video_name).name != video_name or not video_name.lower().endswith(".mp4"):
            return None
        try:
            result_dir = self._run_result_dir(run_id)
        except Exception:
            return None
        videos_json = result_dir / "videos.json"
        if not videos_json.is_file():
            return None
        try:
            mapping = json.loads(videos_json.read_text(encoding="utf-8")) or {}
        except Exception:
            return None
        info = mapping.get(video_name) or {}
        source = info.get("source_video")
        if source and Path(source).is_file():
            return Path(source).resolve()
        return None
