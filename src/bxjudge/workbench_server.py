"""Loopback and Tailscale workbench: immutable review stores plus local GPU dispatch."""

from __future__ import annotations

import argparse
import functools
import hashlib
import ipaddress
import json
import re
import subprocess
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from .identity_review import validate as validate_identity
from .reid_review import MANIFEST_SCHEMA, validate_submission
from .review_store import save_immutable
from . import __version__


def app_version(repo: Path | None = None) -> dict:
    """Package version plus the git branch/commit of the code being served (read once at start)."""
    repo = repo or Path(__file__).resolve().parents[2]
    info = {"version": __version__, "branch": None, "commit": None, "dirty": None, "committed_at": None}

    def git(*args):
        out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() if out.returncode == 0 else None

    try:
        info["commit"] = git("rev-parse", "--short=7", "HEAD")
        info["branch"] = git("rev-parse", "--abbrev-ref", "HEAD")
        info["committed_at"] = git("log", "-1", "--format=%cI")
        status = git("status", "--porcelain", "--untracked-files=no")
        info["dirty"] = None if status is None else bool(status)
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def version_label(info: dict) -> str:
    label = f"v{info['version']}"
    if info.get("commit"):
        label += f" · {info.get('branch') or '?'}@{info['commit']}"
        if info.get("dirty"):
            label += "（有未提交修改）"
    return label

TAILSCALE_CGNAT = ipaddress.ip_network("100.64.0.0/10")


def _reject_constant(value):
    raise ValueError("非有限 JSON 數值")


def is_allowed_client_ip(ip_str: str, *, allow_tailscale: bool = False) -> bool:
    """Only loopback (and Tailscale 100.64.0.0/10 when opted in) may reach the workbench."""
    try:
        addr = ipaddress.ip_address(ip_str.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    if addr.is_loopback:
        return True
    if allow_tailscale and isinstance(addr, ipaddress.IPv4Address) and addr in TAILSCALE_CGNAT:
        return True
    return False


def detect_tailscale_ip() -> str | None:
    """Return this host's Tailscale IPv4 address if an interface is up."""
    import subprocess

    proc = subprocess.run(
        ["ip", "-4", "-o", "addr", "show"],
        capture_output=True,
        text=True,
        check=False,
    )
    for match in re.finditer(r"inet\s+(\d+\.\d+\.\d+\.\d+)/\d+", proc.stdout or ""):
        ip = match.group(1)
        if is_allowed_client_ip(ip, allow_tailscale=True) and not ip.startswith("127."):
            return ip
    return None


class WorkbenchHandler(SimpleHTTPRequestHandler):
    _cache_header_sent = False

    def _client_permitted(self) -> bool:
        client_ip = self.client_address[0] if self.client_address else ""
        return is_allowed_client_ip(
            client_ip, allow_tailscale=getattr(self.server, "allow_tailscale", False)
        )

    def _origin_permitted(self) -> bool:
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin", "")
        allow_ts = getattr(self.server, "allow_tailscale", False)
        if not allow_ts:
            hosts = {
                f"127.0.0.1:{self.server.server_port}",
                f"localhost:{self.server.server_port}",
            }
            return host in hosts and origin == "http://" + host
        if not host or not origin:
            return False
        return origin in {f"http://{host}", f"https://{host}"}

    def send_header(self, keyword, value):
        if keyword.lower() == "cache-control":
            self._cache_header_sent = True
        super().send_header(keyword, value)

    def end_headers(self):
        # Regenerated pages must not be served stale from the browser cache.
        if not self._cache_header_sent:
            super().send_header("Cache-Control", "no-cache")
        self._cache_header_sent = False
        super().end_headers()

    def reply(self, status, body):
        data = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _resolve_video_path(self) -> Path | None:
        rel = unquote(self.path.split("?", 1)[0].removeprefix("/video/"))
        if not rel or ".." in rel.split("/"):
            return None
        if "/" not in rel:
            path = self.server.videos.get(rel)
            return path if path is not None and path.is_file() else None
        parts = rel.split("/")
        if len(parts) == 2 and getattr(self.server, "dispatch", None) is not None:
            run_id, vname = parts
            if run_id == "default" and vname in self.server.videos:
                p = self.server.videos[vname]
                return p if p.is_file() else None
            return self.server.dispatch.resolve_video(run_id, vname)
        return None

    def send_video(self):
        path = self._resolve_video_path()
        if path is None or not path.is_file():
            return self.reply(404, {"error": "影片不在本次 run 的允許清單"})
        size = path.stat().st_size
        start, end = 0, size - 1
        ranged = self.headers.get("Range")
        if ranged:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", ranged.strip())
            if match is None or match[1] == match[2] == "":
                start = size  # malformed: force 416 below
            elif match[1] == "":
                start = max(0, size - int(match[2]))
            else:
                start = int(match[1])
                end = min(end, int(match[2])) if match[2] else end
            if start >= size or start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return None
        self.send_response(206 if ranged else 200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if ranged:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with path.open("rb") as stream:
            stream.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                chunk = stream.read(min(1 << 20, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    break  # Browsers abort range requests while seeking.
                remaining -= len(chunk)
        return None

    def _read_json_body(self, limit: int = 256 * 1024) -> dict:
        if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            raise PermissionError("415:需要 JSON 資料")
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("無效資料長度") from exc
        if not 0 < length <= limit:
            raise OverflowError("資料長度無效或過大")
        self.connection.settimeout(15)
        raw = self.rfile.read(length)
        if len(raw) != length:
            raise ValueError("資料未傳完整")
        data = json.loads(raw, parse_constant=_reject_constant)
        if not isinstance(data, dict):
            raise ValueError("預期 JSON 物件")
        return data

    def _handle_dispatch_get(self, parsed) -> None:
        mgr = getattr(self.server, "dispatch", None)
        if mgr is None:
            return self.reply(404, {"error": "未啟用遠端選片與推論服務"})
        path = parsed.path
        qs = parse_qs(parsed.query)
        try:
            if path == "/api/dispatch/config":
                return self.reply(
                    200,
                    {
                        "default_gdrive_folder": mgr.default_gdrive_folder,
                        "bookmarks": mgr.list_bookmarks(),
                        "local": mgr.list_local_batches(),
                    },
                )
            if path == "/api/dispatch/bookmarks":
                return self.reply(200, {"bookmarks": mgr.list_bookmarks()})
            if path == "/api/dispatch/gdrive":
                folder = (qs.get("folder") or [None])[0]
                return self.reply(200, mgr.list_gdrive_folder(folder))
            if path == "/api/dispatch/local":
                batch = (qs.get("batch") or [None])[0]
                return self.reply(200, mgr.list_local_batches(batch))
            if path == "/api/dispatch/jobs":
                return self.reply(200, {"jobs": mgr.list_jobs()})
            if path == "/api/dispatch/runs":
                return self.reply(200, mgr.list_viewable_runs())
            m_idx = re.fullmatch(r"/api/dispatch/runs/([^/]+)/index\.json", path)
            if m_idx:
                run_id = unquote(m_idx.group(1))
                return self.reply(200, mgr.get_run_view(run_id)["index"])
            m_data = re.fullmatch(r"/api/dispatch/runs/([^/]+)/data/([^/]+)\.json", path)
            if m_data:
                run_id, key = unquote(m_data.group(1)), unquote(m_data.group(2))
                rounds = mgr.get_run_view(run_id)["rounds"]
                if key not in rounds:
                    return self.reply(404, {"error": "找不到指定回合"})
                return self.reply(200, rounds[key])
        except ValueError as exc:
            return self.reply(422, {"error": str(exc)})
        except FileNotFoundError:
            return self.reply(404, {"error": "找不到指定資料"})
        except RuntimeError as exc:
            return self.reply(502, {"error": str(exc)})
        return self.reply(404, {"error": "未知選片 API 路徑"})

    def _handle_dispatch_post(self, parsed) -> None:
        mgr = getattr(self.server, "dispatch", None)
        if mgr is None:
            return self.reply(404, {"error": "未啟用遠端選片與推論服務"})
        if not self._origin_permitted():
            return self.reply(403, {"error": "僅接受同源工作台請求"})
        path = parsed.path
        qs = parse_qs(parsed.query)
        try:
            if path == "/api/dispatch/upload":
                filename = (qs.get("filename") or [""])[0]
                label = (qs.get("label") or [None])[0]
                run_id = (qs.get("run_id") or [None])[0]
                preset = (qs.get("preset") or ["all_on"])[0]
                finalize = (qs.get("finalize") or ["1"])[0] != "0"
                raw_flags = (qs.get("flags") or [None])[0]
                overrides = json.loads(raw_flags) if raw_flags else {}
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 2 * 1024 * 1024 * 1024:
                    return self.reply(413, {"error": "上傳影片大小無效或超過 2 GB 上限"})
                self.connection.settimeout(300)
                job = mgr.stage_upload(
                    stream=self.rfile,
                    content_length=length,
                    filename=filename,
                    run_id=run_id,
                    label=label,
                    flags={"preset": preset, "overrides": overrides},
                    finalize=finalize,
                )
                return self.reply(201, {"job": job})

            if path == "/api/dispatch/bookmarks":
                body = self._read_json_body()
                if body.get("action") == "remove":
                    items = mgr.remove_bookmark(str(body.get("id") or ""))
                else:
                    items = mgr.add_bookmark(
                        str(body.get("folder") or ""), str(body.get("label") or "")
                    )
                return self.reply(200, {"bookmarks": items})

            if path == "/api/dispatch/jobs":
                body = self._read_json_body()
                source = body.get("source")
                flags = body.get("flags") if isinstance(body.get("flags"), dict) else {}
                label = str(body.get("label") or "") or None
                files = [str(x) for x in (body.get("files") or [])]
                if source == "local":
                    job = mgr.submit_local_job(
                        batch=str(body.get("batch") or ""),
                        filenames=files,
                        label=label,
                        flags=flags,
                    )
                elif source == "gdrive":
                    job = mgr.submit_gdrive_job(
                        folder_url_or_id=str(body.get("folder") or ""),
                        filenames=files,
                        label=label,
                        flags=flags,
                    )
                elif source == "finalize_upload":
                    job = mgr.finalize_upload_job(str(body.get("run_id") or ""))
                else:
                    raise ValueError(f"不支援的影片來源：{source!r}")
                return self.reply(201, {"job": job})

            m_cancel = re.fullmatch(r"/api/dispatch/jobs/([^/]+)/cancel", path)
            if m_cancel:
                run_id = unquote(m_cancel.group(1))
                return self.reply(200, {"job": mgr.cancel_job(run_id)})
        except PermissionError as exc:
            msg = str(exc).split(":", 1)[-1]
            return self.reply(415, {"error": msg})
        except OverflowError as exc:
            return self.reply(413, {"error": str(exc)})
        except (ValueError, TypeError, UnicodeError) as exc:
            return self.reply(422, {"error": str(exc)})
        except RuntimeError as exc:
            return self.reply(502, {"error": str(exc)})
        return self.reply(404, {"error": "未知選片 API 路徑"})

    def do_GET(self):
        if not self._client_permitted():
            return self.reply(403, {"error": "僅允許本機或 Tailscale 私網連線"})
        parsed = urlparse(self.path)
        if parsed.path == "/api/version":
            return self.reply(200, getattr(self.server, "version", None) or app_version())
        if parsed.path.startswith("/api/dispatch/"):
            return self._handle_dispatch_get(parsed)
        if parsed.path.startswith("/video/"):
            return self.send_video()
        save_route = parsed.path.removesuffix("/saved") + "/save"
        route = (
            self.server.review_routes.get(save_route)
            if parsed.path.endswith("/saved")
            else None
        )
        if route is None or route[4] != "reid":
            return super().do_GET()
        manifest, digest, folder, validator, _prefix, _ = route
        snapshots = []
        for path in sorted(
            folder.glob("reid-*.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True
        ):
            raw = path.read_bytes()
            actual = hashlib.sha256(raw).hexdigest()
            if path.name != f"reid-{actual}.json":
                continue
            try:
                payload = json.loads(raw, parse_constant=_reject_constant)
                stats = validator(payload, manifest, digest)
            except (ValueError, TypeError, UnicodeError):
                continue
            snapshots.append(
                {"filename": path.name, "sha256": actual, "payload": payload, **stats}
            )
        return self.reply(200, {"snapshots": snapshots})

    def do_POST(self):
        if not self._client_permitted():
            return self.reply(403, {"error": "僅允許本機或 Tailscale 私網連線"})
        parsed = urlparse(self.path)
        if parsed.path.startswith("/api/dispatch/"):
            return self._handle_dispatch_post(parsed)
        route = self.server.review_routes.get(parsed.path)
        if route is None:
            return self.reply(404, {"error": "未知儲存路徑"})
        manifest, digest, folder, validator, prefix, limit = route
        if not self._origin_permitted():
            return self.reply(403, {"error": "僅接受本機核對頁儲存"})
        if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            return self.reply(415, {"error": "需要 JSON 核對資料"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self.reply(400, {"error": "無效資料長度"})
        if not 0 < length <= limit:
            return self.reply(413, {"error": "核對資料長度無效或過大"})
        try:
            self.connection.settimeout(10)
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ValueError("資料未傳完整")
            payload = json.loads(raw, parse_constant=_reject_constant)
            summary = validator(payload, manifest, digest)
            if prefix == "reid" and payload["supersedes"] is not None:
                parent = folder / f"reid-{payload['supersedes']}.json"
                if not parent.is_file():
                    raise ValueError("修訂來源不在專案紀錄中；草稿保留")
                parent_raw = parent.read_bytes()
                if hashlib.sha256(parent_raw).hexdigest() != payload["supersedes"]:
                    raise ValueError("修訂來源雜湊不符")
                validator(
                    json.loads(parent_raw, parse_constant=_reject_constant),
                    manifest,
                    digest,
                )
            target, saved_sha = save_immutable(folder, payload, prefix=prefix)
        except (ValueError, TypeError, UnicodeError) as exc:
            return self.reply(422, {"error": str(exc)})
        except OSError:
            return self.reply(
                500, {"error": "本機寫檔失敗，專案尚未儲存；請保留頁面或匯出備份"}
            )
        return self.reply(
            201,
            {"saved": True, "filename": target.name, "sha256": saved_sha, **summary},
        )

    def do_DELETE(self):
        if not self._client_permitted() or not self._origin_permitted():
            return self.reply(403, {"error": "僅接受同源工作台刪除請求"})
        mgr = getattr(self.server, "dispatch", None)
        if mgr is None:
            return self.reply(404, {"error": "未啟用遠端選片與推論服務"})
        parsed = urlparse(self.path)
        m_del = re.fullmatch(r"/api/dispatch/jobs/([^/]+)", parsed.path)
        if not m_del:
            return self.reply(404, {"error": "未知刪除路徑"})
        try:
            mgr.delete_run(unquote(m_del.group(1)))
            return self.reply(200, {"deleted": True})
        except ValueError as exc:
            return self.reply(422, {"error": str(exc)})


def video_allowlist(runs: list[Path]) -> dict[str, Path]:
    """Original videos named by each run's videos.json; read-only, existing files only."""
    allowed = {}
    for run in runs:
        for name, info in json.loads((Path(run) / "videos.json").read_text()).items():
            if Path(name).name != name or not name.lower().endswith(".mp4"):
                raise ValueError(f"invalid video name in videos.json: {name!r}")
            source = (info or {}).get("source_video")
            if source and Path(source).is_file():
                allowed[name] = Path(source).resolve()
    return allowed


def make_server(
    site: Path,
    identity_submissions: Path,
    reid_sets: dict[str, Path],
    port: int,
    videos: dict[str, Path] | None = None,
    *,
    bind_host: str = "127.0.0.1",
    allow_tailscale: bool = False,
    dispatch: object | None = None,
):
    site = Path(site).resolve()
    if (
        not isinstance(reid_sets, dict)
        or not reid_sets
        or any(re.fullmatch(r"reid-[a-z0-9-]+", name) is None for name in reid_sets)
    ):
        raise ValueError("invalid explicit reid sets")
    folders = [
        Path(identity_submissions).resolve(),
        *(Path(p).resolve() for p in reid_sets.values()),
    ]
    if len(folders) != len(set(folders)):
        raise ValueError("review stores must be distinct")
    routes = {}
    for name, folder, validator, prefix in (
        ("identity-audit", identity_submissions, validate_identity, "labels"),
        *(
            (name, folder, validate_submission, "reid")
            for name, folder in reid_sets.items()
        ),
    ):
        raw = (site / name / "manifest.json").read_bytes()
        manifest = json.loads(raw, parse_constant=_reject_constant)
        if prefix == "reid" and manifest["schema"] != MANIFEST_SCHEMA:
            raise ValueError("invalid reidentification review manifest")
        routes[f"/{name}/save"] = (
            manifest,
            hashlib.sha256(raw).hexdigest(),
            Path(folder).resolve(),
            validator,
            prefix,
            max(64 * 1024, 8 * len(raw)),
        )
    server = ThreadingHTTPServer(
        (bind_host, port), functools.partial(WorkbenchHandler, directory=str(site))
    )
    server.review_routes = routes
    server.videos = dict(videos or {})
    server.allow_tailscale = allow_tailscale
    server.dispatch = dispatch
    server.version = app_version()
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--identity-submissions", type=Path, required=True)
    parser.add_argument(
        "--reid-set",
        nargs=2,
        action="append",
        required=True,
        metavar=("NAME", "SUBMISSIONS"),
    )
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument(
        "--video-run",
        type=Path,
        action="append",
        default=[],
        help="run dir whose videos.json source_video files may be streamed read-only",
    )
    parser.add_argument(
        "--tailscale",
        action="store_true",
        help="accept connections from loopback and Tailscale (100.64.0.0/10) only",
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs"),
        help="directory where web-* dispatch runs are stored",
    )
    parser.add_argument(
        "--local-videos",
        type=Path,
        help="root directory of local video batches (defaults to /mnt/d/bxvideos if present, else ~/bx/videos)",
    )
    parser.add_argument(
        "--view-run",
        type=Path,
        action="append",
        default=[],
        help="extra result folder to browse read-only in /judge/ (listed by folder name; "
             "its videos.json source videos are streamed)",
    )
    parser.add_argument(
        "--gdrive-root",
        help="optional default Google Drive folder URL or ID for browsing",
    )
    args = parser.parse_args()
    reid_sets = {name: Path(folder) for name, folder in args.reid_set}
    if len(reid_sets) != len(args.reid_set):
        parser.error("duplicate reid set names")

    from .dispatch import DispatchManager

    base_judge = args.video_run[0] if args.video_run else None
    stores = {"identity-audit": args.identity_submissions, **reid_sets}
    mgr = DispatchManager(
        args.runs_root,
        local_videos_root=args.local_videos,
        default_gdrive_folder=args.gdrive_root,
        base_judge_run=base_judge,
        review_stores=stores,
        view_runs=args.view_run,
    )
    bind_host = "0.0.0.0" if args.tailscale else "127.0.0.1"
    server = make_server(
        args.site,
        args.identity_submissions,
        reid_sets,
        args.port,
        videos=video_allowlist(args.video_run),
        bind_host=bind_host,
        allow_tailscale=args.tailscale,
        dispatch=mgr,
    )
    if base_judge is not None:
        # Build the default /judge/ view in the background (~10 s on a large run) so the
        # first page load does not wait for it. Failures surface later on the page itself.
        def warm():
            try:
                mgr.get_run_view("default")
            except Exception:
                pass

        threading.Thread(target=warm, name="warm-judge-view", daemon=True).start()
    print(f"BXJudge workbench {version_label(server.version)}", flush=True)
    print(f"Local workbench http://127.0.0.1:{server.server_port}/", flush=True)
    if args.tailscale:
        ts_ip = detect_tailscale_ip()
        if ts_ip:
            print(f"Tailscale workbench http://{ts_ip}:{server.server_port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        mgr.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
