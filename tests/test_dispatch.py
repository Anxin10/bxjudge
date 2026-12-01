from __future__ import annotations

import hashlib
import io
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import yaml

from bxjudge import dispatch as dp
from bxjudge import workbench_server as ws


def test_parse_gdrive_folder_id_accepts_urls_and_rejects_flags():
    url = "https://drive.google.com/drive/u/0/folders/1AbCdEfGhIjKlMnOpQrStUvWxYz0123?usp=sharing"
    assert dp.parse_gdrive_folder_id(url) == "1AbCdEfGhIjKlMnOpQrStUvWxYz0123"
    assert dp.parse_gdrive_folder_id("1AbCdEfGhIjKlMnOpQrStUvWxYz0123") == "1AbCdEfGhIjKlMnOpQrStUvWxYz0123"
    for bad in ("", "-malicious-flag", "../etc/passwd", "short", "https://example.com/not-drive"):
        with pytest.raises(ValueError):
            dp.parse_gdrive_folder_id(bad)


def test_build_experiment_configs_writes_isolated_yamls_without_mutating_repo(tmp_path):
    repo_cfg = Path(__file__).resolve().parents[1] / "config"
    before = {p.name: p.read_bytes() for p in repo_cfg.glob("*.yaml")}

    stable_dir = tmp_path / "stable"
    dp.build_experiment_configs(stable_dir, dp.resolve_flags(preset="stable"))
    assert yaml.safe_load((stable_dir / "dynamic_calibration.yaml").read_text())["conditional_gap_enabled"] is False
    assert yaml.safe_load((stable_dir / "identity.yaml").read_text())["prelaunch_setup_anchor_enabled"] is False
    assert yaml.safe_load((stable_dir / "finish_fusion.yaml").read_text())["enabled"] is False
    assert yaml.safe_load((stable_dir / "stadium_finder.yaml").read_text())["later_windows_enabled"] is False

    all_dir = tmp_path / "all"
    flags = dp.resolve_flags(preset="all_on", overrides={"e4b": False, "vlm": True})
    dp.build_experiment_configs(all_dir, flags)
    assert yaml.safe_load((all_dir / "dynamic_calibration.yaml").read_text())["conditional_gap_enabled"] is True
    ident = yaml.safe_load((all_dir / "identity.yaml").read_text())
    assert ident["prelaunch_setup_anchor_enabled"] is True
    assert ident["release_clock_trim_enabled"] is True
    assert ident["phase_release_evidence_enabled"] is True
    assert ident["geometry_window_from_landing_enabled"] is True
    ff = yaml.safe_load((all_dir / "finish_fusion.yaml").read_text())
    assert ff["enabled"] is True
    assert ff["continuous_approach_guard_enabled"] is False
    if "tilt_gate_enabled" in ff:
        assert ff["tilt_gate_enabled"] is True
    assert yaml.safe_load((all_dir / "stadium_finder.yaml").read_text())["later_windows_enabled"] is True
    assert flags["vlm"] is True

    after = {p.name: p.read_bytes() for p in repo_cfg.glob("*.yaml")}
    assert before == after


def _fake_round_writer(job_dir: Path, videos: list[Path], log_path: Path, stop_event: threading.Event | None = None):
    result_dir = job_dir / "result"
    (result_dir / "trajectories").mkdir(parents=True, exist_ok=True)
    rows = []
    videos_meta = {}
    with log_path.open("a", encoding="utf-8") as log_f:
        for v in videos:
            if stop_event and stop_event.is_set():
                return 143
            log_f.write(f"INFO {v.name}: processing 1.000s / playback 10.000s\n")
            log_f.flush()
            rows.append({
                "video": v.name,
                "round": 1,
                "t_launch": 0.5,
                "t_end": 9.5,
                "finish": "spin",
                "winner": "X",
                "points": 1,
                "confidence": 0.91,
                "needs_review": False,
                "review_reasons": [],
                "reviewed": False,
                "reviewer_fix": None,
                "geometry_evidence": None,
                "calibration_id": None,
            })
            videos_meta[v.name] = {"source_video": str(v.resolve()), "duration_s": 10.0}
    (result_dir / "rounds.json").write_text(json.dumps(rows), encoding="utf-8")
    (result_dir / "videos.json").write_text(json.dumps(videos_meta), encoding="utf-8")
    return 0


def test_local_listing_bookmarks_queue_and_safe_deletion(tmp_path):
    runs_root = tmp_path / "runs"
    local_videos = tmp_path / "bx_videos"
    batch_dir = local_videos / "20261024"
    batch_dir.mkdir(parents=True)
    mp4 = batch_dir / "match_01.mp4"
    mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42fakevideo")

    # Non-web research run that must NEVER be deletable
    research_run = runs_root / "e0-baseline-20261124"
    research_run.mkdir(parents=True)
    (research_run / "important.json").write_text("{}")

    mgr = dp.DispatchManager(
        runs_root=runs_root,
        local_videos_root=local_videos,
        runner=lambda job_dir, vids, log_p, stop_ev: _fake_round_writer(job_dir, vids, log_p, stop_ev),
        video_validator=lambda p: p.suffix.lower() == ".mp4" and p.stat().st_size > 8,
    )
    try:
        batches = mgr.list_local_batches()
        assert len(batches["batches"]) == 1 and batches["batches"][0]["name"] == "20261024"
        listing = mgr.list_local_batches("20261024")
        assert [f["name"] for f in listing["files"]] == ["match_01.mp4"]
        with pytest.raises(ValueError):
            mgr.list_local_batches("../runs")

        # Bookmarks CRUD
        saved = mgr.add_bookmark("https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOpQrStUvWx", "10/24 窩室週賽")
        assert len(saved) == 1 and saved[0]["id"] == "1AbCdEfGhIjKlMnOpQrStUvWx"
        after_rm = mgr.remove_bookmark("1AbCdEfGhIjKlMnOpQrStUvWx")
        assert after_rm == []

        # Submit local job -> symlinks video without duplicating & completes
        job = mgr.submit_local_job(batch="20261024", filenames=["match_01.mp4"], label="night-cup", flags={"preset": "stable"})
        run_id = job["id"]
        assert run_id.startswith("web-")
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            cur = mgr.get_job(run_id)
            if cur["status"] in ("done", "failed"):
                break
            time.sleep(0.05)
        cur = mgr.get_job(run_id)
        assert cur["status"] == "done" and cur["done_videos"] == 1
        linked = runs_root / run_id / "videos" / "match_01.mp4"
        assert linked.is_symlink()

        # Refuse deleting non-web run; allow deleting finished web-* run without deleting source mp4
        with pytest.raises(ValueError):
            mgr.delete_run("e0-baseline-20261124")
        mgr.delete_run(run_id)
        assert not (runs_root / run_id).exists()
        assert mp4.is_file()
        assert research_run.is_dir()
    finally:
        mgr.shutdown()


def test_cancel_queued_and_running_jobs(tmp_path):
    started = threading.Event()
    release = threading.Event()

    def slow_runner(job_dir: Path, videos: list[Path], log_path: Path, stop_event: threading.Event):
        started.set()
        while not release.is_set():
            if stop_event.is_set():
                return -15
            time.sleep(0.02)
        return _fake_round_writer(job_dir, videos, log_path, stop_event)

    local_videos = tmp_path / "bx_videos"
    (local_videos / "b1").mkdir(parents=True)
    (local_videos / "b1" / "a.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42aaaa")

    mgr = dp.DispatchManager(
        runs_root=tmp_path / "runs",
        local_videos_root=local_videos,
        runner=slow_runner,
        video_validator=lambda p: True,
    )
    try:
        j1 = mgr.submit_local_job(batch="b1", filenames=["a.mp4"], label="first")
        j2 = mgr.submit_local_job(batch="b1", filenames=["a.mp4"], label="second")
        assert started.wait(timeout=3.0)

        # Cancel j2 while queued
        c2 = mgr.cancel_job(j2["id"])
        assert c2["status"] == "cancelled"

        # Refuses deleting j1 while still running, then cancels j1 cleanly
        with pytest.raises(ValueError, match="running"):
            mgr.delete_run(j1["id"])
        c1 = mgr.cancel_job(j1["id"])
        assert c1["status"] == "cancelled"
    finally:
        release.set()
        mgr.shutdown()


def _make_minimal_site(tmp_path: Path):
    from bxjudge.reid_review import MANIFEST_SCHEMA

    site = tmp_path / "site"
    (site / "identity-audit").mkdir(parents=True)
    (site / "identity-audit/manifest.json").write_text(json.dumps({"cases": []}))
    (site / "reid-review").mkdir(parents=True)
    reid_manifest = {"schema": MANIFEST_SCHEMA, "cases": []}
    (site / "reid-review/manifest.json").write_text(json.dumps(reid_manifest))
    id_sub = tmp_path / "id_sub"
    reid_sub = tmp_path / "reid_sub"
    id_sub.mkdir()
    reid_sub.mkdir()
    return site, id_sub, {"reid-review": reid_sub}


def test_http_dispatch_endpoints_and_network_allowlist(tmp_path):
    assert ws.is_allowed_client_ip("127.0.0.1", allow_tailscale=False) is True
    assert ws.is_allowed_client_ip("100.100.10.20", allow_tailscale=False) is False
    assert ws.is_allowed_client_ip("100.100.10.20", allow_tailscale=True) is True
    assert ws.is_allowed_client_ip("100.64.123.55", allow_tailscale=True) is True
    assert ws.is_allowed_client_ip("192.168.1.103", allow_tailscale=True) is False
    assert ws.is_allowed_client_ip("8.8.8.8", allow_tailscale=True) is False

    site, id_sub, reid_sets = _make_minimal_site(tmp_path)
    local_videos = tmp_path / "bx_videos"
    (local_videos / "20261101").mkdir(parents=True)
    sample = local_videos / "20261101" / "clip.mp4"
    sample.write_bytes(b"0123456789abcdef" * 4)

    mgr = dp.DispatchManager(
        runs_root=tmp_path / "runs",
        local_videos_root=local_videos,
        runner=lambda job_dir, vids, log_p, stop_ev: _fake_round_writer(job_dir, vids, log_p, stop_ev),
        video_validator=lambda p: p.stat().st_size > 10,
    )
    server = ws.make_server(site, id_sub, reid_sets, 0, dispatch=mgr, allow_tailscale=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        # Cross-origin POST must be rejected with 403
        bad_req = urllib.request.Request(
            f"{base}/api/dispatch/jobs",
            data=json.dumps({"source": "local", "batch": "20261101", "files": ["clip.mp4"]}).encode(),
            headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req)
        assert exc_info.value.code == 403

        # Valid upload creates a job, runs inference, exposes /api/dispatch/runs/<id>/index.json & video streaming
        upload_req = urllib.request.Request(
            f"{base}/api/dispatch/upload?filename=phone_clip.mp4&label=phone&preset=stable",
            data=b"0123456789abcdef" * 8,
            headers={"Content-Type": "video/mp4", "Origin": base},
            method="POST",
        )
        with urllib.request.urlopen(upload_req) as resp:
            created = json.loads(resp.read())
        run_id = created["job"]["id"]

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with urllib.request.urlopen(f"{base}/api/dispatch/jobs") as resp:
                jobs = json.loads(resp.read())["jobs"]
            if jobs and jobs[0]["status"] == "done":
                break
            time.sleep(0.05)

        with urllib.request.urlopen(f"{base}/api/dispatch/runs") as resp:
            runs_payload = json.loads(resp.read())
        assert any(r["id"] == run_id for r in runs_payload["runs"])

        with urllib.request.urlopen(f"{base}/api/dispatch/runs/{run_id}/index.json") as resp:
            idx = json.loads(resp.read())
        assert idx["round_count"] == 1

        with urllib.request.urlopen(f"{base}/api/dispatch/runs/{run_id}/data/phone_clip_r1.json") as resp:
            round_data = json.loads(resp.read())
        assert round_data["src"] == f"/video/{run_id}/phone_clip.mp4"

        # Range request on the newly uploaded video works without server restart
        range_req = urllib.request.Request(
            f"{base}/video/{run_id}/phone_clip.mp4", headers={"Range": "bytes=0-15"}
        )
        with urllib.request.urlopen(range_req) as resp:
            assert resp.status == 206
            assert resp.read() == b"0123456789abcdef"
    finally:
        server.shutdown()
        server.server_close()
        mgr.shutdown()


def test_app_version_reports_package_and_git(tmp_path):
    from bxjudge import __version__

    info = ws.app_version()
    assert info["version"] == __version__
    assert set(info) >= {"branch", "commit", "dirty", "committed_at"}
    # Outside a git checkout the git fields are empty, the version is still there.
    bare = ws.app_version(tmp_path)
    assert bare["version"] == __version__ and bare["commit"] is None
    assert ws.version_label(bare) == f"v{__version__}"
    assert ws.version_label({**bare, "branch": "main", "commit": "abc1234", "dirty": True}).endswith(
        "main@abc1234（有未提交修改）"
    )


def test_view_runs_listed_and_resolved(tmp_path):
    run = tmp_path / "exp" / "dev-e12"
    run.mkdir(parents=True)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"x")
    (run / "rounds.json").write_text(json.dumps([{"needs_review": True}, {"needs_review": False}]))
    (run / "videos.json").write_text(json.dumps({"clip.mp4": {"source_video": str(video)}}))
    mgr = dp.DispatchManager(tmp_path / "runs", view_runs=[run])
    listed = {r["id"]: r for r in mgr.list_viewable_runs()["runs"]}
    assert listed["dev-e12"]["round_count"] == 2 and listed["dev-e12"]["review_count"] == 1
    assert mgr.resolve_video("dev-e12", "clip.mp4") == video.resolve()
    assert mgr.resolve_video("dev-e12", "../clip.mp4") is None
    with pytest.raises(ValueError):
        dp.DispatchManager(tmp_path / "runs2", view_runs=[run, run])
    with pytest.raises(ValueError):
        dp.DispatchManager(tmp_path / "runs3", view_runs=[tmp_path / "exp"])  # no rounds.json


def test_all_on_turns_on_e11_to_e13(tmp_path):
    flags = dp.resolve_flags(preset="all_on")
    assert flags["e11"] and flags["e12"] and flags["e13"] and not flags["vlm"]
    written = dp.build_experiment_configs(tmp_path, flags)
    ident = yaml.safe_load(written["identity"].read_text(encoding="utf-8"))
    assert ident["identity_relink_enabled"] and ident["tiered_review_enabled"]
    assert ident["geometry_window_from_battle_start_enabled"]
    dyn = yaml.safe_load(written["dynamic_calibration"].read_text(encoding="utf-8"))
    assert dyn["conditional_gap_max_s"] == 2.0 and dyn["conditional_gap_max_error_px"] == 8.0
    stable = dp.resolve_flags()
    assert not any(stable[k] for k in ("e11", "e12", "e13"))


def test_default_stadium_finder_config_override_takes_effect(tmp_path, monkeypatch):
    """dispatch_runner rebinds stadium_finder.DEFAULT_STADIUM_FINDER_CONFIG per job; a no-arg
    load_stadium_finder_config() call (as load_stadium_tools makes) must read that job YAML."""
    from bxjudge import stadium_finder as sf

    sf_path = tmp_path / "stadium_finder.yaml"
    raw = yaml.safe_load(sf.DEFAULT_STADIUM_FINDER_CONFIG.read_text(encoding="utf-8"))
    raw["later_windows_enabled"] = True
    raw["keypoint_pair_rail_fallback_enabled"] = True
    sf_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    monkeypatch.setattr(sf, "DEFAULT_STADIUM_FINDER_CONFIG", sf_path)
    cfg = sf.load_stadium_finder_config()
    assert cfg.later_windows_enabled is True
    assert cfg.keypoint_pair_rail_fallback_enabled is True


def test_e9b_experiment_switch_controls_pair_rail_fallback(tmp_path):
    stable = dp.resolve_flags(preset="stable")
    assert stable["e9b"] is False
    stable_written = dp.build_experiment_configs(tmp_path / "stable", stable)
    sf_stable = yaml.safe_load(stable_written["stadium_finder"].read_text(encoding="utf-8"))
    assert sf_stable["keypoint_pair_rail_fallback_enabled"] is False

    all_on = dp.resolve_flags(preset="all_on")
    assert all_on["e9b"] is True
    all_written = dp.build_experiment_configs(tmp_path / "all_on", all_on)
    sf_all = yaml.safe_load(all_written["stadium_finder"].read_text(encoding="utf-8"))
    assert sf_all["keypoint_pair_rail_fallback_enabled"] is True

    only_e9b = dp.resolve_flags(preset="stable", overrides={"e9b": True})
    only_written = dp.build_experiment_configs(tmp_path / "only_e9b", only_e9b)
    sf_only = yaml.safe_load(only_written["stadium_finder"].read_text(encoding="utf-8"))
    assert sf_only["keypoint_pair_rail_fallback_enabled"] is True
    assert sf_only["later_windows_enabled"] is False

    no_e9b = dp.resolve_flags(preset="all_on", overrides={"e9b": False})
    no_written = dp.build_experiment_configs(tmp_path / "no_e9b", no_e9b)
    sf_no = yaml.safe_load(no_written["stadium_finder"].read_text(encoding="utf-8"))
    assert sf_no["keypoint_pair_rail_fallback_enabled"] is False
    assert sf_no["later_windows_enabled"] is True


def test_dispatch_page_and_js_expose_all_experiment_flags():
    import re

    from bxjudge.workbench_theme import render_dispatch_page

    html = render_dispatch_page()
    js = (Path(__file__).resolve().parents[1] / "src" / "bxjudge" / "web" / "dispatch.js").read_text(
        encoding="utf-8"
    )
    m = re.search(r"const\s+EXP_FLAGS\s*=\s*\[([^\]]+)\]", js)
    assert m is not None
    js_flags = re.findall(r"'([^']+)'", m.group(1))
    assert "e9b" in dp.EXPERIMENT_KEYS
    for key in dp.EXPERIMENT_KEYS:
        assert f'data-flag="{key}"' in html
        assert key in js_flags


def test_web_ui_defaults_to_all_on_preset(tmp_path):
    from bxjudge.workbench_theme import render_dispatch_page

    html = render_dispatch_page()
    js = (Path(__file__).resolve().parents[1] / "src" / "bxjudge" / "web" / "dispatch.js").read_text(
        encoding="utf-8"
    )
    assert 'class="preset-btn active" data-preset="all_on"' in html
    assert "let activePreset = 'all_on';" in js
    assert "applyPreset('all_on');" in js

    site, id_sub, reid_sets = _make_minimal_site(tmp_path)
    mgr = dp.DispatchManager(
        runs_root=tmp_path / "runs",
        local_videos_root=tmp_path / "bx_videos",
        runner=lambda job_dir, vids, log_p, stop_ev: _fake_round_writer(job_dir, vids, log_p, stop_ev),
        video_validator=lambda p: p.stat().st_size > 10,
    )
    server = ws.make_server(site, id_sub, reid_sets, 0, dispatch=mgr)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        req = urllib.request.Request(
            f"{base}/api/dispatch/upload?filename=default_clip.mp4&label=default",
            data=b"0123456789abcdef" * 4,
            headers={"Content-Type": "video/mp4", "Origin": base},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            created = json.loads(resp.read())
        assert created["job"]["preset"] == "all_on"
        assert created["job"]["flags"]["e11"] is True

        stable_req = urllib.request.Request(
            f"{base}/api/dispatch/upload?filename=stable_clip.mp4&label=stable&preset=stable",
            data=b"0123456789abcdef" * 4,
            headers={"Content-Type": "video/mp4", "Origin": base},
            method="POST",
        )
        with urllib.request.urlopen(stable_req) as resp:
            stable_created = json.loads(resp.read())
        assert stable_created["job"]["preset"] == "stable"
        assert stable_created["job"]["flags"]["e11"] is False
    finally:
        server.shutdown()
        server.server_close()
