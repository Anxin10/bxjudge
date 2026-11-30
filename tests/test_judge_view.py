import json

import pytest

from bxjudge import judge_view as jv


def test_stage_of_maps_known_reasons_and_keeps_unknown_visible():
    assert jv.stage_of("two_bey_singleton_segment") == "track"
    assert jv.stage_of("track_missing@X") == "track"
    assert jv.stage_of("calibration_geometry_missing") == "geometry"
    assert jv.stage_of("identity_unanchored") == "identity"
    assert jv.stage_of("X_stop_reversed") == "finish"
    assert jv.stage_of("after_finish:id_swap_risk") == "finish"
    assert jv.stage_of("finish_candidate_voided:spin:B:2017") == "finish"
    assert jv.stage_of("synthetic_detector") == "detect"
    assert jv.stage_of("brand_new_code") == "other"


def test_stage_states_flags_only_stages_with_reasons():
    states = {
        s["id"]: s
        for s in jv.stage_states(["track_missing@X", "calibration_low_score"])
    }
    assert states["track"]["status"] == "flag"
    assert states["geometry"]["reasons"] == ["calibration_low_score"]
    assert states["finish"]["status"] == "ok"
    assert "other" not in states
    assert jv.stage_states(["weird"])[-1] == {
        "id": "other",
        "label": "其他",
        "status": "flag",
        "reasons": ["weird"],
    }


def row(**kw):
    base = {
        "video": "v.mp4",
        "round": 1,
        "t_launch": 1.0,
        "t_end": 3.0,
        "finish": "spin",
        "winner": "X",
        "points": 1,
        "confidence": 0.9,
        "needs_review": False,
        "review_reasons": [],
        "reviewed": False,
        "reviewer_fix": None,
        "geometry_evidence": None,
        "calibration_id": None,
    }
    return base | kw


def test_round_summary_judged_vs_review():
    judged = jv.round_summary(row(), 0.7)
    assert judged["state"] == "judged" and judged["above_threshold"]
    assert judged["finish_label"] == "耐久"
    review = jv.round_summary(
        row(
            needs_review=True,
            confidence=0.2,
            finish=None,
            review_reasons=["identity_unanchored"],
        ),
        0.7,
    )
    assert review["state"] == "review" and not review["above_threshold"]
    assert review["finish_label"] == "未判定" and review["reasons"] == [
        "identity_unanchored"
    ]
    assert review["blocking_reasons"] == ["identity_unanchored"]
    assert review["info_reasons"] == []
    assert review["info_count"] == 0


def test_partition_reasons_separates_blocking_and_groups_anomalies():
    reasons = [
        "launch_timing_unknown@B",
        "track_evidence_gap@X",
        "track_evidence_gap@B",
        "exit_returned@B",
        "after_finish:pocket_entry_unconfirmed@B",
        "after_finish:track_lost@B",
        "id_swap_risk",
        "X_stop_reversed",
        "X_stop_still",
        "shake_by_bey_impact@500",
        "geometry_window_from_battle_start@449",
        "two_bey_tracking_requires_review",
        "identity_relinked",
        "identity_relink_forced:7",
        "video_anomaly:content_jump@441-442",
        "video_anomaly:content_jump@500-501",
        "video_anomaly:freeze@600-605",
    ]
    blocking, info = jv.partition_reasons(reasons)
    assert blocking == [
        "track_evidence_gap@X",
        "track_evidence_gap@B",
        "X_stop_reversed",
    ]
    by_code = {item["code"]: item for item in info}
    assert by_code["exit_returned@B"]["category"] == "advisory"
    assert by_code["id_swap_risk"]["category"] == "resolved"
    assert by_code["after_finish:track_lost@B"]["category"] == "after_finish"
    assert by_code["X_stop_still"]["category"] == "evidence"
    assert by_code["shake_by_bey_impact@500"]["category"] == "evidence"
    assert by_code["video_anomaly:content_jump"] == {
        "code": "video_anomaly:content_jump",
        "count": 2,
        "category": "video_anomaly",
        "first_span": "441-442",
        "last_span": "500-501",
    }
    assert by_code["video_anomaly:freeze"] == {
        "code": "video_anomaly:freeze",
        "count": 1,
        "category": "video_anomaly",
        "first_span": "600-605",
    }


def test_partition_reasons_keeps_id_swap_risk_blocking_without_relink():
    blocking, info = jv.partition_reasons(["id_swap_risk", "X_stop_reversed"])
    assert blocking == ["id_swap_risk", "X_stop_reversed"]
    assert info == []


def test_build_view_stages_and_counts_use_blocking_reasons(tmp_path):
    run_dir = tmp_path / "e13_run"
    (run_dir / "trajectories").mkdir(parents=True)
    rows = [
        row(
            round=2,
            needs_review=True,
            confidence=0.90,
            review_reasons=[
                "track_evidence_gap@X",
                "exit_returned@B",
                "id_swap_risk",
                "X_stop_reversed",
                "geometry_window_from_battle_start@449",
                "identity_relinked",
                "identity_relink_forced:7",
                "after_finish:track_lost@B",
                "video_anomaly:content_jump@441-442",
                "video_anomaly:content_jump@442-443",
            ],
        )
    ]
    (run_dir / "rounds.json").write_text(json.dumps(rows))
    view = jv.build_view(run_dir, 0.80)
    r2 = view["rounds"]["v_r2"]
    assert r2["blocking_reasons"] == ["track_evidence_gap@X", "X_stop_reversed"]
    assert r2["info_count"] == 8
    flagged_stages = {s["id"] for s in r2["stages"] if s["status"] == "flag"}
    assert flagged_stages == {"track", "finish"}
    assert all(s["id"] != "other" for s in r2["stages"])
    assert view["index"]["rounds"][0]["reason_count"] == 2
    assert view["index"]["rounds"][0]["info_count"] == 8
    assert dict((c, n) for c, n, _ in view["index"]["top_reasons"]) == {
        "track_evidence_gap": 1,
        "X_stop_reversed": 1,
    }


def test_build_view_waives_brief_track_evidence_gaps_from_trajectory(tmp_path):
    run_dir = tmp_path / "run"
    traj_dir = run_dir / "trajectories"
    traj_dir.mkdir(parents=True)
    fps = 120.0
    # X has a brief 20-frame (0.17s <= 0.50s) gap; B has a 74-frame (0.62s > 0.50s) gap.
    lines = ["frame,t,side,track_id,cls,x,y,zone,score"]
    for f in list(range(100, 150)) + list(range(171, 301)):
        lines.append(f"{f},{f / fps:.6f},X,1,bey,400.0,300.0,battle_area,0.95")
    for f in list(range(100, 150)) + list(range(225, 301)):
        lines.append(f"{f},{f / fps:.6f},B,2,bey,500.0,320.0,battle_area,0.95")
    (traj_dir / "v_r1.csv").write_text("\n".join(lines) + "\n")

    rows = [
        row(
            round=1,
            needs_review=True,
            confidence=0.92,
            t_launch=100 / fps,
            t_end=290 / fps,
            review_reasons=[
                "track_evidence_gap@X",
                "track_evidence_gap@B",
                "X_stop_reversed",
            ],
        )
    ]
    (run_dir / "rounds.json").write_text(json.dumps(rows))
    view = jv.build_view(run_dir, 0.80)
    r1 = view["rounds"]["v_r1"]
    assert r1["blocking_reasons"] == ["track_evidence_gap@B", "X_stop_reversed"]
    by_code = {item["code"]: item for item in r1["info_reasons"]}
    assert by_code["track_evidence_gap@X"]["category"] == "advisory"
    assert by_code["track_evidence_gap@X"]["gap_s"] == pytest.approx(20 / fps, abs=0.02)
    assert view["index"]["rounds"][0]["reason_count"] == 2
    assert view["index"]["rounds"][0]["info_count"] == 1
    flagged_stages = {s["id"] for s in r1["stages"] if s["status"] == "flag"}
    assert flagged_stages == {"track", "finish"}


def test_build_view_ignores_pre_launch_setup_gap_for_track_evidence_gap(tmp_path):
    run_dir = tmp_path / "run"
    traj_dir = run_dir / "trajectories"
    traj_dir.mkdir(parents=True)
    fps = 120.0
    # B has a 2.2s gap before launch (f125..f394), but only a 3-frame (0.025s) gap
    # during battle [418..819]. Must waive track_evidence_gap@B.
    lines = ["frame,t,side,track_id,cls,x,y,zone,score"]
    for f in range(418, 825):
        lines.append(f"{f},{f / fps:.6f},X,1,bey,400.0,300.0,battle_area,0.95")
    for f in list(range(39, 126)) + list(range(394, 421)) + list(range(424, 825)):
        lines.append(f"{f},{f / fps:.6f},B,2,bey,500.0,320.0,battle_area,0.95")
    (traj_dir / "v_r1.csv").write_text("\n".join(lines) + "\n")

    rows = [
        row(
            round=1,
            finish="xtreme",
            winner="B",
            needs_review=False,
            confidence=0.92,
            t_launch=418 / fps,
            t_end=819 / fps,
            review_reasons=["track_evidence_gap@B", "identity_relinked"],
        )
    ]
    (run_dir / "rounds.json").write_text(json.dumps(rows))
    view = jv.build_view(run_dir, 0.80)
    r1 = view["rounds"]["v_r1"]
    assert r1["state"] == "judged"
    assert r1["blocking_reasons"] == []
    by_code = {item["code"]: item for item in r1["info_reasons"]}
    assert by_code["track_evidence_gap@B"]["category"] == "advisory"
    assert by_code["track_evidence_gap@B"]["gap_s"] == pytest.approx(3 / fps, abs=0.01)
    assert all(s["status"] == "ok" for s in r1["stages"])


def test_partition_reasons_waives_launch_release_unobserved():
    blocking, info = jv.partition_reasons(
        ["launch_release_unobserved@1", "launch_release_unobserved@12"]
    )
    assert blocking == []
    assert [item["code"] for item in info] == [
        "launch_release_unobserved@1",
        "launch_release_unobserved@12",
    ]
    assert all(item["category"] == "advisory" for item in info)
    assert all(s["status"] == "ok" for s in jv.stage_states(blocking))


def test_resolve_view_launch_frame_uses_round_release_then_battle_start():
    geom = {
        "phase": {"releases": {"1": 449}},
        "launch_timing": {
            "round_releases": {
                "1": {"74": {"frame": 420, "confirmed_at_frame": 421}},
                "2": {},
            }
        },
    }
    # Round 1: t_launch was 0 (untrimmed), round_releases has f420 -> align to 420
    assert jv.resolve_view_launch_frame(
        row(round=1, t_launch=0.0, t_end=21.5, review_reasons=["geometry_window_from_battle_start@432"]),
        geom,
        base_frame=0,
        end_frame=2580,
    ) == (420, "release")
    # Round 2: no release in [0, 300], falls back to battle_start@150
    assert jv.resolve_view_launch_frame(
        row(round=2, t_launch=0.0, t_end=2.5, review_reasons=["geometry_window_from_battle_start@150"]),
        geom,
        base_frame=0,
        end_frame=300,
    ) == (150, "battle_start")
    # Round 3: short round [97, 98] must NOT borrow phase.releases=449 from another round
    assert jv.resolve_view_launch_frame(
        row(round=3, t_launch=0.81, t_end=0.82, review_reasons=[]),
        geom,
        base_frame=97,
        end_frame=98,
    ) == (97, "round_start")


def write_csv(path, rows):
    path.write_text(
        "frame,t,side,track_id,cls,x,y,zone,score\n"
        + "".join(",".join(map(str, r)) + "\n" for r in rows)
    )


def test_pack_trajectory_groups_by_side_and_handles_header_only(tmp_path):
    empty = tmp_path / "e.csv"
    write_csv(empty, [])
    assert jv.pack_trajectory(empty) == ({}, {})
    assert jv.pack_trajectory(tmp_path / "missing.csv") == ({}, {})
    path = tmp_path / "t.csv"
    write_csv(
        path,
        [
            (30, 1.0, "X", 5, "bey", 10, 20, "battle", 0.9),
            (30, 1.0, "B", 6, "bey", 50, 60, "battle", 0.8),
            (31, 1.0333, "X", 5, "bey", 11, 21, "battle", 0.9),
            (32, 1.0667, "X", 5, "bey", "", "", "unknown", ""),
        ],
    )
    sides, times = jv.pack_trajectory(path)
    assert [p[1] for p in sides["X"]] == [10.0, 11.0] and len(sides["B"]) == 1
    assert times == {30: 1.0, 31: 1.0333}
    sides, _ = jv.pack_trajectory(path, max_points=1)
    assert len(sides["X"]) == 1


def test_stadium_zones_missing_unaligned_and_warped():
    assert jv.stadium_zones(None, None, 0)["status"] == "missing"
    calib = {"stadium": [[0, 0], [10, 0], [10, 10]]}
    assert jv.stadium_zones(calib, {"samples": {}}, 0)["status"] == "unavailable"
    shift = [[1, 0, 5], [0, 1, -2], [0, 0, 1]]
    geometry = {
        "samples": {
            0: {"frame": 0, "status": "tracking", "alignment": None},
            100: {
                "frame": 100,
                "status": "tracking",
                "alignment": {"homography": shift},
            },
        }
    }
    out = jv.stadium_zones(calib, geometry, 100)
    assert out["status"] == "launch_reference" and out["sample_frame"] == 100
    assert out["zones"]["stadium"][1] == [15.0, -2.0]


def test_stadium_zones_packs_deduplicated_live_frames_in_range():
    calib = {"stadium": [[0, 0], [10, 0], [10, 10]], "battle_area": [[2, 2], [8, 2], [8, 8]]}
    h1 = [[1, 0, 5], [0, 1, -2], [0, 0, 1]]
    h2 = [[1, 0, 12], [0, 1, 3], [0, 0, 1]]
    geometry = {
        "samples": {
            99: {"frame": 99, "status": "tracking", "alignment": {"homography": h1}},
            100: {"frame": 100, "status": "tracking", "alignment": {"homography": h1}},
            101: {"frame": 101, "status": "tracking", "alignment": {"homography": h1}},
            102: {"frame": 102, "status": "lost", "alignment": None},
            103: {"frame": 103, "status": "relocated", "alignment": {"homography": h2}},
            104: {"frame": 104, "status": "bridged", "alignment": {"homography": h2}},
        }
    }
    out = jv.stadium_zones(calib, geometry, 100, frame_range=(100, 104))
    assert out["status"] == "launch_reference"
    assert out["base_zones"]["stadium"] == [[0, 0], [10, 0], [10, 10]]
    # f100 starts with h1; f101 is identical so deduplicated; f102 is lost (None);
    # f103 is relocated h2; f104 is bridged (not verified) so marked None.
    assert out["frames"] == [
        [100, [1.0, 0.0, 5.0, 0.0, 1.0, -2.0, 0.0, 0.0, 1.0], "tracking"],
        [102, None, "lost"],
        [103, [1.0, 0.0, 12.0, 0.0, 1.0, 3.0, 0.0, 0.0, 1.0], "relocated"],
        [104, None, "bridged"],
    ]


def test_round_boxes_marks_primary_side_and_candidates():
    two_bey = {
        "rounds": {
            "1": {
                "members": {"5": [1]},
                "identity_unknown_since": {},
                "identity_unknown_intervals": {},
                "observations": [
                    {
                        "frame": 30,
                        "box": [0, 0, 20, 30],
                        "score": 0.9,
                        "entity_id": 1,
                        "identity_valid": True,
                    }
                ],
                "unassigned": [
                    {
                        "frame": 30,
                        "box": [40, 40, 60, 60],
                        "score": 0.4,
                        "reason": "duplicate_box",
                    }
                ],
            }
        }
    }
    boxes = jv.round_boxes(two_bey, 1, {30: 1.0}, 30.0, {"5": "X"})
    assert boxes[0][:2] == [1.0, 30]
    kinds = {b[5]: b[6] for b in boxes[0][2]}
    assert kinds == {"primary": "X", "candidate": "duplicate_box"}
    assert jv.round_boxes(two_bey, 2, {}, 30.0, {}) == []


@pytest.fixture
def run(tmp_path):
    run = tmp_path / "run"
    (run / "trajectories").mkdir(parents=True)
    rows = [
        row(),
        row(
            round=2,
            needs_review=True,
            confidence=0.1,
            review_reasons=["calibration_geometry_missing", "track_missing@X"],
        ),
    ]
    (run / "rounds.json").write_text(json.dumps(rows))
    (run / "videos.json").write_text(
        json.dumps(
            {
                "v.mp4": {
                    "source_video": "/videos/v.mp4",
                    "calibration": {"id": "c1", "kind": "auto", "score": 0.8},
                }
            }
        )
    )
    write_csv(
        run / "trajectories" / "v_r1.csv",
        [(30, 1.0, "X", 5, "bey", 10, 20, "battle", 0.9)],
    )
    return run


def test_build_view_reads_run_without_writing(run, tmp_path):
    before = sorted((p.name, p.stat().st_mtime_ns) for p in run.rglob("*"))
    store = tmp_path / "store"
    store.mkdir()
    (store / "reid-a.json").write_text("{}")
    view = jv.build_view(run, 0.7, {"reid-review": store, "absent": tmp_path / "nope"})
    assert sorted((p.name, p.stat().st_mtime_ns) for p in run.rglob("*")) == before
    index = view["index"]
    assert index["round_count"] == 2 and index["review_count"] == 1
    assert index["rounds"][0]["key"] == "v_r2"  # review rounds first
    assert index["stores"] == {"reid-review": 1, "absent": 0}
    assert view["videos"] == {"v.mp4": "/videos/v.mp4"}
    r2 = view["rounds"]["v_r2"]
    assert r2["src"] == "/video/v.mp4" and r2["geometry"]["status"] == "missing"
    assert {s["id"] for s in r2["stages"] if s["status"] == "flag"} == {
        "geometry",
        "track",
    }
    assert view["rounds"]["v_r1"]["tracks"]["X"][0][1] == 10.0


def test_media_offset_reads_stream_start_and_degrades_to_zero(tmp_path, monkeypatch):
    clip = tmp_path / "v.mp4"
    clip.write_bytes(b"x")

    class Done:
        stdout = json.dumps(
            {
                "streams": [{"start_time": "0.939000"}],
                "format": {"start_time": "0.000000"},
            }
        )

    monkeypatch.setattr(jv.subprocess, "run", lambda *a, **k: Done)
    assert jv.media_offset(str(clip)) == 0.939
    assert (
        jv.media_offset(None) == 0.0
        and jv.media_offset(str(tmp_path / "gone.mp4")) == 0.0
    )

    def fail(*a, **k):
        raise jv.subprocess.CalledProcessError(1, "ffprobe")

    monkeypatch.setattr(jv.subprocess, "run", fail)
    assert jv.media_offset(str(clip)) == 0.0
