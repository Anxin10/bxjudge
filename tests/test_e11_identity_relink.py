"""E11 identity relink: synthetic rounds only (no video, holdout or identity-test data)."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from bxjudge.identity import load_identity_policy
from bxjudge.identity_relink import bhattacharyya, load_relink_policy, relink_round
from bxjudge.two_bey_integration import PhysicalRound
from bxjudge.types import Detection, Track

ROOT = Path(__file__).resolve().parents[1]
FPS = 30.0
SIZE = (1280, 720)
RED = [0.9, 0.05, 0.05, 0.0]
BLUE = [0.05, 0.05, 0.9, 0.0]
GREEN = [0.0, 0.1, 0.0, 0.9]
GREY = [0.25, 0.25, 0.25, 0.25]
OFFSET = 10


def box(x, y, r=20):
    return [float(x - r), float(y - r), float(x + r), float(y + r)]


def obs(frame, x, y, entity, native):
    return {"frame": frame, "box": box(x, y), "score": 0.9, "entity_id": entity,
            "native_id": native, "identity_valid": True}


def make_round(observations, unknown_since=None, unassigned=(), reacquisitions=()):
    tracks = []
    for entity in (0, 1):
        dets = [Detection(o["frame"], "bey", tuple(o["box"]), o["score"])
                for o in observations if o["entity_id"] == entity]
        tracks.append(Track(OFFSET + entity, "bey", dets))
    record = {
        "segment_status": "paired_observations",
        "observations": observations,
        "identity_unknown_since": {str(OFFSET + k): v for k, v in (unknown_since or {}).items()},
        "identity_unknown_intervals": {},
        "unassigned": list(unassigned),
        "reacquisitions": list(reacquisitions),
    }
    return PhysicalRound(tracks, {OFFSET: [1], OFFSET + 1: [2]}, record)


def colours(observations, rule, extra=()):
    return {(o["frame"], tuple(o["box"])): np.array(rule(o)) for o in [*observations, *extra]}


@pytest.fixture
def policy():
    return load_relink_policy(ROOT / "config/identity_relink.yaml")


def track_of(physical, frame, x):
    for t in physical.tracks:
        for d in t.dets:
            if d.frame == frame and abs((d.box[0] + d.box[2]) / 2 - x) < 1:
                return t.track_id
    return None


def test_shipped_configs_valid_and_off_by_default(policy):
    assert policy["beam_width"] >= 1
    assert load_identity_policy(ROOT / "config/identity.yaml")["identity_relink_enabled"] is False


def test_old_identity_config_without_switch_still_loads(tmp_path):
    cfg = yaml.safe_load((ROOT / "config/identity.yaml").read_text())
    cfg.pop("identity_relink_enabled")
    path = tmp_path / "identity.yaml"
    path.write_text(yaml.safe_dump(cfg))
    assert load_identity_policy(path)["identity_relink_enabled"] is False


def test_invalid_relink_policy_rejected(tmp_path, policy):
    bad = {**policy, "colour_sep_low": 0.5, "colour_sep_high": 0.4}
    path = tmp_path / "relink.yaml"
    path.write_text(yaml.safe_dump(bad))
    with pytest.raises(ValueError):
        load_relink_policy(path)


def test_collision_swap_is_undone_by_colour_and_motion(policy):
    # Red top (entity 0) left, blue top (entity 1) right. After a collision at frame
    # 30 the tracker swapped the labels: entity 0 now follows the blue top.
    o = [obs(f, 200 + f, 300, 0, 1) for f in range(30)] + [obs(f, 900 - f, 300, 1, 2) for f in range(30)]
    o += [obs(f, 880, 300, 0, 3) for f in range(30, 60)] + [obs(f, 230, 300, 1, 4) for f in range(30, 60)]
    app = colours(o, lambda x: RED if x["box"][0] < 600 else BLUE)
    physical = make_round(o, unknown_since={0: 30, 1: 30})
    summary = relink_round(physical, app, FPS, SIZE, policy)
    assert summary is not None
    assert track_of(physical, 45, 230) == OFFSET  # red top back on its launch identity
    assert track_of(physical, 45, 880) == OFFSET + 1
    assert physical.record["identity_unknown_since"] == {}
    assert all(o["identity_valid"] for o in physical.record["observations"])
    assert summary["colour_trust"] == 1.0


def test_long_loss_recovered_by_colour_not_position(policy):
    # The red top is unseen for 5 s and reappears on the far side; the tracker
    # attached it to the blue top's entity. Colour must win over the stale position.
    o = [obs(f, 200, 300, 0, 1) for f in range(30)] + [obs(f, 1000, 300, 1, 2) for f in range(60)]
    o += [obs(f, 1000, 500, 0, 5) for f in range(180, 210)]  # red, tracker says entity 0? swap below
    o += [obs(f, 700, 300, 1, 6) for f in range(180, 210)]   # blue
    for x in o:
        if x["frame"] >= 180:
            x["entity_id"] = 1 - x["entity_id"]  # tracker confused both after the loss
    reds = {(f, tuple(box(1000, 500))) for f in range(180, 210)}
    start_red = {(f, tuple(box(200, 300))) for f in range(30)}
    app = colours(o, lambda x: RED if (x["frame"], tuple(x["box"])) in start_red | reds else BLUE)
    physical = make_round(o, unknown_since={0: 180, 1: 180},
                          reacquisitions=[{"frame": 180, "entity_id": 0}])
    relink_round(physical, app, FPS, SIZE, policy)
    assert track_of(physical, 190, 1000) == OFFSET       # red
    assert track_of(physical, 190, 700) == OFFSET + 1    # blue


def test_same_colour_tops_follow_the_trajectory(policy):
    # Identical colours: trust 0, so motion alone keeps each top on its own path.
    o = [obs(f, 200 + 2 * f, 300, 0, 1) for f in range(30)] + [obs(f, 1000 - 2 * f, 400, 1, 2) for f in range(30)]
    # After a short loss the tracker swapped the labels on two continuing paths.
    o += [obs(f, 200 + 2 * f, 300, 1, 3) for f in range(40, 70)]
    o += [obs(f, 1000 - 2 * f, 400, 0, 4) for f in range(40, 70)]
    app = colours(o, lambda x: GREY)
    physical = make_round(o, unknown_since={0: 40, 1: 40})
    summary = relink_round(physical, app, FPS, SIZE, policy)
    assert summary["colour_trust"] == 0.0
    assert track_of(physical, 50, 300) == OFFSET
    assert track_of(physical, 50, 900) == OFFSET + 1
    methods = {p["decision"] for p in summary["pieces"] if p["origin"] == "tracked" and p["start_frame"] >= 40}
    assert methods <= {"trajectory", "forced"}


def test_unassigned_boxes_absorbed_or_dropped(policy):
    # The red top is lost at frame 30; its continuation only exists as boxes the
    # tracker left unassigned. A one-frame green box in a corner is a stray.
    o = [obs(f, 300 + f, 300, 0, 1) for f in range(30)] + [obs(f, 1000, 400, 1, 2) for f in range(80)]
    cont = [{"frame": f, "box": box(335 + f - 40, 305), "score": 0.6, "native_id": 99,
             "reason": "unassigned_two_target_capacity_or_gate", "adjudication_eligible": True}
            for f in range(40, 60)]
    stray = [{"frame": 45, "box": box(60, 650), "score": 0.4, "native_id": 77,
              "reason": "unassigned_two_target_capacity_or_gate", "adjudication_eligible": True}]
    app = colours(o, lambda x: RED if x.get("entity_id", 0) == 0 else BLUE, extra=cont)
    app[(45, tuple(box(60, 650)))] = np.array(GREEN)
    physical = make_round(o, unknown_since={0: 30}, unassigned=[*cont, *stray])
    relink_round(physical, app, FPS, SIZE, policy)
    assert track_of(physical, 50, 345) == OFFSET
    left = physical.record["unassigned"]
    assert [u["native_id"] for u in left] == [77]
    assert left[0]["adjudication_eligible"] is False


def test_unpaired_segment_untouched(policy):
    physical = make_round([obs(0, 100, 100, 0, 1)])
    physical.record["segment_status"] = "pair_not_confirmed"
    assert relink_round(physical, {}, FPS, SIZE, policy) is None


def test_bhattacharyya_bounds():
    a = np.array(RED) / sum(RED)
    assert bhattacharyya(a, a) == pytest.approx(0.0, abs=1e-6)
    assert bhattacharyya(np.array([1.0, 0, 0, 0]), np.array([0, 0, 0, 1.0])) == pytest.approx(1.0)


def test_border_truncated_stray_is_dropped(policy):
    # A box cut by the frame border far from both tops (a hand at the edge) is a stray.
    o = [obs(f, 400 + f, 300, 0, 1) for f in range(60)] + [obs(f, 900, 400, 1, 2) for f in range(60)]
    edge = [{"frame": f, "box": [0.0, 300.0, 18.0, 360.0], "score": 0.5, "native_id": 55,
             "reason": "border_truncated_object_unverified", "adjudication_eligible": True}
            for f in range(10, 20)]
    app = colours(o, lambda x: RED if x["entity_id"] == 0 else BLUE)
    for u in edge:
        app[(u["frame"], tuple(u["box"]))] = np.array(GREEN)
    physical = make_round(o, unassigned=edge)
    relink_round(physical, app, FPS, SIZE, policy)
    assert all(u["adjudication_eligible"] is False for u in physical.record["unassigned"])
    assert track_of(physical, 15, 415) == OFFSET


def test_break_on_missing_frame_still_splits_and_keeps_launch_trusted(policy):
    # Entity 1 has no observation on frame 30 (jumps 29 -> 32); break at 30 must still
    # split 0..29 from 32..59 so the pre-break piece stays launch_trusted.
    o = [obs(f, 200, 300, 0, 1) for f in range(60)]
    o += [obs(f, 900, 300, 1, 2) for f in range(30)]
    o += [obs(f, 900, 300, 1, 3) for f in range(32, 60)]
    app = colours(o, lambda x: RED if x["box"][0] < 600 else BLUE)
    physical = make_round(o, unknown_since={0: 30, 1: 30})
    summary = relink_round(physical, app, FPS, SIZE, policy)
    trusted = [p for p in summary["pieces"] if p["decision"] == "launch_trusted"]
    assert {(p["from_track"], p["end_frame"]) for p in trusted} == {(OFFSET, 29), (OFFSET + 1, 29)}


def test_relink_splits_at_subsequent_merge_episodes_and_undoes_collision_swap(policy):
    # First unresolved merge at frame 30 (no swap), second merge at frames 60..64
    # recorded in identity_merge_episodes across which the tracker swapped labels.
    o = [obs(f, 200, 300, 0, 1) for f in range(60)] + [obs(f, 900, 300, 1, 2) for f in range(60)]
    # Frames 60..63: merged/overlapping; frames 64..100: swapped (entity 0 on BLUE, 1 on RED).
    o += [obs(f, 550, 300, 0, 1) for f in range(60, 64)]
    o += [obs(f, 900, 300, 0, 3) for f in range(64, 100)]
    o += [obs(f, 200, 300, 1, 4) for f in range(64, 100)]
    app = colours(o, lambda x: RED if x["box"][0] < 500 else (BLUE if x["box"][0] > 700 else GREY))
    physical = make_round(o, unknown_since={0: 30, 1: 30})
    physical.record["identity_merge_episodes"] = [
        {"merge_frame": 30, "split_frame": 35, "decision": "unknown"},
        {"merge_frame": 60, "split_frame": 64, "decision": "unknown"},
    ]
    relink_round(physical, app, FPS, SIZE, policy)
    assert track_of(physical, 80, 200) == OFFSET
    assert track_of(physical, 80, 900) == OFFSET + 1


def test_relink_profile_normalizes_median_and_survives_noisy_launch_frames(policy):
    # First 12 frames of entity 1 (airborne under launcher) have sparse/noisy colours,
    # while frames 12..199 show its true BLUE in-arena appearance. After a collision + gap,
    # the tops emerge on swapped sides (so motion favours the wrong pairing, while true
    # colour must undo the swap).
    o = [obs(f, 200, 300, 0, 1) for f in range(200)] + [obs(f, 900, 300, 1, 2) for f in range(200)]
    # After a 1s gap (frames 230..290), RED emerged at x=900 and BLUE emerged at x=200.
    o += [obs(f, 200, 300, 0, 3) for f in range(230, 290)]  # BLUE at x=200 (mislabeled entity 0)
    o += [obs(f, 900, 300, 1, 4) for f in range(230, 290)]  # RED at x=900 (mislabeled entity 1)
    red_vec = np.array([0.85, 0.05, 0.05, 0.05] + [0.0] * 12)
    blue_vec = np.array([0.05, 0.05, 0.05, 0.85] + [0.0] * 12)
    app = {}
    for x in o:
        key = (x["frame"], tuple(x["box"]))
        if x["frame"] < 12 and x["entity_id"] == 1:
            # Noisy/shifting airborne launcher crop (like B falling out of launcher).
            vec = [0.0] * 16
            vec[4 + (x["frame"] % 11)] = 0.7
            vec[15] = 0.3
            app[key] = np.array(vec)
        elif x["frame"] < 200:
            app[key] = red_vec if x["entity_id"] == 0 else blue_vec
        else:
            # Post-break: RED is at x=900 (entity 1), BLUE is at x=200 (entity 0).
            app[key] = red_vec if x["box"][0] > 500 else blue_vec
    physical = make_round(o, unknown_since={0: 200, 1: 200})
    relink_round(physical, app, FPS, SIZE, policy)
    assert track_of(physical, 260, 900) == OFFSET       # RED back on OFFSET
    assert track_of(physical, 260, 200) == OFFSET + 1   # BLUE back on OFFSET + 1


def test_tracker_slide_through_merged_box_inside_merge_episode_is_split(policy):
    # Red top (entity 0) at x=300, blue top (entity 1) at x=360, both untrusted after an
    # earlier break. Inside a merge episode (frames 60..100) the detector briefly sees one
    # merged box (frames 64..70, only entity 1 observed); entity 1 slides through it from
    # the blue top onto the red one, and entity 0 reappears on the blue top. The pieces
    # must split at the paired/solo transitions so frames 60..63 keep their identities.
    o = [obs(f, 300, 300, 0, 1) for f in range(64)] + [obs(f, 360, 300, 1, 2) for f in range(64)]
    o += [obs(f, 330, 300, 1, 2) for f in range(64, 71)]
    o += [obs(f, 300, 300, 1, 2) for f in range(71, 101)]
    o += [obs(f, 360, 300, 0, 3) for f in range(71, 101)]
    app = colours(o, lambda x: RED if x["box"][0] < 300 else (BLUE if x["box"][0] > 320 else GREY))
    physical = make_round(o, unknown_since={0: 30, 1: 30})
    physical.record["identity_merge_episodes"] = [
        {"merge_frame": 60, "split_frame": 100, "decision": "unknown"},
    ]
    relink_round(physical, app, FPS, SIZE, policy)
    assert track_of(physical, 62, 300) == OFFSET
    assert track_of(physical, 62, 360) == OFFSET + 1
    assert track_of(physical, 85, 300) == OFFSET
    assert track_of(physical, 85, 360) == OFFSET + 1


def test_merged_solo_box_does_not_hijack_post_split_trajectory(policy):
    # Exact head-on collision bounce geometry (as on 20261114_222025 f1274..1295):
    # entity 0 (upper) moves DOWN toward the collision; entity 1 (lower) moves UP;
    # during f=30..37 only one merged box exists (drifting from the impact point
    # down-left onto entity 1's rebound). At f=38 they separate: entity 0 rebounds
    # upper-right (near its pre-merge y), entity 1 rebounds lower-left. A merged
    # solo box must NOT overwrite entity 0's motion anchor and lock a swap.
    o = [obs(f, 500, 180 + 4 * f, 0, 1) for f in range(30)]      # ends at y=296, vy=+4
    o += [obs(f, 500, 420 - 2 * f, 1, 2) for f in range(30)]     # ends at y=362, vy=-2
    # Merged solo box starts at y=304 (right on entity 0's downward path), drifts to y=339
    o += [obs(f, 500 - 2 * (f - 30), 304 + 5 * (f - 30), 1, 2) for f in range(30, 38)]
    # Post-split: entity 0 rebounds upper-right (520, 290); entity 1 rebounds lower-left (480, 345)
    o += [obs(f, 520 + (f - 38), 290, 0, 3) for f in range(38, 60)]
    o += [obs(f, 480 - (f - 38), 345, 1, 4) for f in range(38, 60)]
    app = colours(o, lambda x: GREY)
    physical = make_round(o, unknown_since={0: 30, 1: 30})
    physical.record["identity_merge_episodes"] = [
        {"merge_frame": 30, "split_frame": 38, "decision": "unknown"},
    ]
    relink_round(physical, app, FPS, SIZE, policy)
    assert track_of(physical, 45, 527) == OFFSET
    assert track_of(physical, 45, 473) == OFFSET + 1


def test_old_relink_config_without_local_keys_still_loads(tmp_path):
    cfg = yaml.safe_load((ROOT / "config/identity_relink.yaml").read_text())
    for k in (
        "local_colour_weight",
        "local_size_weight",
        "local_size_max_gap_s",
        "local_size_max_dist_ratio",
    ):
        cfg.pop(k, None)
    path = tmp_path / "relink.yaml"
    path.write_text(yaml.safe_dump(cfg))
    loaded = load_relink_policy(path)
    assert loaded["local_colour_weight"] > 0
    assert loaded["local_size_weight"] > 0
    assert loaded["local_size_max_gap_s"] > 0
    assert loaded["local_size_max_dist_ratio"] > 0


def test_relink_splits_unflagged_single_frame_teleport_swap(policy):
    # Mirrors 20261119_235318 f1025 -> f1026 at 120fps: entity 1 (RED) is lost for 20
    # frames (no unknown_since recorded on entity 0!), then entity 0 (BLUE) teleports
    # 210px in 1 frame onto RED under a new native_id while BLUE continues as entity 1
    # 3 frames later. E11 must NOT mark entity 0 launch_trusted across the teleport.
    fps120 = 120.0
    o = [obs(f, 530, 460, 0, 34) for f in range(30)]  # BLUE (entity 0) in center
    o += [obs(f, 900, 400, 1, 33) for f in range(10)]  # RED (entity 1) on right
    # f=30: entity 0 teleports 210px onto RED at (655, 286) under native 30 (no break logged!)
    o += [obs(f, 655 - (f - 30) * 5, 286, 0, 30) for f in range(30, 60)]
    # f=33: entity 1 picks up BLUE at (535, 455) under native 35
    o += [obs(f, 535, 455 - (f - 33) * 2, 1, 35) for f in range(33, 60)]
    app = {}
    for x in o:
        key = (x["frame"], tuple(x["box"]))
        cy = (x["box"][1] + x["box"][3]) / 2
        # Upper track (y < 360) is RED (launched as entity 1), lower track is BLUE (entity 0)
        if x["frame"] < 30:
            app[key] = np.array(BLUE if x["entity_id"] == 0 else RED)
        else:
            app[key] = np.array(RED if cy < 360 else BLUE)
    physical = make_round(o, unknown_since={1: 33})  # Note: entity 0 has NO unknown_since!
    summary = relink_round(physical, app, fps120, SIZE, policy)
    assert summary is not None
    # After f=30, BLUE (lower, y~420) must be back on OFFSET (entity 0),
    # and RED (upper, y=286) must be back on OFFSET+1 (entity 1)!
    assert track_of(physical, 50, 535) == OFFSET
    assert track_of(physical, 50, 555) == OFFSET + 1


def test_relink_never_drops_tracked_piece_after_large_recovery_jump(policy):
    # Mirrors 20261119_235318 f593 -> f594: entity 0 (RED) briefly chased a stray hand
    # (GREEN) to y=50, then jumped 535px back onto the real RED top at y=600 while
    # entity 1 (BLUE) ran continuously. Motion (4.0) + local colour against the stray
    # hand (~1.8) + noisy launch colour (~0.8) exceeds 6.0; E11 must still keep the
    # tracked piece on entity 0 rather than dropping it.
    fps120 = 120.0
    o = [obs(f, 800, 200, 0, 5) for f in range(20)]          # RED launch
    o += [obs(f, 300, 300, 1, 3) for f in range(100)]        # BLUE continuous
    o += [obs(f, 800, 50, 0, 14) for f in range(25, 35)]     # stray hand (GREEN)
    o += [obs(f, 350, 620, 0, 5) for f in range(35, 100)]    # real RED returns (535px jump!)
    app = {}
    for x in o:
        key = (x["frame"], tuple(x["box"]))
        if x["entity_id"] == 1:
            app[key] = np.array(BLUE)
        elif 25 <= x["frame"] < 35:
            app[key] = np.array(GREEN)
        elif x["frame"] < 20:
            app[key] = np.array(RED)
        else:
            # Slightly shifted lighting on arena floor (still clearly RED vs BLUE,
            # but non-zero Bhattacharyya distance to launch profile + huge distance to GREEN)
            app[key] = np.array([0.45, 0.35, 0.05, 0.15])
    physical = make_round(o, unknown_since={0: 25})
    summary = relink_round(physical, app, fps120, SIZE, policy)
    assert summary is not None
    assert track_of(physical, 70, 350) == OFFSET
    assert track_of(physical, 70, 300) == OFFSET + 1


def test_local_pre_collision_appearance_resolves_swap_when_launch_profile_drifted(policy):
    # Launch frames (0..19) were noisy/drifted (both look GREY under launchers, so launch
    # colour_trust == 0). Once on the dark arena floor (frames 20..59) entity 0 is clearly
    # RED and entity 1 is clearly BLUE. After a head-on collision at frames 60..63 where
    # straight-line coasting strongly favours crossing/swapping, local pre-collision
    # appearance must undo the swap.
    o = [obs(f, 261 + 4 * f, 300, 0, 1) for f in range(60)]   # ends at x=497, vx=+4 -> pred 509
    o += [obs(f, 739 - 4 * f, 300, 1, 2) for f in range(60)]  # ends at x=503, vx=-4 -> pred 491
    # Post-collision (64..90): RED rebounds left to x=485 (tracker swapped to entity 1),
    # BLUE rebounds right to x=515 (tracker swapped to entity 0). Straight-line motion
    # favours entity 0 -> 515 (dist 6) and entity 1 -> 485 (dist 6) — a swap!
    o += [obs(f, 515 + 2 * (f - 64), 300, 0, 3) for f in range(64, 90)]
    o += [obs(f, 485 - 2 * (f - 64), 300, 1, 4) for f in range(64, 90)]
    app = {}
    for x in o:
        key = (x["frame"], tuple(x["box"]))
        if x["frame"] < 20:
            app[key] = np.array(GREY)
        elif x["frame"] < 60:
            app[key] = np.array(RED if x["entity_id"] == 0 else BLUE)
        else:
            # Post-collision: left (centre < 500) is RED, right (centre > 500) is BLUE.
            app[key] = np.array(RED if (x["box"][0] + x["box"][2]) / 2 < 500 else BLUE)
    physical = make_round(o, unknown_since={0: 20, 1: 20})
    physical.record["identity_merge_episodes"] = [
        {"merge_frame": 60, "split_frame": 64, "decision": "unknown"},
    ]
    summary = relink_round(physical, app, FPS, SIZE, policy)
    assert summary["colour_trust"] == 0.0
    assert track_of(physical, 74, 465) == OFFSET       # RED stays OFFSET
    assert track_of(physical, 74, 535) == OFFSET + 1   # BLUE stays OFFSET + 1


def _sized_obs(frame, x, y, w, h, entity, native):
    return {
        "frame": frame,
        "box": [float(x - w / 2), float(y - h / 2), float(x + w / 2), float(y + h / 2)],
        "score": 0.9,
        "entity_id": entity,
        "native_id": native,
        "identity_valid": True,
    }


def test_local_box_size_continuity_resolves_collision_between_similar_colour_tops(policy):
    # Identical colour (GREY) tops with distinct physical box scales (narrow 80x80 vs
    # wide 150x105) collide head-on at x=500 and rebound apart; straight-line motion
    # favours crossing (swap), while local pre-collision scale matches the bounce.
    o = [_sized_obs(f, 380 + 4 * f, 300, 80, 80, 0, 1) for f in range(30)]
    o += [_sized_obs(f, 620 - 4 * f, 300, 150, 105, 1, 2) for f in range(30)]
    # Post-collision (34..60): narrow rebounds left (490 -> 334), wide rebounds right
    # (510 -> 666), tracker swapped labels. Motion coast predicts entity 0 right (>500)
    # and entity 1 left (<500).
    o += [_sized_obs(f, 510 + 6 * (f - 34), 300, 150, 105, 0, 3) for f in range(34, 60)]
    o += [_sized_obs(f, 490 - 6 * (f - 34), 300, 80, 80, 1, 4) for f in range(34, 60)]
    app = colours(o, lambda x: GREY)
    # Without local_size, motion alone causes a swap.
    no_size = make_round([dict(x) for x in o], unknown_since={0: 30, 1: 30})
    no_size.record["identity_merge_episodes"] = [
        {"merge_frame": 30, "split_frame": 34, "decision": "unknown"},
    ]
    relink_round(no_size, app, FPS, SIZE, {**policy, "local_size_weight": 0.0})
    assert track_of(no_size, 44, 430) == OFFSET + 1

    # With local_size enabled, narrow top stays OFFSET and wide top stays OFFSET + 1.
    physical = make_round(o, unknown_since={0: 30, 1: 30})
    physical.record["identity_merge_episodes"] = [
        {"merge_frame": 30, "split_frame": 34, "decision": "unknown"},
    ]
    relink_round(physical, app, FPS, SIZE, policy)
    assert track_of(physical, 44, 430) == OFFSET       # narrow top stays OFFSET
    assert track_of(physical, 44, 570) == OFFSET + 1   # wide top stays OFFSET + 1


def test_overlapping_split_frames_do_not_corrupt_local_pre_collision_template(policy):
    # Launch (0..14) is GREY; arena pre-collision (15..39) is clean RED (80x80) vs BLUE (140x100).
    # Frames 40..44 inside merge episode have TWO overlapping boxes with contaminated GREY
    # appearance and identical 120x120 boxes whose positions favour a swap. Frames 45..70
    # separate cleanly with swapped tracker labels. The overlapping piece must NOT overwrite
    # clean_history, so frames 45..70 still compare against the clean f=15..39 templates.
    o = [_sized_obs(f, 340 + 4 * f, 300, 80, 80, 0, 1) for f in range(40)]
    o += [_sized_obs(f, 660 - 4 * f, 300, 140, 100, 1, 2) for f in range(40)]
    # Overlapping frames 40..44: boxes overlap (120x120 centred at 505 and 495) and lean
    # toward the swapped post-split exits so motion favours the swap.
    o += [_sized_obs(f, 505, 300, 120, 120, 0, 1) for f in range(40, 45)]
    o += [_sized_obs(f, 495, 300, 120, 120, 1, 2) for f in range(40, 45)]
    # Clean post-split 45..70: RED rebounds left (460), BLUE rebounds right (540), tracker swapped.
    o += [_sized_obs(f, 540 + 2 * (f - 45), 300, 140, 100, 0, 3) for f in range(45, 70)]
    o += [_sized_obs(f, 460 - 2 * (f - 45), 300, 80, 80, 1, 4) for f in range(45, 70)]
    app = {}
    for x in o:
        key = (x["frame"], tuple(x["box"]))
        if x["frame"] < 15 or 40 <= x["frame"] < 45:
            app[key] = np.array(GREY)
        elif x["frame"] < 40:
            app[key] = np.array(RED if x["entity_id"] == 0 else BLUE)
        else:
            app[key] = np.array(RED if (x["box"][0] + x["box"][2]) / 2 < 500 else BLUE)
    physical = make_round(o, unknown_since={0: 15, 1: 15})
    physical.record["identity_merge_episodes"] = [
        {"merge_frame": 40, "split_frame": 45, "decision": "unknown"},
    ]
    relink_round(physical, app, FPS, SIZE, policy)
    assert track_of(physical, 55, 440) == OFFSET       # RED stays OFFSET
    assert track_of(physical, 55, 560) == OFFSET + 1   # BLUE stays OFFSET + 1


def test_local_box_size_disabled_across_long_gap(policy):
    # Across a 2 s gap (> local_size_max_gap_s), perspective scale changes must NOT
    # override clear trajectory continuity for same-colour tops.
    o = [_sized_obs(f, 200, 300, 80, 80, 0, 1) for f in range(30)]
    o += [_sized_obs(f, 900, 300, 150, 105, 1, 2) for f in range(30)]
    # After 60 frames (2.0 s at 30 fps), both boxes changed perspective scale (swapped sizes)
    # while staying near their original positions.
    o += [_sized_obs(f, 220, 300, 150, 105, 1, 3) for f in range(90, 120)]
    o += [_sized_obs(f, 880, 300, 80, 80, 0, 4) for f in range(90, 120)]
    app = colours(o, lambda x: GREY)
    physical = make_round(o, unknown_since={0: 30, 1: 30})
    relink_round(physical, app, FPS, SIZE, policy)
    assert track_of(physical, 100, 220) == OFFSET
    assert track_of(physical, 100, 880) == OFFSET + 1
