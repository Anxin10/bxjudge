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
