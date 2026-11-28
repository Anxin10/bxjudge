"""E12: geometry window from the frame both tops are inside the battle area."""

from pathlib import Path

import pytest
import yaml

from bxjudge.identity import load_identity_policy
from bxjudge.launch_phase import battle_start_from_tracks
from bxjudge.types import Detection, Track

ROOT = Path(__file__).resolve().parents[1]


def track(tid, frames_inside, frames_outside=()):
    dets = [Detection(f, "bey", (0, 0, 1, 1), 0.9) for f in frames_outside]
    dets += [Detection(f, "bey", (10, 10, 11, 11), 0.9) for f in frames_inside]
    return Track(tid, "bey", sorted(dets, key=lambda d: d.frame))


def inside(d):
    return d.box[0] >= 10


def test_switch_off_by_default_and_optional(tmp_path):
    assert load_identity_policy(ROOT / "config/identity.yaml")["geometry_window_from_battle_start_enabled"] is False
    cfg = yaml.safe_load((ROOT / "config/identity.yaml").read_text())
    cfg.pop("geometry_window_from_battle_start_enabled")
    path = tmp_path / "identity.yaml"
    path.write_text(yaml.safe_dump(cfg))
    assert load_identity_policy(path)["geometry_window_from_battle_start_enabled"] is False


def test_battle_starts_when_the_second_top_arrives():
    a = track(1, range(120, 400), frames_outside=range(100, 120))  # in launcher until 120
    b = track(2, range(150, 400), frames_outside=range(100, 150))
    assert battle_start_from_tracks([a, b], inside, 100, 400) == 150


def test_one_top_never_inside_keeps_the_whole_round():
    a = track(1, range(120, 400))
    b = track(2, [], frames_outside=range(100, 400))
    assert battle_start_from_tracks([a, b], inside, 100, 400) is None


def test_only_frames_inside_the_round_count():
    a = track(1, range(50, 400))  # arrived in an earlier round
    b = track(2, range(130, 400))
    assert battle_start_from_tracks([a, b], inside, 100, 400) == 130


def test_needs_exactly_two_tops():
    assert battle_start_from_tracks([track(1, range(120, 200))], inside, 100, 400) is None


def test_invalid_span():
    with pytest.raises(ValueError):
        battle_start_from_tracks([], inside, 10, 5)


def test_landing_fallback_needs_a_continuous_run_inside(monkeypatch):
    import bxjudge.launch_check as lc
    monkeypatch.setattr(lc, "zone_of", lambda point, c: "battle_area" if point[0] >= 10 else "outside")
    # inside 100-102, out at 103, then inside again from 104 for good
    t = track(1, [100, 101, 102, *range(104, 120)], frames_outside=[103])
    assert lc.inside_run_end(t, None, 5) == 108
    assert lc.inside_run_end(t, None, 50) is None
    gap = track(2, [100, 101, 103, 104, 105])  # a missed frame restarts the run
    assert lc.inside_run_end(gap, None, 3) == 105
