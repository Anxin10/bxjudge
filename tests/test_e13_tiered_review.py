"""E13 tiered review: advisory notes and the physical-time gap rule."""

from pathlib import Path

import pytest
import yaml

from bxjudge.identity import load_identity_policy
from bxjudge.review_policy import is_advisory, load_review_policy, longest_gap_frames

ROOT = Path(__file__).resolve().parents[1]


def test_off_by_default_and_policy_valid():
    assert load_identity_policy(ROOT / "config/identity.yaml")["tiered_review_enabled"] is False
    policy = load_review_policy(ROOT / "config/review_policy.yaml")
    assert policy["track_gap_penalty_min_s"] > 0


def test_material_notes_are_never_advisory():
    advisory = load_review_policy(ROOT / "config/review_policy.yaml")["advisory_notes"]
    for note in ("exit_returned", "exit_returned@X", "id_swap_risk", "calibration_low_score",
                 "calibration_geometry_missing", "finish_unknown", "B_stop_reversed"):
        assert not is_advisory(note, advisory), note


def test_advisory_suffixes_and_prefixes():
    advisory = ["launch_timing_unknown", "identity_relink_"]
    assert is_advisory("launch_timing_unknown", advisory)
    assert is_advisory("launch_timing_unknown@X", advisory)
    assert is_advisory("identity_relink_forced:3", advisory)
    assert not is_advisory("launch_timing_unknown_extra", advisory)
    assert not is_advisory("identity_relinked", advisory)


def test_longest_gap_counts_missing_frames_up_to_the_result():
    assert longest_gap_frames([1, 2, 3, 10, 11, 40], until=20) == 6
    assert longest_gap_frames([1, 2, 3], until=None) == 0
    assert longest_gap_frames([], until=5) == 0


def test_invalid_policy(tmp_path):
    path = tmp_path / "p.yaml"
    path.write_text(yaml.safe_dump({"advisory_notes": [], "track_gap_penalty_min_s": 0.5}))
    with pytest.raises(ValueError):
        load_review_policy(path)
