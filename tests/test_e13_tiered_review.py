"""E13 tiered review: advisory notes and the physical-time gap rule."""

from pathlib import Path

import pytest
import yaml

from bxjudge.identity import load_identity_policy
from bxjudge.review_policy import (
    brief_track_gap_sides,
    has_blocking_unknown,
    is_advisory,
    is_e13_waived_note,
    load_review_policy,
    longest_gap_frames,
    track_gap_confidence_factor,
)

ROOT = Path(__file__).resolve().parents[1]


def test_off_by_default_and_policy_valid():
    assert load_identity_policy(ROOT / "config/identity.yaml")["tiered_review_enabled"] is False
    policy = load_review_policy(ROOT / "config/review_policy.yaml")
    assert policy["track_gap_penalty_min_s"] > 0
    assert policy["track_gap_penalty_full_s"] > policy["track_gap_penalty_min_s"]


def test_material_notes_are_never_advisory():
    advisory = load_review_policy(ROOT / "config/review_policy.yaml")["advisory_notes"]
    for note in (
        "id_swap_risk",
        "calibration_low_score",
        "calibration_geometry_missing",
        "finish_unknown",
        "B_stop_reversed",
        "X_stop_reversed",
    ):
        assert not is_advisory(note, advisory), note


def test_exit_returned_revival_is_advisory_in_e13():
    advisory = load_review_policy(ROOT / "config/review_policy.yaml")["advisory_notes"]
    assert is_advisory("exit_returned", advisory)
    assert is_advisory("exit_returned@B", advisory)
    assert is_advisory("exit_returned@X", advisory)


def test_launch_release_unobserved_is_advisory_in_e13():
    advisory = load_review_policy(ROOT / "config/review_policy.yaml")["advisory_notes"]
    assert is_advisory("launch_release_unobserved", advisory)
    assert is_advisory("launch_release_unobserved@1", advisory)
    assert is_advisory("launch_release_unobserved@12", advisory)


def test_id_swap_risk_waived_only_when_e11_relinked():
    policy = load_review_policy(ROOT / "config/review_policy.yaml")
    assert not is_e13_waived_note("id_swap_risk", policy, relinked=False)
    assert is_e13_waived_note("id_swap_risk", policy, relinked=True)
    assert is_e13_waived_note("exit_returned@B", policy, relinked=False)
    assert not is_e13_waived_note("X_stop_reversed", policy, relinked=True)


def test_brief_track_evidence_gap_waived_only_within_min_s():
    policy = {
        "advisory_notes": ["identity_relinked"],
        "track_gap_penalty_min_s": 0.5,
        "track_gap_penalty_full_s": 2.0,
    }
    # At 120 FPS: X has a 22-frame (0.18s <= 0.5s) blink; B has a 75-frame (0.625s > 0.5s) gap;
    # empty/single-frame tracks are never waived.
    frames_by_side = {
        "X": list(range(100, 150)) + list(range(173, 300)),
        "B": list(range(100, 150)) + list(range(226, 300)),
    }
    waived = brief_track_gap_sides(frames_by_side, until=280, fps=120.0, policy=policy)
    assert waived == {"X"}
    assert is_e13_waived_note("track_evidence_gap@X", policy, waived_gap_sides=waived)
    assert not is_e13_waived_note("track_evidence_gap@B", policy, waived_gap_sides=waived)
    assert not is_e13_waived_note("track_evidence_gap@X", policy, waived_gap_sides=())
    assert brief_track_gap_sides({"X": [100]}, until=200, fps=120.0, policy=policy) == set()


def test_graduated_track_gap_confidence_factor():
    policy = {
        "advisory_notes": ["identity_relinked"],
        "track_gap_penalty_min_s": 0.5,
        "track_gap_penalty_full_s": 2.0,
    }
    assert track_gap_confidence_factor(0.2, policy, 0.5) == pytest.approx(1.0)
    assert track_gap_confidence_factor(0.5, policy, 0.5) == pytest.approx(1.0)
    # 0.61s brief rim occlusion gets a gentle deduction, not the full 0.5x cliff
    mid = track_gap_confidence_factor(0.61, policy, 0.5)
    assert 0.90 < mid < 0.99
    assert track_gap_confidence_factor(1.25, policy, 0.5) == pytest.approx(0.75)
    assert track_gap_confidence_factor(2.0, policy, 0.5) == pytest.approx(0.5)
    assert track_gap_confidence_factor(3.5, policy, 0.5) == pytest.approx(0.5)


def test_policy_defaults_full_s_when_omitted_and_rejects_invalid_full_s(tmp_path):
    legacy = tmp_path / "legacy.yaml"
    legacy.write_text(
        yaml.safe_dump({"advisory_notes": ["identity_relinked"], "track_gap_penalty_min_s": 0.5})
    )
    loaded = load_review_policy(legacy)
    assert loaded["track_gap_penalty_full_s"] > 0.5

    bad = tmp_path / "bad.yaml"
    bad.write_text(
        yaml.safe_dump(
            {
                "advisory_notes": ["identity_relinked"],
                "track_gap_penalty_min_s": 0.5,
                "track_gap_penalty_full_s": 0.5,
            }
        )
    )
    with pytest.raises(ValueError):
        load_review_policy(bad)


def test_advisory_suffixes_and_prefixes():
    advisory = ["launch_timing_unknown", "identity_relink_"]
    assert is_advisory("launch_timing_unknown", advisory)
    assert is_advisory("launch_timing_unknown@X", advisory)
    assert is_advisory("identity_relink_forced:3", advisory)
    assert not is_advisory("launch_timing_unknown_extra", advisory)
    assert not is_advisory("identity_relinked", advisory)


def test_longest_gap_counts_missing_frames_up_to_the_result():
    assert longest_gap_frames([1, 2, 3, 10, 11, 40], until=20) == 6
    assert longest_gap_frames([1, 2, 3, 10, 11, 40], since=10, until=20) == 0
    assert longest_gap_frames([39, 125, 394, 418, 419, 420, 424, 425], since=418, until=425) == 3
    assert longest_gap_frames([1, 2, 3], until=None) == 0
    assert longest_gap_frames([], until=5) == 0


def test_brief_track_gap_ignores_pre_launch_setup_gap_when_since_given():
    policy = load_review_policy(ROOT / "config/review_policy.yaml")
    # Mirrors 20261119_235715 R1: 2.23s pre-launch gap f125..f394 before launch_f=418,
    # but only a 3-frame (0.025s) battle gap f420..f424 inside [418, 819].
    b_frames = list(range(39, 126)) + list(range(394, 421)) + list(range(424, 820))
    assert brief_track_gap_sides({"B": b_frames}, until=819, fps=120.22, policy=policy) == set()
    assert (
        brief_track_gap_sides(
            {"B": b_frames}, until=819, fps=120.22, policy=policy, since=418
        )
        == {"B"}
    )


def test_e13_unknown_waives_unobserved_launch_and_non_spin_finish_spin_dir():
    policy = load_review_policy(ROOT / "config/review_policy.yaml")
    touch_unk = {"X": "unknown", "B": "unknown"}
    spin_unk = {"X": "unknown", "B": "unknown"}
    # Legacy mode (review_policy=None) stays strict
    assert has_blocking_unknown(touch_unk, "maybe", spin_unk, "xtreme", review_policy=None)
    assert has_blocking_unknown({"X": "no", "B": "no"}, "no", spin_unk, "xtreme", review_policy=None)
    # E13 mode: pocket/burst finishes do not block on unobserved launch or unknown spin_dir
    for kind in ("xtreme", "over", "burst"):
        assert not has_blocking_unknown(
            touch_unk, "maybe", spin_unk, kind, review_policy=policy
        )
    # E13 mode: spin finish still flags unknown spin_dir, but passes when spin_dir is known
    assert has_blocking_unknown(touch_unk, "maybe", spin_unk, "spin", review_policy=policy)
    assert not has_blocking_unknown(
        touch_unk, "maybe", {"X": "right", "B": "right"}, "spin", review_policy=policy
    )
    # When launch_timing_unknown is NOT advisory in a custom policy, unknown launch still blocks
    strict_policy = {**policy, "advisory_notes": ["identity_relinked"]}
    assert has_blocking_unknown(
        touch_unk, "maybe", {"X": "right", "B": "right"}, "xtreme", review_policy=strict_policy
    )


def test_invalid_policy(tmp_path):
    path = tmp_path / "p.yaml"
    path.write_text(yaml.safe_dump({"advisory_notes": [], "track_gap_penalty_min_s": 0.5}))
    with pytest.raises(ValueError):
        load_review_policy(path)
