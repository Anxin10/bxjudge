"""E1c: an observed launcher release clocks the round start (setup is not battle)."""

import pytest

from bxjudge.identity import load_identity_policy
from bxjudge.launch_phase import resolve_launch_frame, trim_rounds_to_release


def test_e1c_disabled_by_default():
    assert load_identity_policy()["release_clock_trim_enabled"] is False


def test_e1c_flag_must_be_boolean(tmp_path):
    base = load_identity_policy()
    path = tmp_path / "identity.yaml"
    path.write_text(
        "\n".join(f"{k}: {str(v).lower() if isinstance(v, bool) else v}"
                  for k, v in {**base, "release_clock_trim_enabled": 1}.items())
    )
    with pytest.raises(ValueError):
        load_identity_policy(path)


def test_round_starts_at_earliest_release_minus_pre_frames():
    # Setup beys seen from frame 100; releases observed at 900 and 905.
    assert trim_rounds_to_release([(100, 3000)], {7: 905, 9: 900}, 60) == [(840, 3000)]


def test_round_without_release_is_unchanged():
    assert trim_rounds_to_release([(100, 3000)], {}, 60) == [(100, 3000)]


def test_release_outside_round_is_ignored():
    rounds = [(100, 1000), (2000, 3000)]
    assert trim_rounds_to_release(rounds, {4: 1500}, 60) == [(100, 1000), (2000, 3000)]


def test_trim_never_moves_start_backwards():
    # A release right after the start (within pre_frames) keeps the original start.
    assert trim_rounds_to_release([(100, 3000)], {1: 130}, 60) == [(100, 3000)]


def test_each_round_uses_only_its_own_releases():
    rounds = [(0, 1000), (1500, 4000)]
    releases = {1: 500, 2: 3000, 3: 3100}
    assert trim_rounds_to_release(rounds, releases, 60) == [(440, 1000), (2940, 4000)]


def test_trim_keeps_round_non_empty():
    with pytest.raises(ValueError):
        trim_rounds_to_release([(100, 3000)], {1: 900}, -1)


def test_resolve_launch_frame_prefers_release_then_battle_start_then_start():
    # Earliest observed release across strict phase_releases and two-bey round_releases
    assert (
        resolve_launch_frame(
            0,
            2500,
            phase_releases={1: 449},
            round_releases={74: {"frame": 445}},
            battle_start=460,
        )
        == 445
    )
    # Falls back to two-bey round_releases when strict phase_releases missed (221935 R1)
    assert (
        resolve_launch_frame(
            0,
            2500,
            phase_releases={},
            round_releases={74: {"frame": 420}},
            battle_start=432,
        )
        == 420
    )
    # Falls back to battle_start when neither release source observed release
    assert (
        resolve_launch_frame(
            0,
            2500,
            phase_releases={},
            round_releases={},
            battle_start=432,
        )
        == 432
    )
    # Ignores releases outside [start, end] and falls back to start when nothing fits
    assert (
        resolve_launch_frame(
            97,
            98,
            phase_releases={1: 449},
            round_releases={},
            battle_start=None,
        )
        == 97
    )
    # Never places launch after the finish frame (max_frame)
    assert (
        resolve_launch_frame(
            0,
            2500,
            phase_releases={},
            round_releases={},
            battle_start=600,
            max_frame=500,
        )
        == 0
    )
