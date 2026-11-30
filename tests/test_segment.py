from dataclasses import replace

import pytest

from bxjudge.segment import filter_phantom_rounds, segment_rounds
from tests.helpers import make_track


def trk(first, last, track_id=1, cls="bey"):
    return make_track(track_id, cls, {f: (200, 180) for f in range(first, last + 1)})


def test_single_round(th):
    assert segment_rounds([trk(0, 300), trk(2, 310)], 60, th) == [(0, 310)]


def test_two_rounds(th):
    tracks = [trk(0, 300), trk(0, 290), trk(600, 900), trk(602, 880)]
    assert segment_rounds(tracks, 60, th) == [(0, 300), (600, 900)]


def test_no_tracks(th):
    assert segment_rounds([], 60, th) == []


def test_unsorted_nested_and_bridging_tracks_use_latest_active_end(th):
    tracks = [trk(602, 880), trk(200, 700), trk(0, 300), trk(20, 30)]
    original_order = tracks[:]
    assert segment_rounds(tracks, 60, th) == [(0, 880)]
    assert tracks == original_order


def test_short_track_gap_stays_in_same_round(th):
    assert segment_rounds([trk(0, 30), trk(100, 200)], 60, th) == [(0, 200)]


@pytest.mark.parametrize(
    "fps,gap_s,next_start,want",
    [
        (60, 2.0, 420, [(0, 500)]),
        (60, 2.0, 421, [(0, 300), (421, 500)]),
        (60, 2.0, 422, [(0, 300), (422, 500)]),
        (30, 2.0, 361, [(0, 300), (361, 500)]),
        (60, 3.0, 421, [(0, 500)]),
        (29.97, 0.5, 315, [(0, 500)]),
        (29.97, 0.5, 316, [(0, 300), (316, 500)]),
        # R41 ratio form: 55/25 == 2.2 exactly, although 2.2 * 25 > 55 in floats.
        (25, 2.2, 356, [(0, 300), (356, 500)]),
        (25, 2.2, 355, [(0, 500)]),
        (50, 1.1, 356, [(0, 300), (356, 500)]),
    ],
)
def test_gap_uses_inactive_frames_actual_fps_and_configured_threshold(
    th, fps, gap_s, next_start, want
):
    assert segment_rounds(
        [trk(0, 300), trk(next_start, 500)],
        fps,
        replace(th, round_gap_s=gap_s),
    ) == want


@pytest.mark.parametrize("fps", [0, -30, float("nan"), float("inf")])
def test_invalid_fps_is_rejected(th, fps):
    with pytest.raises(ValueError, match="fps"):
        segment_rounds([trk(0, 300), trk(400, 500)], fps, th)


def test_empty_and_non_bey_tracks_do_not_extend_or_bridge_rounds(th):
    tracks = [
        make_track(0, "bey", {}),
        trk(0, 300),
        trk(290, 650, cls="bey_part"),
        trk(200, 800, cls="launcher"),
        trk(600, 900),
    ]
    assert segment_rounds(tracks, 60, th) == [(0, 300), (600, 900)]
    assert segment_rounds([make_track(0, "bey", {})], 60, th) == []


def test_filter_phantom_rounds_drops_prelaunch_2frame_flicker_and_keeps_battle():
    # Mirrors 20261114_222025: a 2-frame (0.017s) pre-launch false-positive above
    # the stadium at f97..f98 followed by the real battle at f441..f4558.
    fps = 120.22
    flicker = make_track(4, "bey", {97: (745, 68), 98: (745, 68)})
    battle_x = make_track(1, "bey", {f: (600, 360) for f in range(449, 1200)})
    battle_b = make_track(12, "bey", {f: (680, 360) for f in range(443, 1200)})
    rounds = [(97, 98), (441, 1199)]

    kept = filter_phantom_rounds(
        rounds,
        [flicker, battle_x, battle_b],
        fps,
        in_battle=lambda d: d.box[1] > 200,
        releases={1: 449},
    )
    assert kept == [(441, 1199)]


def test_filter_phantom_rounds_drops_sub_half_second_single_track_flicker():
    fps = 120.0
    # 0.35s single-track pre-launch snippet outside battle_area -> dropped
    single_pre = make_track(1, "bey", {f: (700, 50) for f in range(10, 52)})
    # 0.35s single-track glitch inside battle_area (still only 1 top, no release) -> dropped
    single_in = make_track(2, "bey", {f: (600, 360) for f in range(500, 542)})
    # 0.35s two-top battle both inside battle_area -> kept (e.g. short synthetic round)
    pair_a = make_track(3, "bey", {f: (580, 360) for f in range(1000, 1042)})
    pair_b = make_track(4, "bey", {f: (660, 360) for f in range(1000, 1042)})
    # 0.80s single-track round (>=0.50s, e.g. launch violation) -> kept
    long_single = make_track(5, "bey", {f: (700, 50) for f in range(1500, 1596)})

    rounds = [(10, 51), (500, 541), (1000, 1041), (1500, 1595)]
    kept = filter_phantom_rounds(
        rounds,
        [single_pre, single_in, pair_a, pair_b, long_single],
        fps,
        in_battle=lambda d: d.box[1] > 200,
    )
    assert kept == [(1000, 1041), (1500, 1595)]


def test_filter_phantom_rounds_drops_ultra_short_paired_glitch_without_release():
    fps = 120.0
    # 4-frame (0.033s) false-positive pair with no observed release -> dropped
    a = make_track(1, "bey", {f: (580, 360) for f in range(10, 14)})
    b = make_track(2, "bey", {f: (660, 360) for f in range(10, 14)})
    assert (
        filter_phantom_rounds(
            [(10, 13)], [a, b], fps, in_battle=lambda d: True
        )
        == []
    )
    # Same span with an observed launcher release inside it -> kept
    assert (
        filter_phantom_rounds(
            [(10, 13)], [a, b], fps, in_battle=lambda d: True, releases={1: 11}
        )
        == [(10, 13)]
    )

