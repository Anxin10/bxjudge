"""Round boundaries from active bey track spans."""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping

from bxjudge.config import Thresholds
from bxjudge.types import Detection, Track


def segment_rounds(
    bey_tracks: list[Track], fps: float, th: Thresholds
) -> list[tuple[int, int]]:
    """Return inclusive round spans separated by at least ``round_gap_s`` idle.

    A track is active from its first through its last detection, inclusive;
    internal missing detections do not end its lifetime. Between two spans,
    only frames strictly after the old end and before the new start are idle.
    Empty tracks and non-bey classes carry no active bey evidence. The gap
    test is ``idle_frames / fps >= round_gap_s`` (R41), not the float
    product ``round_gap_s * fps``, which can miss an exact boundary.
    """
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite")
    spans = sorted(
        (track.first_frame(), track.last_frame())
        for track in bey_tracks
        if track.cls == "bey" and track.dets
    )
    if not spans:
        return []

    rounds = []
    start, end = spans[0]
    for next_start, next_end in spans[1:]:
        idle_frames = next_start - end - 1
        if idle_frames / fps >= th.round_gap_s:
            rounds.append((start, end))
            start, end = next_start, next_end
        else:
            end = max(end, next_end)
    rounds.append((start, end))
    return rounds


def filter_phantom_rounds(
    rounds: list[tuple[int, int]],
    bey_tracks: list[Track],
    fps: float,
    *,
    in_battle: Callable[[Detection], bool] | None = None,
    releases: Mapping[int, int] | None = None,
    min_flicker_s: float = 0.15,
    min_single_round_s: float = 0.50,
) -> list[tuple[int, int]]:
    """Drop transient pre-launch or post-round flicker spans that cannot be a battle.

    A segmented span ``(start, end)`` is dropped when no observed launcher
    release falls inside ``[start, end]`` and either:
    - its duration ``(end - start + 1) / fps < min_flicker_s`` (e.g. a 2-frame
      false-positive flash while players hold launchers before launch); or
    - its duration ``< min_single_round_s`` and fewer than two distinct ``bey``
      tracks enter the battle area (or appear, when ``in_battle`` is omitted)
      inside ``[start, end]``.
    """
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite")
    release_frames = [
        f
        for f in (releases or {}).values()
        if isinstance(f, int) and not isinstance(f, bool)
    ]
    beys = [t for t in bey_tracks if t.cls == "bey" and t.dets]
    kept: list[tuple[int, int]] = []
    for start, end in rounds:
        dur_s = (end - start + 1) / fps
        if dur_s >= min_single_round_s:
            kept.append((start, end))
            continue
        if any(start <= rf <= end for rf in release_frames):
            kept.append((start, end))
            continue
        if dur_s < min_flicker_s:
            continue
        active_battle_tracks = 0
        for track in beys:
            if any(
                start <= d.frame <= end and (in_battle is None or in_battle(d))
                for d in track.dets
            ):
                active_battle_tracks += 1
                if active_battle_tracks >= 2:
                    break
        if active_battle_tracks >= 2:
            kept.append((start, end))
    return kept
