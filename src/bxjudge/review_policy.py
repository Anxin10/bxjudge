"""E13: tiered review (off by default; switch in identity.yaml).

The pipeline sends a round to review for any note at all, and two blanket confidence
penalties (any missed frame; any 3 frames of box contact) fire on nearly every real
round, so no round ever reaches review_confidence. With E13 on:

- advisory notes are shown as process records and do not force review (e.g. E11 relink,
  legal ``exit_returned`` revivals, or facts already handled elsewhere);
- ``id_swap_risk`` no longer halves confidence or forces review when E11 relinked the
  round's identities;
- ``track_evidence_gap`` applies a graduated confidence factor: 1.0 up to
  ``track_gap_penalty_min_s``, ramping linearly down to ``track_gap_confidence_factor``
  at ``track_gap_penalty_full_s`` of physical time.

Every other note, and every unknown launch fact, still requires review.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Mapping
from pathlib import Path

import yaml

from .config import config_loader

DEFAULT_REVIEW_POLICY = Path(__file__).resolve().parents[2] / "config/review_policy.yaml"
_REQUIRED_KEYS = {"advisory_notes", "track_gap_penalty_min_s"}
_ALLOWED_KEYS = _REQUIRED_KEYS | {"track_gap_penalty_full_s"}


@config_loader
def load_review_policy(path=DEFAULT_REVIEW_POLICY) -> dict:
    p = yaml.safe_load(Path(path).read_text())
    if not isinstance(p, dict) or not _REQUIRED_KEYS <= set(p) or not set(p) <= _ALLOWED_KEYS:
        raise ValueError(
            "review policy needs advisory_notes, track_gap_penalty_min_s, "
            "and optional track_gap_penalty_full_s"
        )
    notes = p["advisory_notes"]
    if not isinstance(notes, list) or not notes or not all(isinstance(n, str) and n for n in notes):
        raise ValueError("advisory_notes must be a non-empty list of note names")
    gap = p["track_gap_penalty_min_s"]
    if type(gap) not in (int, float) or not math.isfinite(gap) or gap <= 0:
        raise ValueError("track_gap_penalty_min_s must be a positive number")
    full = p.get("track_gap_penalty_full_s", max(2.0, float(gap) + 1.5))
    if type(full) not in (int, float) or not math.isfinite(full) or full <= gap:
        raise ValueError("track_gap_penalty_full_s must be greater than track_gap_penalty_min_s")
    return {**p, "track_gap_penalty_full_s": float(full)}


def is_advisory(note: str, advisory: list[str]) -> bool:
    """A note named in the list, with or without its @side / :detail suffix.

    A list entry ending in "_" is a prefix (identity_relink_ covers identity_relink_forced:3).
    """
    for name in advisory:
        if name.endswith("_"):
            if note.startswith(name):
                return True
        elif note == name or note.startswith(name + "@") or note.startswith(name + ":"):
            return True
    return False


def is_e13_waived_note(
    note: str,
    policy: dict,
    *,
    relinked: bool = False,
    waived_gap_sides: Collection[str] = (),
) -> bool:
    """Whether E13 treats ``note`` as a non-blocking process record rather than review-forcing."""
    if is_advisory(note, policy["advisory_notes"]):
        return True
    if relinked and note == "id_swap_risk":
        return True
    if waived_gap_sides and note.startswith("track_evidence_gap@"):
        return note.partition("@")[2] in waived_gap_sides
    return False


def track_gap_confidence_factor(gap_s: float, policy: dict, base_factor: float) -> float:
    """Graduated confidence multiplier for unobserved gaps before the finish.

    Returns 1.0 up to ``track_gap_penalty_min_s``, ``base_factor`` at or above
    ``track_gap_penalty_full_s``, and linearly interpolates in between.
    """
    min_s = float(policy["track_gap_penalty_min_s"])
    full_s = float(policy.get("track_gap_penalty_full_s", max(2.0, min_s + 1.5)))
    if gap_s <= min_s:
        return 1.0
    if gap_s >= full_s:
        return float(base_factor)
    frac = (gap_s - min_s) / (full_s - min_s)
    return 1.0 - (1.0 - float(base_factor)) * frac


def longest_gap_frames(frames, until=None, *, since=None) -> int:
    """Longest run of missing frames between observations in ``[since, until]``."""
    seen = sorted(
        f
        for f in set(frames)
        if (since is None or f >= since) and (until is None or f <= until)
    )
    return max((b - a - 1 for a, b in zip(seen, seen[1:])), default=0)


def track_gap_seconds(
    frames_by_side: Mapping[str, Iterable[int]],
    until: int | None,
    fps: float,
    *,
    since: int | None = None,
) -> dict[str, float]:
    """Longest internal unobserved gap in seconds per side in ``[since, until]``."""
    if not math.isfinite(fps) or fps <= 0:
        return {}
    out: dict[str, float] = {}
    for side, frames in frames_by_side.items():
        seen = sorted(
            f
            for f in set(frames)
            if (since is None or f >= since) and (until is None or f <= until)
        )
        if len(seen) >= 2:
            gap_frames = max((b - a - 1 for a, b in zip(seen, seen[1:])), default=0)
            out[side] = gap_frames / fps
    return out


def brief_track_gap_sides(
    frames_by_side: Mapping[str, Iterable[int]],
    until: int | None,
    fps: float,
    policy: dict,
    *,
    since: int | None = None,
) -> set[str]:
    """Sides whose longest battle-window gap is <= ``track_gap_penalty_min_s``."""
    min_s = float(policy["track_gap_penalty_min_s"])
    return {
        side
        for side, gap_s in track_gap_seconds(
            frames_by_side, until, fps, since=since
        ).items()
        if gap_s <= min_s
    }


def has_blocking_unknown(
    launch_touch: Mapping[str, str],
    air_collision: str,
    spin: Mapping[str, str],
    finish_kind: str | None,
    *,
    review_policy: dict | None = None,
) -> bool:
    """Whether unknown launch or spin metadata forces manual review.

    With E13 disabled (``review_policy is None``), any unknown launch touch,
    ``maybe`` air collision, or unknown spin direction forces review. With E13
    enabled:
    - unobserved launch details (``touch == 'unknown'`` or ``air_collision == 'maybe'``)
      do not independently force review when ``launch_timing_unknown`` is advisory;
    - unknown spin direction only forces review for ``spin`` finishes (pocket and
      burst finishes do not rely on spin direction).
    """
    launch_unknown = (
        any(v == "unknown" for v in launch_touch.values())
        or air_collision == "maybe"
    )
    spin_unknown = "unknown" in spin.values()
    if review_policy is None:
        return launch_unknown or spin_unknown
    launch_advisory = is_advisory("launch_timing_unknown", review_policy["advisory_notes"])
    if launch_unknown and not launch_advisory:
        return True
    return spin_unknown and finish_kind == "spin"
