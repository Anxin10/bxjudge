"""E13: tiered review (off by default; switch in identity.yaml).

The pipeline sends a round to review for any note at all, and two blanket confidence
penalties (any missed frame; any 3 frames of box contact) fire on nearly every real
round, so no round ever reaches review_confidence. With E13 on:

- advisory notes are shown but do not force review (they record evidence, e.g. the
  E11 relink, or facts already handled elsewhere);
- id_swap_risk no longer halves confidence when E11 relinked the round's identities;
- track_evidence_gap halves confidence only when a top's longest unobserved stretch
  before the result exceeds ``track_gap_penalty_min_s`` of physical time.

Every other note, and every unknown launch fact, still requires review.
"""

from __future__ import annotations

import math
from pathlib import Path

import yaml

from .config import config_loader

DEFAULT_REVIEW_POLICY = Path(__file__).resolve().parents[2] / "config/review_policy.yaml"


@config_loader
def load_review_policy(path=DEFAULT_REVIEW_POLICY) -> dict:
    p = yaml.safe_load(Path(path).read_text())
    if not isinstance(p, dict) or set(p) != {"advisory_notes", "track_gap_penalty_min_s"}:
        raise ValueError("review policy needs exactly advisory_notes and track_gap_penalty_min_s")
    notes = p["advisory_notes"]
    if not isinstance(notes, list) or not notes or not all(isinstance(n, str) and n for n in notes):
        raise ValueError("advisory_notes must be a non-empty list of note names")
    gap = p["track_gap_penalty_min_s"]
    if type(gap) not in (int, float) or not math.isfinite(gap) or gap <= 0:
        raise ValueError("track_gap_penalty_min_s must be a positive number")
    return p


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


def longest_gap_frames(frames, until=None) -> int:
    """Longest run of missing frames between observations (up to ``until``)."""
    seen = sorted(f for f in set(frames) if until is None or f <= until)
    return max((b - a - 1 for a, b in zip(seen, seen[1:])), default=0)
