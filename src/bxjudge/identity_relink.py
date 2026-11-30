"""E11: carry each top's identity through every break of a round (off by default).

The online two-top tracker marks an identity unknown for the rest of the round after
an unresolved collision or a loss of more than ``reacquire_min_gap_s``, and leaves
extra boxes unassigned. This offline pass, run once per round, repairs that:

1. Cut both tops' observations into pieces at every identity break and every gap.
   The pieces before each top's first break are trusted; their first frames give
   that top's colour profile (recorded right after launch, tied to its launch side).
2. Boxes the tracker could not assign become candidate pieces too.
3. A beam search labels every later piece with one of the two tops, or drops it
   as a stray box, minimising one global cost (offline tracklet association, as in
   StrongSORT's AFLink and GTA):
   - colour: distance to the top's launch profile, weighted by how different the
     two profiles are (identical colours give colour no weight at all);
   - trajectory: how plausibly the piece continues from where that top was last
     seen, with a tolerance that grows with the gap.
4. The round's tracks are rebuilt and every relink keeps its evidence
   (colour / trajectory / forced / dropped) for the judge view.

X/B still comes only from the launch side; colour only recognises "the same top".
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .config import config_loader
from .types import Detection, Track

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config/identity_relink.yaml"
# Boxes the tracker left unassigned that the relink may absorb into a top or drop as
# strays: over capacity / outside the gate, and boxes cut by the frame border (hands,
# launchers, a top at the edge) that the tracker could not verify.
CANDIDATE_REASONS = {"unassigned_two_target_capacity_or_gate", "border_truncated_object_unverified"}
KEYS = {
    "piece_gap_s": (0.0, 60.0),
    "profile_frames": (1, 1000),
    "piece_colour_frames": (1, 1000),
    "colour_weight": (0.0, 100.0),
    "colour_sep_low": (0.0, 1.0),
    "colour_sep_high": (0.0, 1.0),
    "local_colour_weight": (0.0, 100.0),
    "local_size_weight": (0.0, 100.0),
    "local_size_max_gap_s": (0.0, 60.0),
    "local_size_max_dist_ratio": (0.0, 10.0),
    "motion_weight": (0.0, 100.0),
    "motion_base_ratio": (0.0, 10.0),
    "motion_speed_ratio_per_s": (0.0, 100.0),
    "motion_velocity_horizon_s": (0.0, 10.0),
    "motion_cost_cap": (0.0, 1000.0),
    "drop_cost_tracked": (0.0, 1000.0),
    "drop_cost_candidate": (0.0, 1000.0),
    "overlap_tolerance_frames": (0, 1000),
    "beam_width": (1, 100000),
    "forced_margin": (0.0, 1000.0),
}
INT_KEYS = {"profile_frames", "piece_colour_frames", "overlap_tolerance_frames", "beam_width"}
OPTIONAL_DEFAULTS = {
    "local_colour_weight": 2.0,
    "local_size_weight": 1.5,
    "local_size_max_gap_s": 0.5,
    "local_size_max_dist_ratio": 0.25,
}


@config_loader
def load_relink_policy(path=DEFAULT_CONFIG) -> dict:
    p = yaml.safe_load(Path(path).read_text())
    if isinstance(p, dict):
        for key, default in OPTIONAL_DEFAULTS.items():
            p.setdefault(key, default)
    if not isinstance(p, dict) or set(p) != set(KEYS):
        raise ValueError("identity relink policy needs exactly: " + ", ".join(sorted(KEYS)))
    for key, (low, high) in KEYS.items():
        v = p[key]
        if key in INT_KEYS:
            ok = type(v) is int and low <= v <= high
        else:
            ok = type(v) in (int, float) and math.isfinite(v) and low <= v <= high
        if not ok:
            raise ValueError(f"invalid identity relink value: {key}")
    if p["colour_sep_low"] >= p["colour_sep_high"]:
        raise ValueError("colour_sep_low must be below colour_sep_high")
    return p


def bhattacharyya(a: np.ndarray, b: np.ndarray) -> float:
    """Distance between two normalised histograms: 0 identical, 1 disjoint."""
    bc = float(np.sum(np.sqrt(np.clip(a, 0, None) * np.clip(b, 0, None))))
    return math.sqrt(max(0.0, 1.0 - min(1.0, bc)))


def _hist(value) -> np.ndarray | None:
    if value is None:
        return None
    h = np.asarray(value, dtype=float).reshape(-1)
    total = h.sum()
    return h / total if total > 0 else None


def _centre(box) -> np.ndarray:
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2], dtype=float)


@dataclass
class Piece:
    index: int
    dets: list[dict]  # observation dicts, sorted by frame
    origin: str  # "tracked" or "candidate"
    source_entity: int | None  # tracked pieces: the tracker's entity
    fixed: int | None = None  # label for trusted pieces
    colour: np.ndarray | None = None
    merged_solo: bool = False  # single merged box inside a merge episode
    head_colour: np.ndarray | None = None
    tail_colour: np.ndarray | None = None
    head_size: tuple[float, float] | None = None
    tail_size: tuple[float, float] | None = None
    has_clean: bool = False
    start: int = field(init=False)
    end: int = field(init=False)

    def __post_init__(self):
        self.start = self.dets[0]["frame"]
        self.end = self.dets[-1]["frame"]

    def head(self) -> np.ndarray:
        return _centre(self.dets[0]["box"])

    def tail(self) -> np.ndarray:
        return _centre(self.dets[-1]["box"])

    def velocity(self, fps: float, horizon_frames: int) -> np.ndarray:
        """Pixels per frame over the piece's last ``horizon_frames``."""
        last = self.dets[-1]
        first = next((d for d in self.dets if d["frame"] >= last["frame"] - horizon_frames), last)
        span = last["frame"] - first["frame"]
        if span <= 0:
            return np.zeros(2)
        return (_centre(last["box"]) - _centre(first["box"])) / span


def _split(dets: list[dict], breaks: set[int], gap_frames: int) -> list[list[dict]]:
    pieces, current = [], []
    for d in dets:
        if current:
            prev = current[-1]["frame"]
            if d["frame"] - prev > gap_frames or any(prev < b <= d["frame"] for b in breaks):
                pieces.append(current)
                current = []
        current.append(d)
    if current:
        pieces.append(current)
    return pieces


def _boxes_overlap(a, b) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _median_hist(hists: list[np.ndarray]) -> np.ndarray | None:
    if not hists:
        return None
    stacked = np.stack(hists)
    med = np.median(stacked, axis=0)
    total = float(med.sum())
    if total > 0:
        return med / total
    mean = np.mean(stacked, axis=0)
    mean_total = float(mean.sum())
    return mean / mean_total if mean_total > 0 else None


def _median_size(dets: list[dict]) -> tuple[float, float] | None:
    valid = [
        (float(d["box"][2] - d["box"][0]), float(d["box"][3] - d["box"][1]))
        for d in dets
        if d["box"][2] > d["box"][0] and d["box"][3] > d["box"][1]
    ]
    if not valid:
        return None
    ws, hs = zip(*valid)
    return (float(np.median(ws)), float(np.median(hs)))


def _piece_colour(dets, appearances, limit, overlapping=None) -> np.ndarray | None:
    pairs = [
        (d, h)
        for d in dets
        if (h := _hist(appearances.get((d["frame"], tuple(d["box"]))))) is not None
    ]
    if not pairs:
        return None
    if overlapping:
        clean = [h for d, h in pairs if (d["frame"], tuple(d["box"])) not in overlapping]
        hists = clean or [h for _, h in pairs]
    else:
        hists = [h for _, h in pairs]
    if len(hists) > limit:
        indices = np.linspace(0, len(hists) - 1, limit, dtype=int)
        hists = [hists[i] for i in indices]
    return _median_hist(hists)


def _clean_dets(piece: Piece, overlapping: set, by_frame: dict[int, list[dict]]) -> list[dict]:
    if piece.merged_solo:
        return []
    if piece.origin == "tracked":
        return [d for d in piece.dets if (d["frame"], tuple(d["box"])) not in overlapping]
    return [
        d
        for d in piece.dets
        if not any(_boxes_overlap(d["box"], o["box"]) for o in by_frame.get(d["frame"], ()))
    ]


def _solo_breaks(frames_of: dict, windows: list[tuple[int, int]]) -> set[int]:
    """Inside a merge episode, break both tops where a run of single-top frames starts
    or ends.

    While the two tops touch, the detector may return one merged box for both, and the
    tracker can slide through it from one top onto the other without any jump in
    position; the other track simply goes unseen and comes back on the other top. A
    piece spanning that run holds both tops, so no single label is right for it.
    """
    breaks: set[int] = set()
    for start, end in windows:
        solo = {
            f for f in range(start, end + 1)
            if sum(f in frames for frames in frames_of.values()) == 1
        }
        breaks |= {f for f in range(start + 1, end + 1) if (f in solo) != (f - 1 in solo)}
    return breaks


def _is_merged_solo(
    chunk: list[dict],
    frames_of: dict,
    windows: list[tuple[int, int]],
) -> bool:
    """True if a tracked piece sits inside a merge episode with only one box per frame."""
    start, end = chunk[0]["frame"], chunk[-1]["frame"]
    if not any(w_start <= start and end < w_end for w_start, w_end in windows):
        return False
    return all(
        sum(d["frame"] in frames for frames in frames_of.values()) == 1
        for d in chunk
    )


def _teleport_breaks(dets: list[dict], fps: float, diagonal: float | None, gap_frames: int) -> set[int]:
    """Frames where a tracked entity jumped farther than physically plausible."""
    if diagonal is None or diagonal <= 0:
        return set()
    breaks: set[int] = set()
    for prev, cur in zip(dets, dets[1:]):
        dt = cur["frame"] - prev["frame"]
        if not 0 < dt <= gap_frames:
            continue
        dt_s = dt / fps
        dist_ratio = float(np.linalg.norm(_centre(cur["box"]) - _centre(prev["box"]))) / diagonal
        same_native = cur.get("native_id") == prev.get("native_id")
        max_ratio = (0.20 if same_native else 0.11) + 2.5 * dt_s
        if dist_ratio > max_ratio:
            breaks.add(cur["frame"])
    return breaks


def build_pieces(
    record: dict,
    entities: list[int],
    appearances: dict,
    fps: float,
    policy: dict,
    frame_size=None,
):
    """Cut a round into pieces. Returns (pieces, profiles by entity)."""
    gap = max(1, round(policy["piece_gap_s"] * fps))
    diagonal = math.hypot(*frame_size) if frame_size is not None else None
    unknown_since = {int(k): v for k, v in record.get("identity_unknown_since", {}).items()}
    intervals = {int(k): v for k, v in record.get("identity_unknown_intervals", {}).items()}
    reacquired = {}
    for r in record.get("reacquisitions", []):
        reacquired.setdefault(r.get("entity_id"), set()).add(r["frame"])
    merge_breaks: set[int] = set()
    for ep in record.get("identity_merge_episodes", []):
        if type(ep.get("merge_frame")) is int:
            merge_breaks.add(ep["merge_frame"])
        if type(ep.get("split_frame")) is int:
            merge_breaks.add(ep["split_frame"])
    merge_windows = [
        (ep["merge_frame"], ep["split_frame"])
        for ep in record.get("identity_merge_episodes", [])
        if type(ep.get("merge_frame")) is int and type(ep.get("split_frame")) is int
    ]
    frames_of = {
        track_id: {o["frame"] for o in record["observations"] if o.get("_track_id") == track_id}
        for track_id in entities
    }
    solo_breaks = _solo_breaks(frames_of, merge_windows)
    by_frame: dict[int, list[dict]] = {}
    for o in record["observations"]:
        by_frame.setdefault(o["frame"], []).append(o)
    overlapping: set[tuple[int, tuple]] = set()
    for frame_obs in by_frame.values():
        if len(frame_obs) < 2:
            continue
        for i, a in enumerate(frame_obs):
            for b in frame_obs[i + 1 :]:
                if _boxes_overlap(a["box"], b["box"]):
                    overlapping.add((a["frame"], tuple(a["box"])))
                    overlapping.add((b["frame"], tuple(b["box"])))
    pieces: list[Piece] = []
    profiles: dict[int, np.ndarray | None] = {}
    for track_id in entities:
        dets = sorted(
            (o for o in record["observations"] if o.get("_track_id") == track_id),
            key=lambda o: o["frame"],
        )
        if not dets:
            continue
        breaks = {start for start, _end in intervals.get(track_id, [])}
        breaks |= {end + 1 for _start, end in intervals.get(track_id, [])}
        if track_id in unknown_since:
            breaks.add(unknown_since[track_id])
        # Reacquisitions are logged with the tracker's own entity id.
        breaks |= reacquired.get(dets[0].get("entity_id"), set())
        breaks |= merge_breaks
        breaks |= solo_breaks
        breaks |= _teleport_breaks(dets, fps, diagonal, gap)
        first_break = min(breaks) if breaks else None
        for chunk in _split(dets, breaks, gap):
            trusted = first_break is None or chunk[-1]["frame"] < first_break
            merged_solo = not trusted and _is_merged_solo(chunk, frames_of, merge_windows)
            piece = Piece(
                len(pieces),
                chunk,
                "tracked",
                track_id,
                fixed=track_id if trusted else None,
                merged_solo=merged_solo,
            )
            pieces.append(piece)
        head = [d for d in dets if first_break is None or d["frame"] < first_break]
        profiles[track_id] = _piece_colour(
            head or dets, appearances, policy["profile_frames"], overlapping
        )
    candidates = [
        u for u in record.get("unassigned", [])
        if u.get("reason") in CANDIDATE_REASONS
    ]
    by_native: dict = {}
    for u in sorted(candidates, key=lambda u: u["frame"]):
        by_native.setdefault(u.get("native_id"), []).append(u)
    for dets in by_native.values():
        for chunk in _split(dets, set(), gap):
            pieces.append(Piece(len(pieces), chunk, "candidate", None))
    limit = policy["piece_colour_frames"]
    for piece in pieces:
        piece.colour = _piece_colour(piece.dets, appearances, limit, overlapping)
        clean = _clean_dets(piece, overlapping, by_frame)
        piece.has_clean = bool(clean)
        if clean:
            head_clean = clean[:limit]
            tail_clean = clean[-limit:]
            piece.head_size = _median_size(head_clean)
            piece.tail_size = _median_size(tail_clean)
            piece.head_colour = _median_hist([
                h
                for d in head_clean
                if (h := _hist(appearances.get((d["frame"], tuple(d["box"]))))) is not None
            ])
            piece.tail_colour = _median_hist([
                h
                for d in tail_clean
                if (h := _hist(appearances.get((d["frame"], tuple(d["box"]))))) is not None
            ])
    pieces.sort(key=lambda p: (p.start, p.end, p.index))
    return pieces, profiles


@dataclass
class _State:
    cost: float
    labels: dict  # piece index -> label (track id) or None (dropped)
    last: dict  # label -> Piece
    clean_history: dict  # label -> tuple[Piece, ...]
    detail: dict  # piece index -> (appearance_cost, motion_cost)


def _motion_cost(prev: Piece, piece: Piece, fps, diagonal, policy) -> float:
    horizon = max(1, round(policy["motion_velocity_horizon_s"] * fps))
    gap_frames = max(0, piece.start - prev.end)
    coast = min(gap_frames, horizon)
    predicted = prev.tail() + prev.velocity(fps, horizon) * coast
    distance = float(np.linalg.norm(piece.head() - predicted)) / diagonal
    allow = policy["motion_base_ratio"] + policy["motion_speed_ratio_per_s"] * gap_frames / fps
    return min(distance / max(allow, 1e-9), policy["motion_cost_cap"])


def _latest_clean(history: tuple[Piece, ...], start: int, tol: int) -> Piece | None:
    prior = [q for q in history if q.end < start + tol]
    if prior:
        return max(prior, key=lambda q: q.end)
    return history[-1] if history else None


def _local_size_applicable(
    piece: Piece,
    prev_clean: Piece | None,
    other_clean: Piece | None,
    fps: float,
    diagonal: float,
    policy: dict,
) -> bool:
    if (
        piece.origin != "tracked"
        or piece.head_size is None
        or prev_clean is None
        or other_clean is None
        or prev_clean.tail_size is None
        or other_clean.tail_size is None
    ):
        return False
    max_gap = policy["local_size_max_gap_s"]
    max_dist = policy["local_size_max_dist_ratio"]
    for ref in (prev_clean, other_clean):
        gap_s = max(0, piece.start - ref.end) / fps
        dist = float(np.linalg.norm(piece.head() - ref.tail())) / diagonal
        if gap_s > max_gap or dist > max_dist:
            return False
    return True


def _size_cost(head_size: tuple[float, float], tail_size: tuple[float, float]) -> float:
    w1, h1 = head_size
    w0, h0 = tail_size
    return min(abs(math.log(w1 / w0)) + abs(math.log(h1 / h0)), 1.0)


def _appearance_cost(
    piece: Piece,
    label: int,
    prev_clean: Piece | None,
    other_clean: Piece | None,
    profiles: dict,
    trust: float,
    fps: float,
    diagonal: float,
    policy: dict,
) -> float:
    total = 0.0
    if trust > 0 and piece.colour is not None and profiles.get(label) is not None:
        total += policy["colour_weight"] * trust * bhattacharyya(piece.colour, profiles[label])
    if (
        policy["local_colour_weight"] > 0
        and piece.head_colour is not None
        and prev_clean is not None
        and prev_clean.tail_colour is not None
        and other_clean is not None
        and other_clean.tail_colour is not None
    ):
        local_sep = bhattacharyya(prev_clean.tail_colour, other_clean.tail_colour)
        low, high = policy["colour_sep_low"], policy["colour_sep_high"]
        local_trust = min(1.0, max(0.0, (local_sep - low) / (high - low)))
        if local_trust > 0:
            total += (
                policy["local_colour_weight"]
                * local_trust
                * bhattacharyya(piece.head_colour, prev_clean.tail_colour)
            )
    if policy["local_size_weight"] > 0 and _local_size_applicable(
        piece, prev_clean, other_clean, fps, diagonal, policy
    ):
        total += policy["local_size_weight"] * _size_cost(piece.head_size, prev_clean.tail_size)
    return total


def relink(pieces, profiles, labels, fps, frame_size, policy):
    """Beam search over piece labels. Returns the best state and the colour trust."""
    diagonal = math.hypot(*frame_size)
    a, b = labels
    pa, pb = profiles.get(a), profiles.get(b)
    separation = bhattacharyya(pa, pb) if pa is not None and pb is not None else 0.0
    low, high = policy["colour_sep_low"], policy["colour_sep_high"]
    trust = min(1.0, max(0.0, (separation - low) / (high - low)))
    tol = policy["overlap_tolerance_frames"]
    beam = [_State(0.0, {}, {}, {}, {})]
    for piece in pieces:
        options = [piece.fixed] if piece.fixed is not None else [a, b, None]
        nxt = []
        for state in beam:
            for label in options:
                if label is None:
                    drop = policy["drop_cost_tracked"] if piece.origin == "tracked" else policy["drop_cost_candidate"]
                    nxt.append(_State(state.cost + drop, {**state.labels, piece.index: None},
                                      state.last, state.clean_history,
                                      {**state.detail, piece.index: (None, None)}))
                    continue
                prev = state.last.get(label)
                if prev is not None and piece.start <= prev.end - tol:
                    continue  # one top cannot be in two places at once
                other = b if label == a else a
                prev_clean = _latest_clean(state.clean_history.get(label, ()), piece.start, tol)
                other_clean = _latest_clean(state.clean_history.get(other, ()), piece.start, tol)
                appearance = (
                    0.0
                    if piece.fixed is not None
                    else _appearance_cost(
                        piece, label, prev_clean, other_clean, profiles, trust, fps, diagonal, policy
                    )
                )
                motion = (
                    0.0
                    if piece.fixed is not None or prev is None
                    else policy["motion_weight"] * _motion_cost(prev, piece, fps, diagonal, policy)
                )
                cost = appearance + motion
                if piece.merged_solo:
                    last = state.last
                elif prev is None or piece.end >= prev.end:
                    last = {**state.last, label: piece}
                else:
                    last = state.last
                if piece.has_clean:
                    clean_history = {
                        **state.clean_history,
                        label: (*state.clean_history.get(label, ()), piece),
                    }
                else:
                    clean_history = state.clean_history
                nxt.append(_State(state.cost + cost, {**state.labels, piece.index: label},
                                  last, clean_history,
                                  {**state.detail, piece.index: (appearance, motion)}))
        if not nxt:
            continue
        nxt.sort(key=lambda s: s.cost)
        beam = nxt[: policy["beam_width"]]
    return beam[0], trust, separation


def _evidence(piece, pieces, best, labels, fps, frame_size, profiles, trust, policy):
    """Why the piece got its label: compare with the other top at the same point."""
    label = best.labels.get(piece.index)
    if piece.fixed is not None:
        return {"decision": "launch_trusted"}
    if label is None:
        return {"decision": "dropped"}
    other = labels[1] if label == labels[0] else labels[0]
    appearance, motion = best.detail[piece.index]
    diagonal = math.hypot(*frame_size)
    tol = policy["overlap_tolerance_frames"]
    clean_label = tuple(
        q for q in pieces
        if q.index != piece.index and q.has_clean and best.labels.get(q.index, q.fixed) == label
    )
    clean_other = tuple(
        q for q in pieces
        if q.index != piece.index and q.has_clean and best.labels.get(q.index, q.fixed) == other
    )
    prev_clean_label = _latest_clean(clean_label, piece.start, tol)
    prev_clean_other = _latest_clean(clean_other, piece.start, tol)
    other_appearance = _appearance_cost(
        piece, other, prev_clean_other, prev_clean_label, profiles, trust, fps, diagonal, policy
    )
    # The other top's latest non-merged piece that ended before this one started.
    prev_other = max(
        (q for q in pieces
         if q.index != piece.index and not q.merged_solo
         and best.labels.get(q.index, q.fixed) == other and q.end < piece.start),
        key=lambda q: q.end,
        default=None,
    )
    other_motion = (
        policy["motion_weight"] * _motion_cost(prev_other, piece, fps, diagonal, policy)
        if prev_other is not None
        else motion
    )
    colour_margin = other_appearance - appearance
    motion_margin = other_motion - motion
    margin = colour_margin + motion_margin
    if margin < policy["forced_margin"]:
        method = "forced"
    elif colour_margin >= motion_margin:
        method = "colour"
    else:
        method = "trajectory"
    return {"decision": method, "margin": round(margin, 4),
            "colour_margin": round(colour_margin, 4), "motion_margin": round(motion_margin, 4)}


def relink_round(physical, appearances: dict, fps: float, frame_size, policy: dict):
    """Rewrite one PhysicalRound in place; returns the relink summary (or None)."""
    record = physical.record
    if record.get("segment_status") != "paired_observations" or len(physical.tracks) != 2:
        return None
    labels = [t.track_id for t in physical.tracks]
    # The record keeps tracker entity ids; tracks use id_offset + entity id.
    entity_ids = sorted({o["entity_id"] for o in record["observations"]})
    if len(entity_ids) != 2:
        return None
    id_offset = labels[0] - entity_ids[0] if labels[0] - entity_ids[0] == labels[1] - entity_ids[1] else None
    if id_offset is None:
        return None
    for o in record["observations"]:
        o["_track_id"] = id_offset + o["entity_id"]
    pieces, profiles = build_pieces(record, labels, appearances, fps, policy, frame_size)
    for o in record["observations"]:
        o.pop("_track_id", None)
    if not any(p.fixed is not None for p in pieces):
        return None
    best, trust, separation = relink(pieces, profiles, labels, fps, frame_size, policy)
    evidence = []
    by_label = {label: [] for label in labels}
    absorbed, dropped = set(), set()
    for piece in pieces:
        label = best.labels.get(piece.index, piece.fixed)
        info = _evidence(piece, pieces, best, labels, fps, frame_size, profiles, trust, policy)
        evidence.append({
            "piece": piece.index, "origin": piece.origin, "from_track": piece.source_entity,
            "to_track": label, "start_frame": piece.start, "end_frame": piece.end,
            "frames": len(piece.dets), **info,
        })
        if label is None:
            if piece.origin == "candidate":
                dropped.update((d["frame"], tuple(d["box"])) for d in piece.dets)
            continue
        if piece.origin == "candidate":
            absorbed.update((d["frame"], tuple(d["box"])) for d in piece.dets)
        by_label[label].extend(piece.dets)
    new_observations = []
    for label in labels:
        seen = {}
        for d in sorted(by_label[label], key=lambda d: (d["frame"], -d.get("score", 0))):
            seen.setdefault(d["frame"], d)
        for d in seen.values():
            new_observations.append({**d, "entity_id": label - id_offset, "identity_valid": True})
    new_observations.sort(key=lambda d: (d["frame"], d["entity_id"]))
    physical.tracks[:] = [
        Track(label, "bey", [
            Detection(d["frame"], "bey", tuple(d["box"]), d["score"])
            for d in new_observations if d["entity_id"] == label - id_offset
        ])
        for label in labels
    ]
    remaining = []
    for u in record.get("unassigned", []):
        key = (u["frame"], tuple(u["box"]))
        if key in absorbed:
            continue
        if key in dropped:
            u = {**u, "adjudication_eligible": False, "relink": "dropped_stray_box"}
        remaining.append(u)
    record["unassigned"] = remaining
    record["observations"] = new_observations
    record["identity_unknown_since"] = {}
    record["identity_unknown_intervals"] = {}
    counts = {}
    for e in evidence:
        counts[e["decision"]] = counts.get(e["decision"], 0) + 1
    summary = {
        "method": "offline_piece_beam_search",
        "colour_profile_separation": round(separation, 4),
        "colour_trust": round(trust, 4),
        "decisions": counts,
        "pieces": evidence,
    }
    record["identity_relink"] = summary
    return summary
