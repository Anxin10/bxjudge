"""Read-only per-round view data for the local workbench `/judge/` page.

Only reads an existing run directory (rounds, trajectories, geometry,
calibrations); never re-runs inference and never writes into the run.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping
from dataclasses import asdict
from pathlib import Path

from .autocalib import load_autocalib_config
from .calibration import scale_calibration
from .calibration_store import load_snapshot
from .dynamic_calibration import read_geometry
from .finish import AFTER_FINISH_PREFIX
from .launch_phase import resolve_launch_frame
from .output import effective, read_rounds
from .review_policy import (
    brief_track_gap_sides,
    is_e13_waived_note,
    load_review_policy,
    track_gap_seconds,
)
from .stadium_finder import load_stadium_model
from .two_bey_tracking import identity_unknown_at

STAGES = (
    ("detect", "偵測"),
    ("track", "兩顆追蹤"),
    ("geometry", "場地幾何"),
    ("identity", "身分"),
    ("finish", "終結判定"),
    ("other", "其他"),
)
ZONES = ("stadium", "battle_area", "xtreme", "over_left", "over_right")
FINISH_NAMES = {"spin": "耐久", "burst": "爆裂", "over": "超出", "xtreme": "極限"}
_EXACT = {
    "synthetic_detector": "detect",
    "launch_release_unobserved": "detect",
    "no_round": "detect",
    "id_swap_risk": "identity",
    "position_unknown": "track",
    "recalibrate": "geometry",
    "stadium_motion_unknown": "geometry",
    "stop_evidence_missing": "finish",
    "pocket_entry_unconfirmed": "finish",
    "exit_returned": "finish",
    "landing_timing_unknown": "finish",
}
_PREFIX = (
    ("after_finish:", "finish"),
    ("two_bey_", "track"),
    ("track_", "track"),
    ("calibration_", "geometry"),
    ("geometry_", "geometry"),
    ("shake_", "geometry"),
    ("identity_", "identity"),
    ("finish_", "finish"),
    ("air_", "finish"),
)


def stage_of(reason: str) -> str:
    """Pipeline stage a review reason points at; unknown codes stay visible as 'other'."""
    code = str(reason).split("@", 1)[0]
    if code in _EXACT:
        return _EXACT[code]
    for prefix, stage in _PREFIX:
        if code.startswith(prefix):
            return stage
    if "_stop_" in code:
        return "finish"
    return "other"


def stage_states(reasons: list[str]) -> list[dict]:
    flagged: dict[str, list[str]] = {}
    for reason in reasons:
        flagged.setdefault(stage_of(reason), []).append(reason)
    return [
        {
            "id": key,
            "label": label,
            "status": "flag" if key in flagged else "ok",
            "reasons": flagged.get(key, []),
        }
        for key, label in STAGES
        if key != "other" or key in flagged
    ]


_REVIEW_POLICY: list[dict] = []
_EVIDENCE_EXACT = {"X_stop_still", "B_stop_still"}
_EVIDENCE_PREFIX = ("shake_by_bey_impact@", "shake_not_by_launcher_body@")


def _default_review_policy() -> dict:
    if not _REVIEW_POLICY:
        _REVIEW_POLICY.append(load_review_policy())
    return _REVIEW_POLICY[0]


def partition_reasons(
    reasons: list[str],
    policy: dict | None = None,
    *,
    waived_gap_sides: Collection[str] = (),
    gap_seconds: Mapping[str, float] | None = None,
) -> tuple[list[str], list[dict]]:
    """Split raw review reasons into blocking items and grouped non-blocking notes."""
    pol = _default_review_policy() if policy is None else policy
    relinked = "identity_relinked" in reasons
    blocking: list[str] = []
    info: list[dict] = []
    anomalies: dict[str, list[str]] = {}
    for reason in reasons:
        if reason.startswith("video_anomaly:"):
            head, _, span = reason.partition("@")
            anomalies.setdefault(head, []).append(span)
        elif reason.startswith(AFTER_FINISH_PREFIX):
            info.append({"code": reason, "count": 1, "category": "after_finish"})
        elif reason in _EVIDENCE_EXACT or reason.startswith(_EVIDENCE_PREFIX):
            info.append({"code": reason, "count": 1, "category": "evidence"})
        elif relinked and reason == "id_swap_risk":
            info.append({"code": reason, "count": 1, "category": "resolved"})
        elif is_e13_waived_note(
            reason, pol, relinked=False, waived_gap_sides=waived_gap_sides
        ):
            entry = {"code": reason, "count": 1, "category": "advisory"}
            if reason.startswith("track_evidence_gap@") and gap_seconds:
                side = reason.partition("@")[2]
                if side in gap_seconds:
                    entry["gap_s"] = round(float(gap_seconds[side]), 2)
            info.append(entry)
        else:
            blocking.append(reason)
    for code, spans in anomalies.items():
        non_empty = [s for s in spans if s]
        entry: dict = {"code": code, "count": len(spans), "category": "video_anomaly"}
        if non_empty:
            entry["first_span"] = non_empty[0]
            if len(non_empty) > 1:
                entry["last_span"] = non_empty[-1]
        info.append(entry)
    return blocking, info


def round_summary(
    row: dict,
    review_confidence: float,
    *,
    waived_gap_sides: Collection[str] = (),
    gap_seconds: Mapping[str, float] | None = None,
) -> dict:
    shown = effective(row)
    reasons = list(row.get("review_reasons") or [])
    blocking, info = partition_reasons(
        reasons, waived_gap_sides=waived_gap_sides, gap_seconds=gap_seconds
    )
    confidence = float(shown.get("confidence") or 0.0)
    finish = shown.get("finish")
    review = bool(row.get("needs_review")) and not row.get("reviewed")
    return {
        "video": row["video"],
        "round": row["round"],
        "state": "review" if review else "judged",
        "finish": finish,
        "finish_label": FINISH_NAMES.get(finish, finish) if finish else "未判定",
        "winner": shown.get("winner"),
        "points": shown.get("points") or 0,
        "confidence": confidence,
        "threshold": review_confidence,
        "above_threshold": confidence >= review_confidence,
        "reasons": reasons,
        "blocking_reasons": blocking,
        "info_reasons": info,
        "info_count": sum(item["count"] for item in info),
        "reviewed": bool(row.get("reviewed")),
        "t_launch": row.get("t_launch"),
        "t_end": row.get("t_end"),
    }


def pack_trajectory(path: Path, max_points: int = 6000) -> tuple[dict, dict]:
    """Retain entity/run tags; max_points applies to each continuous entity run."""
    if type(max_points) is not int or max_points < 1:
        raise ValueError("trajectory display limit must be a positive integer")
    sides: dict[str, list] = {}
    times: dict[int, float] = {}
    if not Path(path).is_file():
        return sides, times
    with Path(path).open(newline="") as stream:
        for row in csv.DictReader(stream):
            try:
                frame, t = int(row["frame"]), float(row["t"])
                x, y = float(row["x"]), float(row["y"])
                score = float(row["score"] or "nan")
            except ValueError:
                continue  # Missing position rows (gaps) carry blank coordinates.
            if not all(math.isfinite(v) for v in (t, x, y)):
                continue
            times[frame] = t
            sides.setdefault(row["side"], []).append(
                [
                    round(t, 4),
                    round(x, 1),
                    round(y, 1),
                    round(score, 3) if math.isfinite(score) else None,
                    int(row["track_id"]),
                    row["zone"],
                    frame,
                ]
            )
    for side, points in sides.items():
        points.sort(key=lambda p: (p[6], p[4]))
        entities = defaultdict(list)
        for point in points:
            entities[point[4]].append(point)
        for entity_points in entities.values():
            previous, segment = None, 0
            for point in sorted(entity_points, key=lambda p: p[6]):
                if previous is None or point[6] != previous + 1:
                    segment += 1
                point.append(segment)
                previous = point[6]
        segments = defaultdict(list)
        for point in points:
            segments[point[4], point[7]].append(point)
        shown = []
        for segment_points in segments.values():
            if len(segment_points) <= max_points:
                shown.extend(segment_points)
            elif max_points == 1:
                shown.append(segment_points[0])
            else:
                last = len(segment_points) - 1
                shown.extend(
                    segment_points[i * last // (max_points - 1)]
                    for i in range(max_points)
                )
        sides[side] = sorted(shown, key=lambda p: (p[6], p[4]))
    return sides, times


def _warp(points, h):
    out = []
    for x, y in points:
        w = h[2][0] * x + h[2][1] * y + h[2][2]
        if not w:
            return None
        out.append(
            [
                round((h[0][0] * x + h[0][1] * y + h[0][2]) / w, 1),
                round((h[1][0] * x + h[1][1] * y + h[1][2]) / w, 1),
            ]
        )
    return out


_MODEL = []


def rail_points(snap, reference_size) -> list | None:
    """The stadium model's green rail in the scaled calibration's pixels, or None.

    Only a keypoints snapshot maps stadium-model px to its own image, so only there the
    fitted rail is known exactly. Other snapshots get no rail: a guessed ring would be
    drawn in the wrong place.
    """
    if snap is None or snap.kind != "keypoints" or snap.homography is None:
        return None
    if not _MODEL:
        _MODEL.append(load_stadium_model())
    h = snap.homography
    sx = reference_size[0] / snap.calibration.frame_size[0]
    sy = reference_size[1] / snap.calibration.frame_size[1]
    projected = _warp(_MODEL[0].rail.tolist(), h)
    if projected is None:
        return None
    return [[round(x * sx, 1), round(y * sy, 1)] for x, y in projected]


_VERIFIED_GEOMETRY_STATUSES = {"tracking", "relocated", "temporal_verified"}


def _pack_live_frames(
    samples: dict, lo: int, hi: int
) -> list[list]:
    """Deduplicated ``[frame, flat_homography_or_none, status]`` entries over ``[lo, hi]``."""
    packed: list[list] = []
    prev_h: list[float] | None = None
    has_prev = False
    for f in sorted(k for k in samples if lo <= k <= hi):
        s = samples[f]
        status = s.get("status")
        al = s.get("alignment")
        if al is not None and status in _VERIFIED_GEOMETRY_STATUSES:
            h_flat = [round(float(v), 6) for row in al["homography"] for v in row]
        else:
            h_flat = None
        if not has_prev or h_flat != prev_h:
            packed.append([int(f), h_flat, status])
            prev_h = h_flat
            has_prev = True
    return packed


def stadium_zones(
    calibration: dict | None,
    geometry: dict | None,
    frame: int | None,
    *,
    frame_range: tuple[int, int] | None = None,
) -> dict:
    """Launch-frame reference zones plus optional deduplicated live per-frame transforms."""
    if not calibration:
        return {"status": "missing", "zones": {}}
    zones = {k: calibration[k] for k in ZONES if calibration.get(k)}
    samples = geometry["samples"] if geometry is not None else {}
    best = samples.get(frame)
    if (
        best is None
        or best["alignment"] is None
        or best["status"] not in _VERIFIED_GEOMETRY_STATUSES
    ):
        return {"status": "unavailable", "zones": {}}
    warped = {k: _warp(v, best["alignment"]["homography"]) for k, v in zones.items()}
    if any(v is None for v in warped.values()):
        return {"status": "unavailable", "zones": {}}
    if calibration.get("rail"):
        rail = _warp(calibration["rail"], best["alignment"]["homography"])
        if rail is not None:
            warped["rail"] = rail
    out: dict = {
        "status": "launch_reference",
        "zones": warped,
        "sample_frame": best["frame"],
        "sample_status": best["status"],
    }
    if frame_range is not None and samples:
        base_zones = {
            k: [[round(float(x), 1), round(float(y), 1)] for x, y in pts]
            for k, pts in zones.items()
        }
        if calibration.get("rail"):
            base_zones["rail"] = [
                [round(float(x), 1), round(float(y), 1)]
                for x, y in calibration["rail"]
            ]
        lo, hi = frame_range
        out["base_zones"] = base_zones
        out["frames"] = _pack_live_frames(samples, lo, hi)
    return out


def round_boxes(
    two_bey: dict | None, number: int, times: dict, fps: float, initial_sides: dict
) -> list:
    """Assigned observations (primary) and unassigned candidates, as time-sorted frames."""
    rnd = ((two_bey or {}).get("rounds") or {}).get(str(number))
    if not rnd:
        return []
    local_ids = sorted({obs["entity_id"] for obs in rnd["observations"]})
    physical_ids = sorted(int(k) for k in rnd["members"])
    entity_map = dict(zip(local_ids, physical_ids, strict=True))
    if len({physical - local for local, physical in entity_map.items()}) > 1:
        raise ValueError("inconsistent physical entity namespace")
    frames: dict[int, list] = {}
    for obs in rnd.get("observations") or []:
        physical_id = entity_map[obs["entity_id"]]
        side = initial_sides[str(physical_id)]
        if not obs["identity_valid"] or identity_unknown_at(
            rnd, physical_id, obs["frame"]
        ):
            side = None
        frames.setdefault(obs["frame"], []).append(
            [
                *(round(v, 1) for v in obs["box"]),
                round(obs["score"], 3),
                "primary",
                side or f"#{physical_id} · 身分未知",
            ]
        )
    for obs in rnd.get("unassigned") or []:
        frames.setdefault(obs["frame"], []).append(
            [
                *(round(v, 1) for v in obs["box"]),
                round(obs["score"], 3),
                "candidate",
                obs.get("reason") or "unassigned",
            ]
        )
    return [
        [round(times.get(f, f / fps), 4), f, boxes]
        for f, boxes in sorted(frames.items())
    ]


def _geometry_for(run: Path, row: dict, source: str | None) -> dict | None:
    if row["geometry_evidence"] is None:
        return None
    path = (run / row["geometry_evidence"]["path"]).resolve()
    if not path.is_relative_to(run.resolve() / "geometry"):
        raise ValueError("geometry evidence path outside result geometry folder")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != row["geometry_evidence"]["sha256"]:
        raise ValueError("geometry evidence SHA256 mismatch")
    raw = json.loads(content)
    geometry = read_geometry(run, row, raw["source_sha256"])
    if source is None or Path(geometry["source"]).resolve() != Path(source).resolve():
        raise ValueError("geometry evidence source differs from video metadata")
    return geometry


def media_offset(source: str | None) -> float:
    """Video stream start time: browsers present frame n at start + n/fps, the pipeline at n/fps."""
    if not source or not Path(source).is_file():
        return 0.0
    try:
        out = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=start_time:format=start_time",
                "-of",
                "json",
                source,
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout
        data = json.loads(out)
        stream = float(data["streams"][0]["start_time"])
        container = float((data.get("format") or {}).get("start_time") or 0.0)
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError):
        return 0.0
    offset = stream - container
    return round(offset, 6) if math.isfinite(offset) else 0.0


def _fps(times: dict, default: float = 30.0) -> float:
    rates = sorted(f / t for f, t in times.items() if t > 0 and f > 0)
    return rates[len(rates) // 2] if rates else default


def store_counts(stores: dict[str, Path]) -> dict:
    return {
        name: len(list(Path(p).glob("*.json"))) if Path(p).is_dir() else 0
        for name, p in stores.items()
    }


def _battle_start_note(reasons: list[str]) -> int | None:
    for reason in reasons:
        if reason.startswith("geometry_window_from_battle_start@"):
            raw = reason.split("@", 1)[1]
            if raw.isdigit():
                return int(raw)
    return None


def resolve_view_launch_frame(
    row: dict,
    geometry: dict | None,
    base_frame: int | None,
    end_frame: int | None,
) -> tuple[int | None, str]:
    """Align the view's launch frame to observed release, else battle_start, else round start."""
    if base_frame is None:
        return None, "round_start"
    if geometry is None:
        return base_frame, "round_start"
    number = str(row["round"])
    round_releases = (
        ((geometry.get("launch_timing") or {}).get("round_releases") or {}).get(number)
        or {}
    )
    phase_releases = (
        ((geometry.get("phase") or {}).get("releases") or {})
        if end_frame is not None
        else {}
    )
    upper = end_frame if end_frame is not None and end_frame >= base_frame else max(
        [base_frame]
        + [
            int(p["frame"])
            for p in round_releases.values()
            if isinstance(p, dict) and isinstance(p.get("frame"), int)
        ]
    )
    release_frame = resolve_launch_frame(
        base_frame,
        upper,
        phase_releases=phase_releases,
        round_releases=round_releases,
    )
    if release_frame != base_frame or any(
        (isinstance(p, dict) and p.get("frame") == base_frame)
        for p in round_releases.values()
    ) or any(f == base_frame for f in phase_releases.values()):
        return release_frame, "release"
    battle_start = _battle_start_note(list(row.get("review_reasons") or []))
    if battle_start is not None:
        battle_upper = (
            end_frame
            if end_frame is not None and end_frame >= base_frame
            else max(base_frame, battle_start)
        )
        resolved = resolve_launch_frame(
            base_frame, battle_upper, battle_start=battle_start
        )
        if resolved == battle_start:
            return resolved, "battle_start"
    return base_frame, "round_start"


def build_view(
    run: Path, review_confidence: float, stores: dict[str, Path] | None = None
) -> dict:
    """Index plus per-round payloads for one run directory (read-only)."""
    run = Path(run).resolve()
    rows = read_rounds(run)
    videos = (
        json.loads((run / "videos.json").read_text())
        if (run / "videos.json").is_file()
        else {}
    )
    geometry_cache = {}
    calibration_cache = {}
    offsets: dict[str, float] = {}
    rounds, payloads = [], {}
    for row in sorted(rows, key=lambda r: (r["video"], r["round"])):
        video, number = row["video"], row["round"]
        info = videos.get(video) or {}
        sides, times = pack_trajectory(
            run / "trajectories" / f"{Path(video).stem}_r{number}.csv"
        )
        fps = _fps(times)
        end_t = row.get("t_end")
        end_frame = round(end_t * fps) if isinstance(end_t, (int, float)) else None
        evidence = row["geometry_evidence"]
        key_evidence = (
            (
                evidence["path"],
                evidence["sha256"],
                row["calibration_id"],
                info.get("source_video"),
            )
            if evidence
            else None
        )
        if key_evidence not in geometry_cache:
            geometry_cache[key_evidence] = _geometry_for(
                run, row, info.get("source_video")
            )
        geometry = geometry_cache[key_evidence]
        calib_id = row["calibration_id"]
        if calib_id is not None and calib_id not in calibration_cache:
            calibration_cache[calib_id] = load_snapshot(
                run, calib_id, autocalib=load_autocalib_config()
            )
        snap = calibration_cache.get(calib_id)
        calibration = (
            asdict(
                scale_calibration(snap.calibration, tuple(geometry["reference_size"]))
            )
            if snap is not None and geometry is not None
            else None
        )
        if calibration is not None:
            rail = rail_points(snap, tuple(geometry["reference_size"]))
            if rail:
                calibration["rail"] = rail
        launch = row.get("t_launch")
        base_frame = round(launch * fps) if isinstance(launch, (int, float)) else None
        launch_frame, launch_source = resolve_view_launch_frame(
            row, geometry, base_frame, end_frame
        )
        pol = _default_review_policy()
        frames_by_side = {side: [p[6] for p in pts] for side, pts in sides.items()}
        gap_seconds = (
            track_gap_seconds(frames_by_side, end_frame, fps, since=launch_frame)
            if sides and end_frame is not None
            else {}
        )
        waived_gap_sides = (
            brief_track_gap_sides(frames_by_side, end_frame, fps, pol, since=launch_frame)
            if sides and end_frame is not None
            else set()
        )
        summary = round_summary(
            row,
            review_confidence,
            waived_gap_sides=waived_gap_sides,
            gap_seconds=gap_seconds,
        )
        if launch_frame is not None and launch_frame != base_frame:
            summary["t_launch"] = times.get(launch_frame, launch_frame / fps)
        key = f"{Path(video).stem}_r{number}"
        provenance = row.get("detector_provenance") or {}
        two_bey = geometry.get("two_bey_tracking") if geometry else None
        initial_sides = (
            geometry["identity"]["physical_initial_sides"]
            if two_bey is not None
            else {}
        )
        round_lo = max(0, (launch_frame if launch_frame is not None else 0) - round(fps))
        round_hi = (
            (end_frame if end_frame is not None else max(times, default=round_lo))
            + round(fps)
        )
        payloads[key] = {
            **summary,
            "key": key,
            "launch_source": launch_source,
            "src": "/video/" + video if info.get("source_video") else None,
            "fps": fps,
            "media_offset": offsets.setdefault(
                video, media_offset(info.get("source_video"))
            ),
            "coordinate_size": (calibration or {}).get("frame_size") or [1280, 720],
            "stages": stage_states(summary["blocking_reasons"]),
            "geometry": stadium_zones(
                calibration, geometry, launch_frame, frame_range=(round_lo, round_hi)
            ),
            "calibration": {
                "id": calib_id,
                "kind": snap.kind if snap else None,
                "score": snap.score if snap else None,
            },
            "tracks": sides,
            "boxes": round_boxes(two_bey, number, times, fps, initial_sides),
            "detector": {
                "kind": provenance.get("kind"),
                "weights": Path(provenance["weights"]).name
                if provenance.get("weights")
                else None,
            },
            "vlm_note": row.get("vlm_note"),
        }
        rounds.append(
            {
                k: summary[k]
                for k in (
                    "video",
                    "round",
                    "state",
                    "finish_label",
                    "winner",
                    "confidence",
                    "reviewed",
                )
            }
            | {
                "key": key,
                "reason_count": len(summary["blocking_reasons"]),
                "info_count": summary["info_count"],
                "stages": [
                    s["id"] for s in payloads[key]["stages"] if s["status"] == "flag"
                ],
            }
        )
    reasons = Counter(
        r.split("@", 1)[0]
        for payload in payloads.values()
        for r in payload["blocking_reasons"]
    )
    index = {
        "run": str(run),
        "round_count": len(rows),
        "review_count": sum(r["state"] == "review" for r in rounds),
        "threshold": review_confidence,
        "top_reasons": [
            [code, n, stage_of(code)] for code, n in reasons.most_common(8)
        ],
        "stores": store_counts(stores or {}),
        "rounds": sorted(
            rounds, key=lambda r: (r["state"] != "review", -r["reason_count"], r["key"])
        ),
    }
    return {
        "index": index,
        "rounds": payloads,
        "videos": {
            v: i["source_video"] for v, i in videos.items() if i.get("source_video")
        },
    }
