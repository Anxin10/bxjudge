"""Copy a COCO dataset without any image from the acceptance-only videos.

usage: python3 scripts/colab/exclude_acceptance_videos.py SRC_DATASET DST_DATASET

Holdout-21 and identity-test videos are acceptance-only and must never be trained
or tuned on. Images are matched by BOTH video sha256 (video_id / video_sha256) and
source_video basename so deleted or unlinked clips (e.g. Holdout 07) and videos.txt
entries are still excluded reliably.
Images are hard-linked (no extra disk use); annotations and provenance are rewritten,
and provenance records exactly what was removed.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Deleted Holdout-07 clip whose original sha256 is recorded in dataset provenance.
KNOWN_ACCEPTANCE_HASHES: dict[str, str] = {
    "bb373b20c06484803a25bd3045f2b2d204d234926edb880512e0092c8b03022c": "20261025_001046.mp4",
}


@dataclass(slots=True, frozen=True)
class AcceptanceSet:
    hashes: dict[str, str]
    names: frozenset[str]


def default_acceptance_paths(root: Path = ROOT) -> list[Path]:
    videos_txt = root / "runs/holdout21-20261125/videos.txt"
    from_txt = (
        [Path(line.strip()) for line in videos_txt.read_text().splitlines() if line.strip()]
        if videos_txt.is_file()
        else []
    )
    candidates = [
        *from_txt,
        *sorted((root / "runs/holdout21-20261125/videos").glob("*.mp4")),
        *(
            Path.home() / "bx/videos/20261024" / f"20261024_{t}.mp4"
            for t in ("201331", "201410", "201444")
        ),
    ]
    seen: set[str] = set()
    unique: list[Path] = []
    for path in candidates:
        if path.name not in seen:
            seen.add(path.name)
            unique.append(path)
    return unique


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def acceptance_set(
    videos: Iterable[Path] | None = None,
    *,
    known_hashes: dict[str, str] = KNOWN_ACCEPTANCE_HASHES,
) -> AcceptanceSet:
    paths = list(default_acceptance_paths() if videos is None else videos)
    hashes = dict(known_hashes)
    names = {p.name for p in paths} | set(known_hashes.values())
    for v in paths:
        real = Path(os.path.realpath(v))
        if not real.is_file():
            continue
        hashes[sha256_file(real)] = v.name
    return AcceptanceSet(hashes=hashes, names=frozenset(names))


def _is_acceptance_record(rec: dict, acc: AcceptanceSet) -> bool:
    for key in ("video_id", "video_sha256"):
        val = rec.get(key)
        if isinstance(val, str) and val in acc.hashes:
            return True
    src_video = rec.get("source_video")
    if isinstance(src_video, str) and src_video and Path(src_video).name in acc.names:
        return True
    return False


def main(
    src: Path,
    dst: Path,
    *,
    acc: AcceptanceSet | None = None,
) -> dict[str, dict[str, int]]:
    if dst.exists():
        raise SystemExit(f"destination exists: {dst}")
    active_acc = acceptance_set() if acc is None else acc
    provenance = json.loads((src / "provenance.json").read_text())

    leaked_hashes = dict(active_acc.hashes)
    drop_files: set[str] = set()
    if isinstance(provenance.get("images"), list):
        for entry in provenance["images"]:
            if isinstance(entry, dict) and _is_acceptance_record(entry, active_acc):
                src_name = Path(str(entry.get("source_video", ""))).name
                for key in ("video_id", "video_sha256"):
                    val = entry.get(key)
                    if isinstance(val, str) and val:
                        leaked_hashes.setdefault(val, src_name or val)
                fname = entry.get("file_name")
                if isinstance(fname, str) and fname:
                    drop_files.add(fname)

    merged_acc = AcceptanceSet(hashes=leaked_hashes, names=active_acc.names)
    (dst / "annotations").mkdir(parents=True)
    removed: dict[str, dict[str, int]] = {}
    for ann_path in sorted((src / "annotations").glob("instances_*.json")):
        data = json.loads(ann_path.read_text())
        drop = {
            im["id"]
            for im in data["images"]
            if _is_acceptance_record(im, merged_acc) or im.get("file_name") in drop_files
        }
        removed[ann_path.stem.removeprefix("instances_")] = {
            "images": len(drop),
            "annotations": sum(1 for a in data["annotations"] if a["image_id"] in drop),
        }
        data["images"] = [im for im in data["images"] if im["id"] not in drop]
        data["annotations"] = [a for a in data["annotations"] if a["image_id"] not in drop]
        for im in data["images"]:
            target = dst / im["file_name"]
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(src / im["file_name"], target)
            except OSError:
                shutil.copy2(src / im["file_name"], target)
        (dst / "annotations" / ann_path.name).write_text(json.dumps(data))

    out_provenance = {
        **provenance,
        "derived_from": str(src),
        "acceptance_exclusion": {
            "reason": "holdout-21 and identity-test videos are acceptance-only",
            "excluded_video_names": sorted(merged_acc.names),
            "excluded_videos": {
                h: name for h, name in sorted(merged_acc.hashes.items(), key=lambda x: x[1])
            },
            "removed": removed,
        },
    }
    if isinstance(out_provenance.get("images"), list):
        out_provenance["images"] = [
            i
            for i in out_provenance["images"]
            if not (
                isinstance(i, dict)
                and (_is_acceptance_record(i, merged_acc) or i.get("file_name") in drop_files)
            )
        ]
    (dst / "provenance.json").write_text(json.dumps(out_provenance, indent=1))
    print(json.dumps(removed, indent=1))
    return removed


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
