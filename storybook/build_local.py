"""Local-only data for the "本機" stories: a real run with its original videos.

usage (from the repo root, with the project venv):
    PYTHONPATH=src ~/bxjudge/.venv/bin/python storybook/build_local.py RUN_DIR [RUN_DIR ...]

Writes storybook/local/ (git-ignored): judge/<run>/index.json and data/<key>.json from
bxjudge.judge_view.build_view (the same code the workbench uses), plus symlinks to each
run's source videos under video/. Nothing is copied or uploaded; the files are served
only by `npm run storybook` (dev server), never by `npm run build-storybook`.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

from bxjudge.config import load_thresholds
from bxjudge.judge_view import build_view

HERE = Path(__file__).resolve().parent
LOCAL = HERE / "local"
SAFE = re.compile(r"^[\w.-]+$")


def write_run(run: Path) -> dict:
    view = build_view(run, load_thresholds().review_confidence)
    name = run.name
    if not SAFE.match(name):
        raise ValueError(f"unsupported run folder name: {name!r}")
    out = LOCAL / "judge" / name
    if out.exists():
        shutil.rmtree(out)
    (out / "data").mkdir(parents=True)
    (out / "index.json").write_text(json.dumps(view["index"], ensure_ascii=False), encoding="utf-8")
    for key, payload in view["rounds"].items():
        (out / "data" / f"{key}.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    videos = LOCAL / "video"
    videos.mkdir(parents=True, exist_ok=True)
    linked = 0
    for video, source in view["videos"].items():
        if not SAFE.match(video):
            raise ValueError(f"unsupported video name: {video!r}")
        link = videos / video
        if link.is_symlink() or link.exists():
            link.unlink()
        if Path(source).is_file():
            link.symlink_to(Path(source).resolve())
            linked += 1
    return {"run": name, "rounds": len(view["rounds"]), "review": view["index"]["review_count"],
            "videos": linked}


def main(runs: list[str]) -> None:
    if not runs:
        raise SystemExit(__doc__)
    results = [write_run(Path(r).expanduser().resolve()) for r in runs]
    index = sorted({p.name for p in (LOCAL / "judge").iterdir() if (p / "index.json").is_file()})
    (LOCAL / "runs.json").write_text(json.dumps(index), encoding="utf-8")
    for r in results:
        print(f"{r['run']}: {r['rounds']} rounds ({r['review']} review), {r['videos']} videos linked")


if __name__ == "__main__":
    main(sys.argv[1:])
