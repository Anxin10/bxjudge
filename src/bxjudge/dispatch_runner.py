"""Subprocess entry point for a single web-dispatched GPU inference job.

Run in its own session by :mod:`bxjudge.dispatch` so ``os.killpg`` cleanly terminates
both Python and any child ``ffmpeg`` decode workers when the user cancels a run.
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

from . import stadium_finder
from .cli import main as cli_main
from .dispatch import PROJECT_ROOT


def run_job(job_dir: Path) -> int:
    job_dir = Path(job_dir).resolve()
    meta = yaml.safe_load((job_dir / "job.json").read_text(encoding="utf-8")) or {}
    flags = meta.get("flags") or {}
    cfg_dir = job_dir / "configs"

    # Point stadium_finder at this job's isolated YAML so E9 never mutates config/stadium_finder.yaml.
    sf_cfg = cfg_dir / "stadium_finder.yaml"
    if sf_cfg.is_file():
        stadium_finder.DEFAULT_STADIUM_FINDER_CONFIG = sf_cfg

    argv = [
        "run",
        str(job_dir / "videos"),
        "--calib",
        str(PROJECT_ROOT / "calib"),
        "--out",
        str(job_dir / "result"),
        "--selection",
        str(PROJECT_ROOT / "weights" / "selected.json"),
        "--dynamic-calibration",
        str(cfg_dir / "dynamic_calibration.yaml"),
        "--two-bey-tracking",
        str(PROJECT_ROOT / "config" / "two_bey_tracking.yaml"),
        "--identity",
        str(cfg_dir / "identity.yaml"),
        "--finish-fusion",
        str(cfg_dir / "finish_fusion.yaml"),
        "--stadium-keypoints",
    ]
    trt = PROJECT_ROOT / "weights" / "rfdetr-trt" / "manifest.json"
    if trt.is_file():
        argv.extend(["--trt-manifest", str(trt)])
    if not flags.get("vlm"):
        argv.append("--no-vlm")
    return int(cli_main(argv))


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m bxjudge.dispatch_runner <job_dir>")
    raise SystemExit(run_job(Path(sys.argv[1])))


if __name__ == "__main__":
    main()
