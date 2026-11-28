"""Build the Colab detector-training kit for upload to the user's private Google Drive.

usage: python3 scripts/colab/make_train_kit.py OUT_DIR [--ref main]

Writes into OUT_DIR:
  bxjudge-src.tar.gz           git archive of REF (code + config + uv.lock, no data/runs)
  dataset-v7-120fps-clean.tar  data/dataset-v7-120fps-clean-20261129 (acceptance videos removed)
  policies/*.yaml              Colab training variants (explicit --training-policy files)
  train_rfdetr_colab.ipynb     the notebook
  MANIFEST.json                sizes, sha256 and the leakage check result

Refuses to write the kit if any holdout-21 or identity-test video appears in the
datasets (its sha256 OR basename anywhere in their JSON): those videos are acceptance-only.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from exclude_acceptance_videos import AcceptanceSet, acceptance_set, sha256_file  # noqa: E402

ROOT = SCRIPT_DIR.parents[1]
DATASETS = {
    "dataset-v7-120fps-clean.tar": ROOT / "data/dataset-v7-120fps-clean-20261129",
}
# Colab A100 variants of the production RF-DETR Nano policy:
# - nano-b8x2-*: safe default for standard 40 GB A100 (effective batch 16 without OOM under
#   1280 + expanded multi-scale up to 1440x1440).
# - nano-b16-*: unaccumulated batch 16 option (best for 80 GB A100 or memory benchmark).
VARIANTS: dict[str, dict[str, int]] = {
    "nano-b8x2-e100": {"epochs": 100, "batch_size": 8, "grad_accum_steps": 2},
    "nano-b8x2-e200": {"epochs": 200, "batch_size": 8, "grad_accum_steps": 2},
    "nano-b16-e100": {"epochs": 100, "batch_size": 16, "grad_accum_steps": 1},
    "nano-b16-e200": {"epochs": 200, "batch_size": 16, "grad_accum_steps": 1},
}


def _display_path(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def leakage(
    datasets: dict[str, Path],
    *,
    acc: AcceptanceSet | None = None,
) -> tuple[list[str], dict[str, int]]:
    active_acc = acceptance_set() if acc is None else acc
    found: list[str] = []
    for folder in datasets.values():
        for js in sorted(folder.rglob("*.json")):
            text = js.read_text(encoding="utf-8", errors="ignore")
            if js.name == "provenance.json":
                data = json.loads(text)
                data.pop("acceptance_exclusion", None)
                text = json.dumps(data)
            label = _display_path(js)
            hits = {
                name
                for h, name in active_acc.hashes.items()
                if h in text
            } | {
                name
                for name in active_acc.names
                if name in text
            }
            found.extend(f"{name} in {label}" for name in sorted(hits))
    stats = {
        "acceptance_videos_hashed": len(active_acc.hashes),
        "acceptance_video_names": len(active_acc.names),
        "found_in_datasets": len(found),
    }
    return found, stats


def policies(out: Path) -> None:
    base = yaml.safe_load((ROOT / "config/detection.yaml").read_text())["training"]
    (out / "policies").mkdir(parents=True, exist_ok=True)
    for name, spec in VARIANTS.items():
        t = copy.deepcopy(base)
        t["policy"] = "production"
        t["epochs"] = spec["epochs"]
        bs, accum = spec["batch_size"], spec["grad_accum_steps"]
        t["rfdetr"]["fit"].update(
            batch_size=bs,
            grad_accum_steps=accum,
            num_workers=8,
        )
        (out / "policies" / f"{name}.yaml").write_text(
            f"# Colab A100 variant {name}: production Nano policy, batch {bs} x {accum} (3090: 2 x 8).\n"
            + yaml.safe_dump({"training": t}, sort_keys=False, allow_unicode=True)
        )


def _build_into(stage: Path, ref: str, leak_stats: dict[str, int]) -> dict:
    stage.mkdir(parents=True, exist_ok=True)
    src = stage / "bxjudge-src.tar.gz"
    subprocess.run(
        ["git", "-C", str(ROOT), "archive", "--format=tar.gz", "-o", str(src), ref],
        check=True,
    )
    for name, folder in DATASETS.items():
        with tarfile.open(stage / name, "w") as tar:
            tar.add(folder, arcname=f"data/{folder.name}")
    policies(stage)
    shutil.copyfile(SCRIPT_DIR / "train_rfdetr_colab.ipynb", stage / "train_rfdetr_colab.ipynb")
    files = sorted(p for p in stage.rglob("*") if p.is_file() and p.name != "MANIFEST.json")
    manifest = {
        "git_ref": ref,
        "git_commit": subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", ref],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip(),
        "leakage_check": leak_stats,
        "files": {
            str(p.relative_to(stage)): {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
            for p in files
        },
    }
    (stage / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--ref", default="main")
    args = ap.parse_args(argv)
    found, leak_stats = leakage(DATASETS)
    if found:
        print("REFUSED: acceptance videos found in training data:\n  " + "\n  ".join(found))
        return 2
    out = args.out.resolve()
    # Stage on native Linux ext4 first if target is on /mnt/* (avoids slow 9P random I/O).
    if str(out).startswith("/mnt/"):
        with tempfile.TemporaryDirectory(prefix="bxjudge-kit-") as tmp:
            stage = Path(tmp)
            manifest = _build_into(stage, args.ref, leak_stats)
            if out.exists():
                shutil.rmtree(out)
            shutil.copytree(stage, out)
    else:
        if out.exists():
            shutil.rmtree(out)
        manifest = _build_into(out, args.ref, leak_stats)

    print(json.dumps({k: manifest[k] for k in ("git_commit", "leakage_check")}, indent=2))
    for name, meta in manifest["files"].items():
        print(f"{meta['bytes'] / 1e6:9.1f} MB  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
