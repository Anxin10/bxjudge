"""Write train_rfdetr_colab.ipynb next to this script (run after editing the cells)."""

from __future__ import annotations

import json
from pathlib import Path

CELLS = [
    (
        "markdown",
        """# BXJudge RF-DETR training on Colab (A100)

Private Drive only. Upload the whole kit folder from `make_train_kit.py` to
`MyDrive/bxjudge-colab/kit/` first.

1. Runtime > Change runtime type > **A100 GPU**, then run all cells.
2. Pick the variant in the **Variant** cell:
   - `nano-b8x2-e100` (default, safe on 40 GB A100: `batch_size=8, grad_accum_steps=2` = effective batch 16, 100 epochs)
   - `nano-b8x2-e200` (same safe batch 8 x 2, 200 epochs)
   - `nano-b16-e100` / `nano-b16-e200` (unaccumulated batch 16; use on 80 GB A100 or for VRAM benchmarking)
3. The run is mirrored to `MyDrive/bxjudge-colab/runs/<variant>/` every 10 minutes
   (skipping dataset symlinks and periodic 519 MB `.ckpt` snapshots) and once more at the end.
4. Evaluate and accept on the local machine; this notebook never touches
   `weights/selected.json`.""",
    ),
    (
        "code",
        """!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
!nvidia-smi | head -n 4""",
    ),
    (
        "code",
        """from google.colab import drive
drive.mount('/content/drive')
import hashlib, json, os, pathlib, re, subprocess
KIT = '/content/drive/MyDrive/bxjudge-colab/kit'
if not os.path.exists(f'{KIT}/MANIFEST.json') and os.path.exists(f'{KIT}/bxjudge-train-kit/MANIFEST.json'):
    KIT = f'{KIT}/bxjudge-train-kit'
RUNS = '/content/drive/MyDrive/bxjudge-colab/runs'
WORK = '/content/work'
manifest = json.load(open(f'{KIT}/MANIFEST.json'))
print('KIT:', KIT)
print('commit', manifest['git_commit'], '| leakage check', manifest['leakage_check'])""",
    ),
    (
        "code",
        """# Verify the upload, then unpack to fast local disk.
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

bad = [n for n, m in manifest['files'].items() if not n.endswith('.ipynb') and sha(f'{KIT}/{n}') != m['sha256']]
assert not bad, f'upload damaged: {bad}'
os.makedirs(f'{WORK}/bxjudge', exist_ok=True)
!tar xzf "{KIT}/bxjudge-src.tar.gz" -C "{WORK}/bxjudge"
!rm -rf "{WORK}/bxjudge/data/dataset-v7-120fps-clean-20261129" "{WORK}/bxjudge/colab-policies"
!tar xf "{KIT}/dataset-v7-120fps-clean.tar" -C "{WORK}/bxjudge"
!cp -r "{KIT}/policies" "{WORK}/bxjudge/colab-policies"
!ls "{WORK}/bxjudge/data" "{WORK}/bxjudge/colab-policies" """,
    ),
    (
        "code",
        """# Locked environment (Python 3.12 from uv.lock, with automatic fallback if Colab driver < CUDA 13.2).
%cd /content/work/bxjudge
!pip -q install uv
!uv python install 3.12 -q
!uv sync --frozen --python 3.12 -q

chk = subprocess.run(
    ['uv', 'run', '--no-sync', 'python', '-c', 'import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)'],
    capture_output=True, text=True,
)
if chk.returncode != 0:
    smi = subprocess.run(['nvidia-smi'], capture_output=True, text=True, check=True).stdout
    m = re.search(r'CUDA Version:\\s*(\\d+)\\.(\\d+)', smi)
    host_ver = (int(m.group(1)), int(m.group(2))) if m else (12, 4)
    for req, tag in [((13, 0), 'cu130'), ((12, 8), 'cu128'), ((12, 6), 'cu126'), ((12, 4), 'cu124'), ((12, 1), 'cu121')]:
        if host_ver < req:
            continue
        print(f'uv.lock cu132 incompatible with host CUDA {host_ver[0]}.{host_ver[1]}; trying {tag}...')
        res = subprocess.run([
            'uv', 'pip', 'install', '--python', '.venv/bin/python', '--reinstall',
            'torch', 'torchvision', '--index-url', f'https://download.pytorch.org/whl/{tag}',
        ])
        if res.returncode == 0:
            ok = subprocess.run(
                ['uv', 'run', '--no-sync', 'python', '-c', 'import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)'],
            )
            if ok.returncode == 0:
                break

!uv run --no-sync python -c "import torch, rfdetr; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.__version__, '|', torch.cuda.get_device_name(0))" """,
    ),
    (
        "code",
        """# Variant
VARIANT = 'nano-b8x2-e100'   # 'nano-b8x2-e200', or 'nano-b16-e100' / 'nano-b16-e200'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
OUT = f'{WORK}/bxjudge/runs/{VARIANT}'
MIRROR = f'{RUNS}/{VARIANT}'
os.makedirs(MIRROR, exist_ok=True)
assert not os.path.exists(OUT), f'run folder exists ({OUT}): pick a new VARIANT or delete it'""",
    ),
    (
        "code",
        """# Mirror the run folder to Drive every 10 minutes while training (Drive FUSE has no symlink support).
prev_mirror = globals().get('mirror')
if prev_mirror is not None and prev_mirror.poll() is None:
    prev_mirror.terminate()
    prev_mirror.wait()

RSYNC_EXCLUDES = '--exclude="dataset/" --exclude="fit/checkpoint_*.ckpt" --exclude="*.tmp"'
mirror = subprocess.Popen([
    'bash', '-c',
    f'while true; do sleep 600; if [ -d "{OUT}" ]; then rsync -rt {RSYNC_EXCLUDES} "{OUT}/" "{MIRROR}/"; fi; done',
])
print('mirror pid', mirror.pid)""",
    ),
    (
        "code",
        """%%time
import shutil
shutil.rmtree(OUT, ignore_errors=True)
env = {**os.environ, 'MPLBACKEND': 'Agg', 'PYTHONUNBUFFERED': '1'}
cmd = [
    'uv', 'run', '--no-sync', 'python', '-m', 'bxjudge.cli', 'train',
    '--kind', 'rfdetr',
    '--dataset', 'data/dataset-v7-120fps-clean-20261129',
    '--out', OUT,
    '--training-policy', f'colab-policies/{VARIANT}.yaml',
]
with open(f'{MIRROR}/train.log', 'w') as logf:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    for line in proc.stdout:
        print(line, end='', flush=True)
        logf.write(line)
        logf.flush()
    rc = proc.wait()
if rc != 0:
    raise RuntimeError(f'training failed with exit code {rc}; see output above')""",
    ),
    (
        "code",
        """# Final copy to Drive (remove periodic/resume .ckpt bloat once training.json is complete).
if mirror.poll() is None:
    mirror.terminate()
    mirror.wait()
!rsync -rt --exclude="dataset/" --exclude="fit/checkpoint_*.ckpt" --exclude="fit/last.ckpt" --exclude="*.tmp" "{OUT}/" "{MIRROR}/"
!rm -f "{MIRROR}/fit/last.ckpt"
!ls -lh "{MIRROR}" "{MIRROR}/fit"
print(open(f'{MIRROR}/training.json').read()[:1500])""",
    ),
]


def cell(kind: str, text: str) -> dict:
    lines = text.strip().splitlines(keepends=True)
    base: dict = {"cell_type": kind, "metadata": {}, "source": lines}
    if kind == "code":
        base.update(execution_count=None, outputs=[])
    return base


def main() -> Path:
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "A100", "machine_shape": "hm"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
        },
        "cells": [cell(k, t) for k, t in CELLS],
    }
    out = Path(__file__).with_name("train_rfdetr_colab.ipynb")
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print("wrote", out)
    return out


if __name__ == "__main__":
    main()
