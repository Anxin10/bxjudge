"""Tests for scripts/colab dataset exclusion, leakage guard, policies, and notebook."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    path = ROOT / "scripts" / "colab" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


def _write_dummy_coco(root: Path, images: list[dict], prov_images: list[dict]) -> Path:
    (root / "annotations").mkdir(parents=True)
    for im in images:
        img_path = root / im["file_name"]
        img_path.parent.mkdir(parents=True, exist_ok=True)
        img_path.write_bytes(b"fake-jpeg")
    coco = {
        "categories": [
            {"id": 1, "name": "bey"},
            {"id": 2, "name": "bey_part"},
            {"id": 3, "name": "launcher"},
        ],
        "images": images,
        "annotations": [
            {
                "id": idx,
                "image_id": im["id"],
                "category_id": 1,
                "bbox": [1, 1, 10, 10],
            }
            for idx, im in enumerate(images, 1)
        ],
    }
    (root / "annotations" / "instances_train.json").write_text(json.dumps(coco))
    (root / "provenance.json").write_text(json.dumps({"images": prov_images}))
    return root


def test_default_acceptance_paths_cover_all_24_videos() -> None:
    exclude = _load_script("exclude_acceptance_videos.py")
    names = {p.name for p in exclude.default_acceptance_paths()}
    assert len(names) == 24
    assert "20261025_001046.mp4" in names
    assert "20261101_114513.mp4" in names
    assert "20261101_120009.mp4" in names
    assert "20261024_201331.mp4" in names


def test_exclude_removes_deleted_holdout_and_videos_txt_entries(tmp_path: Path) -> None:
    exclude = _load_script("exclude_acceptance_videos.py")
    # Pass paths pointing to non-existent files to prove exclusion works even when raw mp4s are missing.
    fake_paths = [tmp_path / p.name for p in exclude.default_acceptance_paths()]
    acc = exclude.acceptance_set(fake_paths)

    src = _write_dummy_coco(
        tmp_path / "src",
        images=[
            {
                "id": 1,
                "file_name": "images/train/keep.jpg",
                "width": 100,
                "height": 100,
                "video_id": "1111" * 16,
            },
            {
                "id": 2,
                "file_name": "images/train/holdout07_deleted.jpg",
                "width": 100,
                "height": 100,
                "video_id": "2222" * 16,
            },
            {
                "id": 3,
                "file_name": "images/train/holdout20_videos_txt.jpg",
                "width": 100,
                "height": 100,
                "video_id": "3333" * 16,
            },
        ],
        prov_images=[
            {
                "image_id": 1,
                "file_name": "images/train/keep.jpg",
                "video_id": "1111" * 16,
                "source_video": "/home/user/bx/videos/20261001/20261001_201622.mp4",
            },
            {
                "image_id": 2,
                "file_name": "images/train/holdout07_deleted.jpg",
                "video_id": "2222" * 16,
                "source_video": "/home/user/bx/videos/20261024/20261025_001046.mp4",
            },
            {
                "image_id": 3,
                "file_name": "images/train/holdout20_videos_txt.jpg",
                "video_id": "3333" * 16,
                "source_video": "/home/user/bx/videos/20261101/20261101_114513.mp4",
            },
        ],
    )
    dst = tmp_path / "dst"
    exclude.main(src, dst, acc=acc)

    train = json.loads((dst / "annotations" / "instances_train.json").read_text())
    assert [im["id"] for im in train["images"]] == [1]
    assert not (dst / "images/train/holdout07_deleted.jpg").exists()
    assert not (dst / "images/train/holdout20_videos_txt.jpg").exists()
    prov = json.loads((dst / "provenance.json").read_text())
    assert [im["image_id"] for im in prov["images"]] == [1]


def test_make_train_kit_leakage_catches_deleted_holdout_and_policies_validate(
    tmp_path: Path,
) -> None:
    exclude = _load_script("exclude_acceptance_videos.py")
    kit = _load_script("make_train_kit.py")
    acc = exclude.acceptance_set([tmp_path / p.name for p in exclude.default_acceptance_paths()])

    leaked_ds = _write_dummy_coco(
        tmp_path / "leaked",
        images=[
            {
                "id": 828,
                "file_name": "images/train/f120_000000342.jpg",
                "width": 100,
                "height": 100,
                "video_id": "bb373b20c06484803a25bd3045f2b2d204d234926edb880512e0092c8b03022c",
            }
        ],
        prov_images=[
            {
                "image_id": 828,
                "file_name": "images/train/f120_000000342.jpg",
                "video_id": "bb373b20c06484803a25bd3045f2b2d204d234926edb880512e0092c8b03022c",
                "source_video": "/home/user/bx/videos/20261024/20261025_001046.mp4",
            }
        ],
    )
    found, _ = kit.leakage({"clean.tar": leaked_ds}, acc=acc)
    assert any("20261025_001046.mp4" in item for item in found)

    cleaned_ds = tmp_path / "cleaned"
    exclude.main(leaked_ds, cleaned_ds, acc=acc)
    found_after, _ = kit.leakage({"clean.tar": cleaned_ds}, acc=acc)
    assert found_after == []

    from bxjudge.detector_config import load_training_policy

    out = tmp_path / "kit"
    kit.policies(out)
    for variant, expected_bs, expected_accum, expected_epochs in [
        ("nano-b8x2-e100", 8, 2, 100),
        ("nano-b8x2-e200", 8, 2, 200),
        ("nano-b16-e100", 16, 1, 100),
        ("nano-b16-e200", 16, 1, 200),
    ]:
        loaded = load_training_policy(out / "policies" / f"{variant}.yaml")
        assert loaded["epochs"] == expected_epochs
        assert loaded["rfdetr"]["fit"]["batch_size"] == expected_bs
        assert loaded["rfdetr"]["fit"]["grad_accum_steps"] == expected_accum


def test_colab_notebook_avoids_drive_symlinks_silent_tail_and_cu132_lockin() -> None:
    nb = json.loads((ROOT / "scripts/colab/train_rfdetr_colab.ipynb").read_text())
    sources = ["\n".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    joined = "\n\n".join(sources)

    # 1. No `rsync -a` (which enables -l symlinks and fails on Google Drive FUSE); must exclude dataset/ and periodic .ckpt bloat.
    assert "rsync -a " not in joined
    assert "rsync -rt" in joined
    assert 'exclude="dataset/"' in joined or "exclude='dataset/'" in joined
    assert "checkpoint_*.ckpt" in joined

    # 2. No `| tail -n` buffering that hides live epoch output and masks non-zero exit codes; raises on non-zero exit + --no-sync + Agg backend.
    assert "tail -n" not in joined
    assert "raise RuntimeError" in joined
    assert "'--no-sync'" in joined or "uv run --no-sync" in joined
    assert "'MPLBACKEND': 'Agg'" in joined or "MPLBACKEND=Agg" in joined

    # 3. Default variant is 40GB-safe b8x2 and CUDA fallback handles host drivers older than cu132.
    assert "VARIANT = 'nano-b8x2-e100'" in joined
    assert "PYTORCH_CUDA_ALLOC_CONF" in joined
    assert "torch.cuda.is_available()" in joined
    assert "download.pytorch.org/whl/" in joined


