"""Optional (1,2)/(3,4) anchor-pair + green-rail fallback for fit_from_keypoints."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import yaml

from bxjudge import stadium_finder as sf
from bxjudge.stadium_keypoints import FLIP_IDX, KEYPOINTS
from tests.test_stadium_finder import (
    _frame_for,
    similarity,
    synth_model,  # noqa: F401  (fixture)
    write_video,
    zone_error,
)
from tests.test_stadium_keypoints import (
    FAR,
    H_VIEW,
    _mask,
    _points,
    _ref,
    _turn,
)

CFG = Path("config/stadium_finder.yaml")


def _only(h: np.ndarray, keep: tuple[str, ...], **kw) -> np.ndarray:
    drop = [k for k in KEYPOINTS if k not in keep]
    return _points(h, drop=drop, **kw)


def test_default_off():
    cfg = sf.load_stadium_finder_config(CFG)
    assert cfg.keypoint_pair_rail_fallback_enabled is False


def test_old_config_without_key_still_loads(tmp_path):
    raw = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    raw.pop("keypoint_pair_rail_fallback_enabled", None)
    path = tmp_path / "sf.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    cfg = sf.load_stadium_finder_config(path)
    assert cfg.keypoint_pair_rail_fallback_enabled is False


@pytest.mark.parametrize("value", [1, 0, "true", None])
def test_invalid_config_value_rejected(tmp_path, value):
    raw = {
        **yaml.safe_load(CFG.read_text(encoding="utf-8")),
        "keypoint_pair_rail_fallback_enabled": value,
    }
    path = tmp_path / "sf.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        sf.load_stadium_finder_config(path)


def test_notch_pair_only_refused_when_disabled(synth_model):
    cfg, model = synth_model
    pts = _only(H_VIEW, ("notch_left", "notch_right"))
    assert sf.fit_from_keypoints(pts, _ref(model), _mask(H_VIEW), model, cfg) is None


def test_notch_pair_only_recovers_zones_when_enabled(synth_model):
    cfg, model = synth_model
    cfg_on = dataclasses.replace(cfg, keypoint_pair_rail_fallback_enabled=True)
    pts = _only(H_VIEW, ("notch_left", "notch_right"))
    fit = sf.fit_from_keypoints(pts, _ref(model), _mask(H_VIEW), model, cfg_on)
    assert fit is not None
    assert fit.keypoint_inliers == 2
    assert fit.keypoint_error_px <= cfg_on.keypoint_max_error_px
    assert zone_error(fit.homography, H_VIEW) < 5.0


def test_xtreme_pair_only_recovers_zones_when_enabled(synth_model):
    cfg, model = synth_model
    cfg_on = dataclasses.replace(cfg, keypoint_pair_rail_fallback_enabled=True)
    pts = _only(H_VIEW, ("xtreme_left", "xtreme_right"))
    fit = sf.fit_from_keypoints(pts, _ref(model), _mask(H_VIEW), model, cfg_on)
    assert fit is not None
    assert fit.keypoint_inliers == 2
    assert fit.keypoint_error_px <= cfg_on.keypoint_max_error_px
    assert zone_error(fit.homography, H_VIEW) < 5.0


def test_both_anchor_pairs_recover_zones_with_four_anchors(synth_model):
    cfg, model = synth_model
    cfg_on = dataclasses.replace(cfg, keypoint_pair_rail_fallback_enabled=True)
    pts = _only(H_VIEW, ("notch_left", "notch_right", "xtreme_left", "xtreme_right"))
    fit = sf.fit_from_keypoints(pts, _ref(model), _mask(H_VIEW), model, cfg_on)
    assert fit is not None
    assert fit.keypoint_inliers == 4
    assert fit.keypoint_error_px <= cfg_on.keypoint_max_error_px
    assert zone_error(fit.homography, H_VIEW) < 5.0


def test_near_only_points_with_notch_pair_recover_zones(synth_model):
    cfg, model = synth_model
    cfg_on = dataclasses.replace(cfg, keypoint_pair_rail_fallback_enabled=True)
    pts = _points(H_VIEW, drop=FAR)
    fit = sf.fit_from_keypoints(pts, _ref(model), _mask(H_VIEW), model, cfg_on)
    assert fit is not None
    assert fit.keypoint_inliers == 2
    assert zone_error(fit.homography, H_VIEW) < 5.0


@pytest.mark.parametrize("rot_deg", [35, 90, 180])
@pytest.mark.parametrize("pair", [("notch_left", "notch_right"), ("xtreme_left", "xtreme_right")],
                         ids=["12", "34"])
def test_rotated_views_recover_from_anchor_pair(synth_model, rot_deg, pair):
    cfg, model = synth_model
    cfg_on = dataclasses.replace(cfg, keypoint_pair_rail_fallback_enabled=True)
    h = similarity(rot_deg=rot_deg, scale=0.6, shift=(10, -10))
    fit = sf.fit_from_keypoints(_only(h, pair), _ref(model), _mask(h), model, cfg_on)
    assert fit is not None
    assert zone_error(fit.homography, h) < 3.0


# --------------------------------------------------------------------------- adversarial safety
@pytest.mark.parametrize("pair", [("notch_left", "notch_right"), ("xtreme_left", "xtreme_right")],
                         ids=["12", "34"])
def test_turned_180_anchor_pair_is_refused(synth_model, pair):
    cfg, model = synth_model
    cfg_on = dataclasses.replace(cfg, keypoint_pair_rail_fallback_enabled=True)
    pts = _only(H_VIEW @ _turn(model), pair)
    assert sf.fit_from_keypoints(pts, _ref(model), _mask(H_VIEW), model, cfg_on) is None


@pytest.mark.parametrize("pair", [("notch_left", "notch_right"), ("xtreme_left", "xtreme_right")],
                         ids=["12", "34"])
def test_mirrored_anchor_pair_is_refused(synth_model, pair):
    cfg, model = synth_model
    cfg_on = dataclasses.replace(cfg, keypoint_pair_rail_fallback_enabled=True)
    pts = _only(H_VIEW, pair)[list(FLIP_IDX)]
    assert sf.fit_from_keypoints(pts, _ref(model), _mask(H_VIEW), model, cfg_on) is None


@pytest.mark.parametrize("pair", [("notch_left", "notch_right"), ("xtreme_left", "xtreme_right")],
                         ids=["12", "34"])
def test_shifted_anchor_pair_is_refused(synth_model, pair):
    cfg, model = synth_model
    cfg_on = dataclasses.replace(cfg, keypoint_pair_rail_fallback_enabled=True)
    pts = _only(H_VIEW, pair, move={k: (45.0, 0.0) for k in pair})
    assert sf.fit_from_keypoints(pts, _ref(model), _mask(H_VIEW), model, cfg_on) is None


def test_contradicting_anchor_pairs_are_refused(synth_model):
    cfg, model = synth_model
    cfg_on = dataclasses.replace(cfg, keypoint_pair_rail_fallback_enabled=True)
    pts = _only(
        H_VIEW,
        ("notch_left", "notch_right", "xtreme_left", "xtreme_right"),
        move={"xtreme_left": (60.0, 0.0), "xtreme_right": (60.0, 0.0)},
    )
    assert sf.fit_from_keypoints(pts, _ref(model), _mask(H_VIEW), model, cfg_on) is None


@pytest.mark.parametrize("pair", [("notch_left", "notch_right"), ("xtreme_left", "xtreme_right")],
                         ids=["12", "34"])
def test_ambiguous_partial_rail_is_refused(synth_model, pair):
    cfg, model = synth_model
    cfg_on = dataclasses.replace(cfg, keypoint_pair_rail_fallback_enabled=True)
    both = np.maximum(_mask(H_VIEW), _mask(H_VIEW @ _turn(model)))
    both[:, 650:] = 0
    for h in (H_VIEW, H_VIEW @ _turn(model)):
        assert sf.fit_from_keypoints(_only(h, pair), _ref(model), both, model, cfg_on) is None


def test_tilted_full_keypoints_rail_veto_is_not_bypassed_by_fallback(synth_model):
    cfg, model = synth_model
    cfg_on = dataclasses.replace(cfg, keypoint_pair_rail_fallback_enabled=True)
    cx, cy = model.rail.mean(0)
    t = np.array([[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]])
    tilted = H_VIEW @ t @ np.array([[1.0, 0, 0], [0, 1.0, 0], [0.0003, 0, 1.0]]) @ np.linalg.inv(t)
    assert sf.fit_from_keypoints(_points(tilted), _ref(model), _mask(H_VIEW), model, cfg_on) is None


@pytest.mark.parametrize(
    "keep",
    [
        ("notch_left",),
        ("notch_left", "xtreme_left"),
        tuple(k for k in KEYPOINTS if "right" not in k),
    ],
    ids=["single-point", "non-pair-13", "one-sided-left"],
)
def test_incomplete_or_non_anchor_points_are_refused(synth_model, keep):
    cfg, model = synth_model
    cfg_on = dataclasses.replace(cfg, keypoint_pair_rail_fallback_enabled=True)
    assert sf.fit_from_keypoints(_only(H_VIEW, keep), _ref(model), _mask(H_VIEW), model, cfg_on) is None


def test_collapsed_anchor_pair_is_refused(synth_model):
    cfg, model = synth_model
    cfg_on = dataclasses.replace(cfg, keypoint_pair_rail_fallback_enabled=True)
    pts = _only(H_VIEW, ("notch_left", "notch_right"))
    pts[1, :2] = pts[0, :2]  # identical coordinates
    assert sf.fit_from_keypoints(pts, _ref(model), _mask(H_VIEW), model, cfg_on) is None


# --------------------------------------------------------------------------- find_stadium
class _SeqFinder:
    def __init__(self, seq: list[np.ndarray | None], reference):
        self.seq = seq
        self.reference = reference
        self.calls = 0

    def predict(self, frame):
        i = min(self.calls, len(self.seq) - 1)
        self.calls += 1
        p = self.seq[i]
        return None if p is None else p.copy()


def test_find_stadium_recovers_with_two_agreeing_pair_rail_frames(tmp_path, synth_model):
    cfg, model = synth_model
    cfg_on = dataclasses.replace(cfg, keypoint_pair_rail_fallback_enabled=True)
    clip = write_video(tmp_path / "pair_only.mp4", [_frame_for(H_VIEW)] * 60)
    finder = _SeqFinder([_only(H_VIEW, ("notch_left", "notch_right"))], _ref(model))
    found = sf.find_stadium(clip, model, cfg_on, keypoints=finder)
    assert found is not None
    assert found.method == "keypoints"
    assert found.agreeing_frames >= 2
    assert found.fit.keypoint_inliers == 2
    assert zone_error(found.fit.homography, H_VIEW) < 5.0


def test_find_stadium_prefers_full_keypoint_fit_over_pair_rail_fallback(tmp_path, synth_model):
    cfg, model = synth_model
    cfg_on = dataclasses.replace(cfg, keypoint_pair_rail_fallback_enabled=True)
    rng = np.random.default_rng(7)
    noisy_full = _points(H_VIEW)
    noisy_full[:, :2] += rng.normal(0.0, 4.0, (10, 2))
    exact_pair = _only(H_VIEW, ("notch_left", "notch_right"))
    clip = write_video(tmp_path / "mixed.mp4", [_frame_for(H_VIEW)] * 60)
    finder = _SeqFinder([noisy_full, exact_pair], _ref(model))
    found = sf.find_stadium(clip, model, cfg_on, keypoints=finder)
    assert found is not None
    assert found.method == "keypoints"
    assert found.fit.keypoint_inliers >= cfg_on.keypoint_min_inliers
