"""E4c: a stop needs competitor-strict stillness or evidence that the top fell over."""

import pytest

from bxjudge.config import load_thresholds
from bxjudge.finish import load_finish_fusion_config, stop_frame, tilt_gate
from bxjudge.types import Detection, Track

FPS = 120.0
H = 1080.0
BASE = {"enabled": True, "still_frames": 12, "still_moving_px": 3.8,
        "still_max_rot_rate_deg": 0.3, "still_min_laplacian_var": 80.0}
GATE = {"tilt_gate_enabled": True, "tilt_gate_strict_still_px_s": 30.0,
        "tilt_gate_strict_still_activity": 1.0, "tilt_gate_reference_height_px": 1080.0,
        "tilt_gate_window_s": 1.0, "tilt_gate_baseline_s": 2.0,
        "tilt_gate_shape_change": 0.25, "tilt_gate_shape_min_s": 0.05}
STOP = 400  # the slow phase starts here (3.3 s of fast orbit before it)


def _track(drift_px, tilt_from=None, aspect=1.4):
    """Fast motion until STOP, then `drift_px` per frame back and forth in place;
    the box stretches from `tilt_from`."""
    dets = []
    x = 100.0
    for f in range(600):
        x += 10.0 if f < STOP else drift_px * (1 if f % 2 else -1)
        w = h = 40.0
        if tilt_from is not None and f >= tilt_from:
            w, h = 40.0 * aspect, 40.0 / aspect
        dets.append(Detection(frame=f, cls="bey", box=(x - w / 2, 300 - h / 2, x + w / 2, 300 + h / 2), score=0.9))
    return Track(track_id=1, cls="bey", dets=dets)


def _run(track, activity_value, gate=True, **extra):
    frames = range(600)
    fusion = {**BASE, **(GATE if gate else {}), **extra}
    return stop_frame(track, {f: activity_value for f in frames}, {f: 0.0 for f in frames}, "right",
                      load_thresholds(), laplacian={f: 150.0 for f in frames}, fusion=fusion,
                      fps=FPS, frame_height=H)


def test_gate_default_off_in_shipped_configs():
    for name in ("config/finish_fusion.yaml", "config/finish_fusion_enabled.yaml"):
        policy = load_finish_fusion_config(name)
        assert policy["tilt_gate_enabled"] is False
        assert tilt_gate(policy) is None
        assert tilt_gate({**policy, "tilt_gate_enabled": True}) is not None  # shipped values are valid


def test_gate_off_keeps_slow_upright_drift_as_stop():
    assert _run(_track(drift_px=2.0), activity_value=8.0, gate=False) == (STOP, "still")


def test_gate_rejects_slow_upright_drift():
    # 2 px/frame at 120 FPS is 240 px/s: still spinning by the ihsan threshold, and no fall.
    assert _run(_track(drift_px=2.0), activity_value=8.0) == (None, None)


def test_wobbling_in_place_is_not_strictly_still():
    # Net displacement is ~0, but each frame still moves 2 px: the top is spinning.
    assert _run(_track(drift_px=2.0), activity_value=0.5) == (None, None)


def test_gate_keeps_strictly_still_top():
    assert _run(_track(drift_px=0.0), activity_value=0.5) == (STOP, "still")


def test_strict_stillness_needs_low_frame_difference_too():
    assert _run(_track(drift_px=0.0), activity_value=8.0) == (None, None)


def test_gate_keeps_stop_after_a_fall():
    track = _track(drift_px=2.0, tilt_from=STOP - 60)  # tipped over 0.5 s before the stop
    assert _run(track, activity_value=8.0) == (STOP, "still")


def test_fall_long_before_the_window_is_not_evidence():
    track = _track(drift_px=2.0, tilt_from=STOP - 300)  # shape change is inside the baseline
    assert _run(track, activity_value=8.0) == (None, None)


def test_threshold_scales_with_frame_height():
    # 0.2 px/frame at 120 FPS is 24 px/s at 1080 px, but 72 px/s on a 360 px frame.
    frames = range(600)
    track = _track(drift_px=0.2)
    kwargs = dict(laplacian={f: 150.0 for f in frames}, fusion={**BASE, **GATE}, fps=FPS)
    args = (track, {f: 0.5 for f in frames}, {f: 0.0 for f in frames}, "right", load_thresholds())
    assert stop_frame(*args, frame_height=1080.0, **kwargs) == (STOP, "still")
    assert stop_frame(*args, frame_height=360.0, **kwargs) == (None, None)


@pytest.mark.parametrize("extra", [
    {"tilt_gate_enabled": 1},
    {"tilt_gate_shape_change": 0},
    {"tilt_gate_window_s": -1.0},
    {"tilt_gate_strict_still_px_s": "30"},
    {"tilt_gate_baseline_s": float("nan")},
])
def test_gate_rejects_invalid_config(extra):
    with pytest.raises(ValueError):
        _run(_track(drift_px=0.0), activity_value=0.5, **extra)


def test_gate_needs_fps_and_frame_height():
    frames = range(600)
    with pytest.raises(ValueError):
        stop_frame(_track(drift_px=0.0), {f: 0.5 for f in frames}, {f: 0.0 for f in frames}, "right",
                   load_thresholds(), laplacian={f: 150.0 for f in frames}, fusion={**BASE, **GATE})
