"""
tests/test_perception.py
------------------------
Stage 2 unit and integration tests for `perception/`:
- LAB-space CLAHE lighting normalization & lighting_quality metric
- 15%-padded PIL.Image cropping & roll alignment (plus ViT non-PIL guard)
- 3D head-pose decomposition & >25 deg look-away attention drop
- 5-second sliding-window EMA temporal smoothing
- Zero-face fallback (`confidence == 0.0` + neutral affect vector)
"""

from dataclasses import dataclass
import math
import os
import sys

import cv2
import numpy as np
from PIL import Image
import pytest

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if WORKSPACE_DIR not in sys.path:
    sys.path.insert(0, WORKSPACE_DIR)

from core.constants import IDX_ANG, IDX_HAP, IDX_NEU, _NEUTRAL_VEC
from perception.preprocess import (
    TemporalEmotionSmoother,
    _safe_vec,
    apply_clahe_lab,
    compute_lighting_quality,
    crop_and_align_face,
)
from perception.vision_pipeline import (
    VisionPerceptionPipeline,
    classify_face_crop,
    compute_attention_score,
    compute_visual_confidence,
    parse_head_pose_from_matrix,
)


@dataclass
class _MockLandmark:
    x: float
    y: float
    z: float = 0.0


def _euler_to_matrix4x4(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    y, p, r = map(math.radians, (yaw_deg, pitch_deg, roll_deg))
    ry = np.array(
        [[math.cos(y), 0.0, math.sin(y)], [0.0, 1.0, 0.0], [-math.sin(y), 0.0, math.cos(y)]],
        dtype=np.float64,
    )
    rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(p), -math.sin(p)], [0.0, math.sin(p), math.cos(p)]],
        dtype=np.float64,
    )
    rz = np.array(
        [[math.cos(r), -math.sin(r), 0.0], [math.sin(r), math.cos(r), 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = ry @ rx @ rz
    mat[:3, 3] = [0.0, 0.0, -45.0]
    return mat


def test_clahe_lab_enhances_dim_frame_contrast():
    # Create a dim low-contrast textured BGR image (pixel range 12..42)
    rng = np.random.default_rng(42)
    base = np.linspace(12, 42, 320, dtype=np.float32)[None, :]
    dim_gray = np.clip(base + rng.normal(0, 2.0, (240, 320)), 5, 50).astype(np.uint8)
    dim_bgr = cv2.merge([dim_gray, dim_gray, dim_gray])

    enhanced = apply_clahe_lab(dim_bgr)
    assert enhanced.shape == dim_bgr.shape
    assert enhanced.dtype == np.uint8

    l_before = cv2.cvtColor(dim_bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
    l_after = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)[:, :, 0]
    assert float(np.std(l_after)) > float(np.std(l_before))


def test_lighting_quality_bounds_and_ranking():
    # Pitch-dark blurry image vs well-lit sharp checkerboard
    dark_blurry = np.full((240, 320, 3), 8, dtype=np.uint8)

    grid = ((np.indices((240, 320)).sum(axis=0) // 16) % 2).astype(np.uint8)
    sharp_gray = np.where(grid == 1, 165, 95).astype(np.uint8)
    sharp_well_lit = cv2.merge([sharp_gray, sharp_gray, sharp_gray])

    q_dark = compute_lighting_quality(dark_blurry)
    q_good = compute_lighting_quality(sharp_well_lit)

    assert 0.0 <= q_dark <= 1.0
    assert 0.0 <= q_good <= 1.0
    assert q_good > q_dark + 0.4


def test_pil_cropping_with_15_percent_padding_and_vit_guard():
    frame = np.full((300, 400, 3), 120, dtype=np.uint8)
    # Normalized landmarks spanning x in [0.30, 0.70] (120..280, w=160)
    # and y in [0.30, 0.70] (90..210, h=120)
    landmarks = [
        _MockLandmark(0.30, 0.30),
        _MockLandmark(0.70, 0.30),
        _MockLandmark(0.30, 0.70),
        _MockLandmark(0.70, 0.70),
    ]
    pil_crop, bbox = crop_and_align_face(
        frame, landmarks=landmarks, padding=0.15, roll_deg=8.0, target_size=(224, 224)
    )

    assert isinstance(pil_crop, Image.Image)
    assert pil_crop.size == (224, 224)
    # 15% of 160 = 24 -> [96, 304]; 15% of 120 = 18 -> [72, 228]
    assert bbox == (96, 72, 304, 228)

    # Guardrail: classify_face_crop MUST reject raw uncropped NumPy frames
    with pytest.raises(TypeError):
        classify_face_crop(frame, vision_pipe=lambda x: [])


@pytest.mark.parametrize(
    "expected_angles",
    [
        (0.0, 0.0, 0.0),
        (22.5, -14.0, 9.5),
        (-34.0, 18.0, -11.0),
    ],
)
def test_head_pose_parsing_and_attention_drop(expected_angles):
    ey, ep, er = expected_angles
    mat = _euler_to_matrix4x4(ey, ep, er)
    yaw, pitch, roll = parse_head_pose_from_matrix(mat)

    assert yaw == pytest.approx(ey, abs=1e-3)
    assert pitch == pytest.approx(ep, abs=1e-3)
    assert roll == pytest.approx(er, abs=1e-3)

    # Attention drops sharply when user looks away > 25 degrees
    att_frontal = compute_attention_score(yaw_deg=6.0, pitch_deg=-5.0)
    att_lookaway_yaw = compute_attention_score(yaw_deg=35.0, pitch_deg=0.0)
    att_lookaway_pitch = compute_attention_score(yaw_deg=0.0, pitch_deg=-32.0)

    assert att_frontal == pytest.approx(1.0)
    assert att_lookaway_yaw < 0.45
    assert att_lookaway_pitch < 0.45
    assert compute_visual_confidence(True, 0.9, att_frontal) > compute_visual_confidence(
        True, 0.9, att_lookaway_yaw
    )


def test_temporal_smoothing_5s_ema_eliminates_single_frame_jitter():
    smoother = TemporalEmotionSmoother(window_seconds=5.0, alpha=0.30)

    neutral = np.zeros(7, dtype="float32")
    neutral[IDX_NEU] = 1.0
    angry_spike = np.zeros(7, dtype="float32")
    angry_spike[IDX_ANG] = 1.0
    happy = np.zeros(7, dtype="float32")
    happy[IDX_HAP] = 1.0

    for step in range(4):
        smoother.update(neutral, timestamp=step * 0.5)

    # Single-frame Angry jitter at t=2.0s must not hijack dominant Neutral state
    after_spike = smoother.update(angry_spike, timestamp=2.0)
    assert float(after_spike.sum()) == pytest.approx(1.0, abs=1e-5)
    assert after_spike[IDX_NEU] > after_spike[IDX_ANG]

    # Advance past the 5-second window (t=8.0s > 2.0s + 5.0s): prior Neutral/Angry expire
    after_window = smoother.update(happy, timestamp=8.0)
    assert float(after_window.sum()) == pytest.approx(1.0, abs=1e-5)
    assert int(np.argmax(after_window)) == IDX_HAP


def test_zero_face_fallback_returns_neutral_and_zero_confidence():
    # Stub vision_pipe ensures ViT is never invoked when zero faces are present
    called = {"count": 0}

    def _stub_vit(_img):
        called["count"] += 1
        return [{"label": "happy", "score": 0.99}]

    pipeline = VisionPerceptionPipeline(
        vision_pipe=_stub_vit,
        enable_background_vit=False,
    )
    try:
        blank_frame = np.full((360, 480, 3), 64, dtype=np.uint8)
        annotated, telemetry = pipeline.process_frame(
            blank_frame, draw_overlay=True, sync_vit=True
        )

        assert annotated.shape == blank_frame.shape
        assert telemetry.face_detected is False
        assert telemetry.confidence == 0.0
        assert telemetry.attention_score == 0.0
        assert telemetry.face_crop is None
        assert telemetry.dominant_emotion == "Neutral"
        assert np.allclose(
            telemetry.emotion_vec, _safe_vec(_NEUTRAL_VEC), atol=1e-5
        )
        assert called["count"] == 0, "ViT must not run when no face crop exists"
    finally:
        pipeline.close()
