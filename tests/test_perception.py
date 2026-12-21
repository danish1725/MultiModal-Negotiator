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
import requests

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if WORKSPACE_DIR not in sys.path:
    sys.path.insert(0, WORKSPACE_DIR)

from core.constants import IDX_ANG, IDX_HAP, IDX_NEU, _NEUTRAL_VEC
from core.fusion import fuse_affect
from perception.preprocess import (
    TemporalEmotionSmoother,
    _safe_vec,
    apply_clahe_lab,
    compute_lighting_quality,
    crop_and_align_face,
    downscale_for_analysis,
)
from perception.vision_pipeline import (
    RollingRateCounter,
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


def _build_well_lit_test_frame(width: int = 640, height: int = 480) -> np.ndarray:
    grid = ((np.indices((height, width)).sum(axis=0) // 16) % 2).astype(np.uint8)
    gray = np.where(grid == 1, 160, 105).astype(np.uint8)
    return cv2.merge([gray, gray, gray])


def _build_fake_face_detection_result():
    @dataclass
    class _FakeDetectionResult:
        face_landmarks: list
        facial_transformation_matrixes: list

    # 478 normalized landmarks centered in [0.32..0.68] with frontal pose matrix
    lms = [
        _MockLandmark(0.32 + 0.36 * ((i % 20) / 19.0), 0.28 + 0.44 * ((i % 24) / 23.0))
        for i in range(478)
    ]
    lms[33] = _MockLandmark(0.42, 0.42)
    lms[263] = _MockLandmark(0.58, 0.42)
    lms[1] = _MockLandmark(0.50, 0.50)
    frontal_mat = _euler_to_matrix4x4(4.0, -3.0, 1.0)
    return _FakeDetectionResult(
        face_landmarks=[lms],
        facial_transformation_matrixes=[frontal_mat],
    )


class _MockHTTPResponse:
    def __init__(self, status_code: int = 200, json_data=None):
        self.status_code = status_code
        self._json_data = json_data

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        if isinstance(self._json_data, Exception):
            raise self._json_data
        return self._json_data


def test_remote_vit_success_updates_smoother_and_skips_local_model(monkeypatch):
    import perception.vision_pipeline as vp
    import time

    calls = {"health": 0, "predict": 0, "uploaded_bytes": b"", "mime": ""}

    class _MockSession:
        def __init__(self):
            self.headers = {}

        def get(self, url, timeout=None):
            assert url == "https://colab-vit.example.com/health"
            assert timeout == 2.0
            calls["health"] += 1
            return _MockHTTPResponse(200, {"status": "ok"})

        def post(self, url, files=None, timeout=None):
            assert url == "https://colab-vit.example.com/predict"
            assert timeout == pytest.approx(1.5)
            assert files is not None and "image" in files
            fname, img_bytes, mime = files["image"]
            assert fname.endswith((".jpg", ".png"))
            assert len(img_bytes) > 200
            calls["predict"] += 1
            calls["uploaded_bytes"] = img_bytes
            calls["mime"] = mime
            return _MockHTTPResponse(
                200,
                {"probs": [0.01, 0.01, 0.01, 0.91, 0.04, 0.01, 0.01]},
            )

        def close(self):
            pass

    def _forbid_local_vit():
        raise AssertionError("Local PyTorch ViT must not load when VIT_ENDPOINT_URL is set")

    monkeypatch.setattr(vp.requests, "Session", _MockSession)
    monkeypatch.setattr(vp, "load_vit_emotion_pipeline", _forbid_local_vit)

    pipeline = VisionPerceptionPipeline(
        vit_endpoint_url="https://colab-vit.example.com/",
        vit_request_timeout=1.5,
        vit_min_interval_sec=0.01,
        enable_background_vit=True,
    )
    monkeypatch.setattr(
        pipeline,
        "_detect_landmarks",
        lambda _mp_img, use_video_mode=True: _build_fake_face_detection_result(),
    )
    try:
        assert pipeline.remote_mode is True
        assert pipeline.remote_online is True
        assert pipeline.vision_pipe is None
        assert calls["health"] == 1

        frame = _build_well_lit_test_frame(640, 480)
        small, scale = downscale_for_analysis(frame, max_width=320)
        assert small.shape == (240, 320, 3)
        assert scale == pytest.approx(0.5)

        # Push frame into background ADAPT-ViT-Worker (`sync_vit=False`)
        pipeline.process_frame(frame, draw_overlay=True, sync_vit=False)
        deadline = time.monotonic() + 1.5
        while calls["predict"] < 1 and time.monotonic() < deadline:
            time.sleep(0.02)

        assert calls["predict"] >= 1
        assert calls["mime"] == "image/jpeg"
        assert calls["uploaded_bytes"][:2] == b"\xff\xd8"

        _, tel = pipeline.process_frame(frame, draw_overlay=True, sync_vit=False)
        assert tel.remote_mode is True
        assert tel.remote_online is True
        assert tel.face_detected is True
        assert tel.confidence > 0.5
        assert tel.dominant_emotion == "Happy"
        assert float(tel.emotion_vec[IDX_HAP]) > 0.85
    finally:
        pipeline.close()


def test_remote_vit_timeout_and_502_degrade_gracefully_and_clamp_confidence(monkeypatch):
    import perception.vision_pipeline as vp

    outcomes = iter(
        [
            # 1) Initial valid response -> Happy
            _MockHTTPResponse(200, {"probs": [0.01, 0.01, 0.01, 0.90, 0.05, 0.01, 0.01]}),
            # 2) Failure #1: Timeout
            requests.Timeout("Colab T4 request timed out"),
            # 3) Failure #2: HTTP 502 Bad Gateway
            _MockHTTPResponse(502, {"detail": "Bad Gateway"}),
            # 4) Failure #3: Malformed JSON -> hits VIT_MAX_CONSECUTIVE_FAILURES=3
            _MockHTTPResponse(200, {"unexpected": [1, 2]}),
            # 5) Recovery response -> resets failures & restores online confidence
            _MockHTTPResponse(200, {"probs": [0.01, 0.01, 0.01, 0.88, 0.07, 0.01, 0.01]}),
        ]
    )

    class _SequenceSession:
        def __init__(self):
            self.headers = {}

        def get(self, url, timeout=None):
            return _MockHTTPResponse(200, {"status": "ok"})

        def post(self, url, files=None, timeout=None):
            nxt = next(outcomes)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

        def close(self):
            pass

    monkeypatch.setattr(vp.requests, "Session", _SequenceSession)

    pipeline = VisionPerceptionPipeline(
        vit_endpoint_url="https://colab-vit.example.com",
        vit_max_consecutive_failures=3,
        enable_background_vit=False,
    )
    monkeypatch.setattr(
        pipeline,
        "_detect_landmarks",
        lambda _mp_img, use_video_mode=False: _build_fake_face_detection_result(),
    )
    try:
        frame = _build_well_lit_test_frame(640, 480)

        # Frame 1: Valid response
        _, tel_ok = pipeline.process_frame(frame, draw_overlay=False, sync_vit=True)
        assert tel_ok.remote_online is True
        assert pipeline.consecutive_failures == 0
        assert tel_ok.confidence > 0.5
        preserved_vec = tel_ok.emotion_vec.copy()
        assert tel_ok.dominant_emotion == "Happy"

        # Failure 1 (Timeout): smoothed vector preserved, still online (< 3 failures)
        _, tel_f1 = pipeline.process_frame(frame, draw_overlay=False, sync_vit=True)
        assert pipeline.consecutive_failures == 1
        assert tel_f1.remote_online is True
        assert tel_f1.confidence > 0.5
        assert np.allclose(tel_f1.emotion_vec, preserved_vec, atol=1e-6)

        # Failure 2 (HTTP 502): smoothed vector preserved, still online (< 3 failures)
        _, tel_f2 = pipeline.process_frame(frame, draw_overlay=False, sync_vit=True)
        assert pipeline.consecutive_failures == 2
        assert tel_f2.remote_online is True
        assert np.allclose(tel_f2.emotion_vec, preserved_vec, atol=1e-6)

        # Failure 3 (Malformed JSON): hits threshold 3 -> remote_online=False & confidence clamped to 0.0
        _, tel_f3 = pipeline.process_frame(frame, draw_overlay=False, sync_vit=True)
        assert pipeline.consecutive_failures == 3
        assert pipeline.remote_online is False
        assert tel_f3.remote_mode is True
        assert tel_f3.remote_online is False
        assert tel_f3.face_detected is True
        assert tel_f3.confidence == 0.0
        assert np.allclose(tel_f3.emotion_vec, preserved_vec, atol=1e-6)

        # Verify downstream fusion automatically enters text_only_fallback without core/ edits
        fused = fuse_affect(
            tel_f3.emotion_vec,
            _safe_vec(_NEUTRAL_VEC),
            vision_confidence=tel_f3.confidence,
        )
        assert fused["w_vis"] == 0.0
        assert fused["active_modality"] == "text_only_fallback"

        # Frame 5: Recovery HTTP 200 immediately restores online status & confidence
        _, tel_rec = pipeline.process_frame(frame, draw_overlay=False, sync_vit=True)
        assert pipeline.consecutive_failures == 0
        assert tel_rec.remote_online is True
        assert tel_rec.confidence > 0.5
    finally:
        pipeline.close()


def test_blank_vit_endpoint_url_stays_in_local_mode(monkeypatch):
    monkeypatch.setenv("VIT_ENDPOINT_URL", "   ")
    local_calls = {"count": 0}

    def _local_stub(pil_img):
        assert isinstance(pil_img, Image.Image)
        local_calls["count"] += 1
        return [{"label": "happy", "score": 0.94}, {"label": "neutral", "score": 0.06}]

    pipeline = VisionPerceptionPipeline(
        vision_pipe=_local_stub,
        vit_endpoint_url="",
        enable_background_vit=False,
    )
    monkeypatch.setattr(
        pipeline,
        "_detect_landmarks",
        lambda _mp_img, use_video_mode=False: _build_fake_face_detection_result(),
    )
    try:
        assert pipeline.remote_mode is False
        assert pipeline.remote_online is False

        frame = _build_well_lit_test_frame(640, 480)
        _, tel = pipeline.process_frame(frame, draw_overlay=False, sync_vit=True)
        assert local_calls["count"] == 1
        assert tel.remote_mode is False
        assert tel.remote_online is False
        assert tel.confidence > 0.5
        assert tel.dominant_emotion == "Happy"
    finally:
        pipeline.close()


def test_rolling_fps_prunes_stale_pauses_and_logs_30_frame_stage_timings(monkeypatch):
    pipeline = VisionPerceptionPipeline(
        vision_pipe=lambda _img: [{"label": "neutral", "score": 1.0}],
        vit_endpoint_url="",
        enable_background_vit=True,
    )
    monkeypatch.setattr(
        pipeline,
        "_detect_landmarks",
        lambda _mp_img, use_video_mode=True: _build_fake_face_detection_result(),
    )
    try:
        # Simulate a 3.0s initial camera startup stall followed by 25 FPS frames (40 ms apart)
        pipeline._update_fps(10.0)
        fps = 0.0
        for idx in range(1, 20):
            fps = pipeline._update_fps(13.0 + idx * 0.04)
        # Because timestamps older than 1.5s are pruned, the 3s stall must not drag FPS down
        assert fps == pytest.approx(25.0, abs=0.5)

        frame = _build_well_lit_test_frame(384, 288)
        for _ in range(30):
            pipeline.process_frame(
                frame, draw_overlay=True, sync_vit=False, copy_frame=True
            )

        timings = pipeline.latest_stage_timings()
        for key in (
            "fps",
            "cb_interval_ms",
            "preprocess_ms",
            "detect_for_video_ms",
            "hud_draw_ms",
            "total_ms",
        ):
            assert key in timings
            assert timings[key] >= 0.0
    finally:
        pipeline.close()


def test_rolling_rate_counter_single_batched_low_hz_and_idle_decay():
    counter = RollingRateCounter(window_seconds=2.0)

    # 1) Initial 5s stall must be pruned once steady 24 FPS ticks arrive
    counter.tick(1, now=0.0)
    rate_24 = 0.0
    for step in range(25):
        rate_24 = counter.tick(1, now=5.0 + step * (1.0 / 24.0))
    assert rate_24 == pytest.approx(24.0, abs=0.25)

    # 2) Idle > window_seconds decays cleanly to 0.0
    assert counter.rate(now=10.0) == 0.0

    # 3) Batched `recv_queued` arrivals (3 frames every 0.125s -> 24.0 FPS)
    counter.reset()
    batched_rate = 0.0
    for step in range(10):
        batched_rate = counter.tick(count=3, now=20.0 + step * 0.125)
    assert batched_rate == pytest.approx(24.0, abs=0.25)

    # 4) Low-frequency ViT updates (0.40s interval -> 2.50 Hz)
    vit_counter = RollingRateCounter(window_seconds=2.0)
    vit_hz = 0.0
    for step in range(5):
        vit_hz = vit_counter.tick(1, now=30.0 + step * 0.40)
    assert vit_hz == pytest.approx(2.50, abs=0.05)


def test_decoupled_stream_callback_separates_capture_pipeline_vit_rates_and_skips_backlog(
    monkeypatch,
):
    import asyncio
    import time
    import av
    from app import VisionBridge, make_queued_video_frames_callback

    pipeline = VisionPerceptionPipeline(
        vision_pipe=lambda _img: [{"label": "happy", "score": 0.95}],
        vit_endpoint_url="",
        vit_min_interval_sec=0.25,
        analysis_target_hz=12.0,
        enable_background_vit=True,
    )
    monkeypatch.setattr(
        pipeline,
        "_detect_landmarks",
        lambda _mp_img, use_video_mode=True: _build_fake_face_detection_result(),
    )
    bridge = VisionBridge(pipeline)
    queued_cb = make_queued_video_frames_callback(bridge)

    try:
        frame_bgr = _build_well_lit_test_frame(480, 360)
        av_frame = av.VideoFrame.from_ndarray(frame_bgr, format="bgr24")

        # Verify `recv_queued` skips a 4-frame backlog directly to newest frame (returns 1 frame)
        out_batch = asyncio.run(queued_cb([av_frame, av_frame, av_frame, av_frame]))
        assert len(out_batch) == 1
        assert isinstance(out_batch[0], av.VideoFrame)

        # Stream at ~25 FPS for ~0.9s and confirm capture_fps > pipeline_fps > vit_hz > 0
        for _ in range(22):
            bridge.process_video_frame(av_frame, arriving_count=1)
            time.sleep(0.04)

        snap = bridge.snapshot()
        assert snap.face_detected is True
        assert snap.dominant_emotion == "Happy"
        assert snap.capture_fps >= 18.0
        assert 4.0 <= snap.pipeline_fps <= 18.0
        assert snap.capture_fps > snap.pipeline_fps
        assert snap.vit_hz > 0.0
    finally:
        pipeline.close()
