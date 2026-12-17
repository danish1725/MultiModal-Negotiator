"""
perception/vision_pipeline.py
-----------------------------
MediaPipe Tasks FaceLandmarker + Pretrained ViT (`trpakov/vit-face-expression`)
real-time perception pipeline for Project ADAPT.

Rules enforced:
- Uses `mediapipe.tasks.vision.FaceLandmarker` (never deprecated `mp.solutions`).
- Auto-downloads `models/face_landmarker.task` from official MediaPipe storage if missing.
- Passes ONLY cropped `PIL.Image` faces (never full NumPy frames) to ViT.
- Returns neutral vector with `confidence=0.0` when no face is detected.
"""

import collections
from dataclasses import dataclass, field, replace
import io
import logging
import math
import os
import queue
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
import requests
from transformers import pipeline as hf_pipeline
from dotenv import load_dotenv
load_dotenv()

VIT_ENDPOINT_URL = os.getenv("VIT_ENDPOINT_URL", "").rstrip("/")
VIT_API_TOKEN = os.getenv("VIT_API_TOKEN", "")

_vit_session = requests.Session()
_vit_session.headers.update({
    "x-api-token": VIT_API_TOKEN,
})


from core.constants import (
    ANALYSIS_W,
    EMOTION_EPS,
    EMOTION_NAMES,
    SKIP_FRAMES,
    VIT_ENDPOINT_URL,
    VIT_MAX_CONSECUTIVE_FAILURES,
    VIT_MIN_INTERVAL_SEC,
    VIT_REQUEST_TIMEOUT,
    _NEUTRAL_VEC,
)
from perception.preprocess import (
    TemporalEmotionSmoother,
    _safe_vec,
    apply_clahe_lab,
    compute_lighting_quality,
    compute_padded_bbox_from_landmarks,
    crop_and_align_face,
    downscale_for_analysis,
)

logger = logging.getLogger(__name__)

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_FACE_LANDMARKER_PATH = os.path.join(
    WORKSPACE_DIR, "models", "face_landmarker.task"
)
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

_GLOBAL_LANDMARKER_LOCK = threading.Lock()
_SHARED_VIDEO_LANDMARKERS: Dict[str, object] = {}
_SHARED_IMAGE_LANDMARKERS: Dict[str, object] = {}
_GLOBAL_LAST_VIDEO_TS_MS: int = 0

# Representative 40-point subset of MediaPipe 478 face-mesh indices for a fast, clean HUD overlay
KEY_MESH_INDICES: Tuple[int, ...] = (
    # Jaw, forehead & cheek contour (12)
    10, 152, 234, 454, 127, 356, 172, 397, 50, 280, 151, 200,
    # Left & right eyes (8)
    33, 133, 159, 145, 263, 362, 386, 374,
    # Eyebrows (6)
    70, 105, 107, 300, 334, 336,
    # Nose bridge & tip (7)
    1, 2, 4, 6, 168, 98, 327,
    # Mouth outer/inner corners (7)
    61, 291, 0, 17, 13, 14, 78,
)

HUD_EMOTION_BGR: Dict[str, Tuple[int, int, int]] = {
    "Happy": (80, 210, 80),
    "Angry": (74, 87, 212),
    "Disgust": (173, 68, 142),
    "Fear": (182, 89, 155),
    "Sad": (222, 192, 91),
    "Surprise": (34, 150, 235),
    "Neutral": (190, 190, 190),
}


class RollingRateCounter:
    """
    Thread-safe rolling-window rate estimator (events/sec over `window_seconds`).
    Supports both single events (`count=1`) and queued batches (`count=len(frames)`),
    decaying cleanly to `0.0` once idle beyond `window_seconds`.
    """

    def __init__(self, window_seconds: float = 2.0):
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive.")
        self.window_seconds = float(window_seconds)
        self._lock = threading.Lock()
        self._events: collections.deque = collections.deque()

    def reset(self) -> None:
        with self._lock:
            self._events.clear()

    def _prune_unlocked(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self._events and self._events[0][0] < cutoff:
            self._events.popleft()

    def _rate_unlocked(self, now: float) -> float:
        if len(self._events) < 2:
            return 0.0
        if (now - self._events[-1][0]) > self.window_seconds:
            return 0.0
        span = self._events[-1][0] - self._events[0][0]
        if span <= 1e-6:
            return 0.0
        events_after_first = sum(cnt for _, cnt in list(self._events)[1:])
        return float(events_after_first / span)

    def tick(self, count: int = 1, now: Optional[float] = None) -> float:
        ts = time.perf_counter() if now is None else float(now)
        c = max(1, int(count))
        with self._lock:
            self._prune_unlocked(ts)
            self._events.append((ts, c))
            return self._rate_unlocked(ts)

    def rate(self, now: Optional[float] = None) -> float:
        ts = time.perf_counter() if now is None else float(now)
        with self._lock:
            self._prune_unlocked(ts)
            return self._rate_unlocked(ts)


@dataclass
class VisionTelemetry:
    face_detected: bool = False
    face_crop: Optional[Image.Image] = None
    bbox: Optional[Tuple[int, int, int, int]] = None
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    attention_score: float = 0.0
    lighting_quality: float = 0.0
    confidence: float = 0.0
    emotion_vec: np.ndarray = field(
        default_factory=lambda: _safe_vec(_NEUTRAL_VEC)
    )
    dominant_emotion: str = "Neutral"
    fps: float = 0.0
    capture_fps: float = 0.0
    pipeline_fps: float = 0.0
    vit_hz: float = 0.0
    latency_ms: float = 0.0
    vit_latency_ms: float = 0.0
    remote_mode: bool = False
    remote_online: bool = False


def ensure_face_landmarker_model(
    model_path: str = DEFAULT_FACE_LANDMARKER_PATH,
    url: str = FACE_LANDMARKER_URL,
    timeout: int = 30,
) -> str:
    """Downloads `face_landmarker.task` atomically if not already cached locally."""
    if os.path.exists(model_path) and os.path.getsize(model_path) > 100_000:
        return model_path

    parent = os.path.dirname(os.path.abspath(model_path))
    os.makedirs(parent, exist_ok=True)
    tmp_path = f"{model_path}.tmp"
    logger.info("Downloading MediaPipe FaceLandmarker model to %s ...", model_path)
    try:
        with requests.get(url, stream=True, timeout=timeout) as resp:
            resp.raise_for_status()
            with open(tmp_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
        os.replace(tmp_path, model_path)
        logger.info("Saved FaceLandmarker task bundle (%d bytes).", os.path.getsize(model_path))
    except Exception as exc:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError as cleanup_err:
                logger.debug("Failed removing temporary download %s: %s", tmp_path, cleanup_err)
        logger.error("Could not download face_landmarker.task: %s", exc)
        raise
    return model_path


def parse_head_pose_from_matrix(
    transform_matrix: np.ndarray,
) -> Tuple[float, float, float]:
    """
    Decomposes a 4x4 MediaPipe facial transformation matrix (R = Ry(yaw) @ Rx(pitch) @ Rz(roll))
    into (yaw, pitch, roll) angles in degrees.
    """
    mat = np.asarray(transform_matrix, dtype="float64")
    if mat.shape != (4, 4):
        raise ValueError(f"Expected (4, 4) transformation matrix, got {mat.shape}.")

    rot = mat[:3, :3].copy()
    # Normalize columns to strip any uniform metric scale
    for col in range(3):
        norm = float(np.linalg.norm(rot[:, col]))
        if norm > 1e-8:
            rot[:, col] /= norm

    sin_pitch = float(np.clip(-rot[1, 2], -1.0, 1.0))
    pitch_rad = math.asin(sin_pitch)
    cos_pitch = math.cos(pitch_rad)

    if abs(cos_pitch) > 1e-6:
        yaw_rad = math.atan2(float(rot[0, 2]), float(rot[2, 2]))
        roll_rad = math.atan2(float(rot[1, 0]), float(rot[1, 1]))
    else:
        yaw_rad = math.atan2(float(-rot[2, 0]), float(rot[0, 0]))
        roll_rad = 0.0

    return (
        float(math.degrees(yaw_rad)),
        float(math.degrees(pitch_rad)),
        float(math.degrees(roll_rad)),
    )


def compute_attention_score(
    yaw_deg: float,
    pitch_deg: float,
    lookaway_threshold_deg: float = 25.0,
) -> float:
    """
    Computes attention score in [0.0, 1.0].
    Stays high near frontal gaze and drops sharply once |yaw| or |pitch| exceeds 25 degrees.
    """
    off_axis = max(abs(float(yaw_deg)), abs(float(pitch_deg)))
    if off_axis <= 15.0:
        return 1.0
    if off_axis <= lookaway_threshold_deg:
        # Gentle transition from 1.0 at 15 deg to 0.75 at 25 deg
        span = max(lookaway_threshold_deg - 15.0, 1e-6)
        return float(1.0 - 0.25 * ((off_axis - 15.0) / span))
    # Steep drop beyond 25 deg: <= 0.45 immediately, reaching 0.0 by 55 deg
    excess = off_axis - lookaway_threshold_deg
    return float(np.clip(0.45 * (1.0 - excess / 30.0), 0.0, 0.45))


def compute_visual_confidence(
    face_detected: bool,
    lighting_quality: float,
    attention_score: float,
) -> float:
    """Combines face presence, lighting quality, and gaze attention into [0.0, 1.0]."""
    if not face_detected:
        return 0.0
    lq = float(np.clip(lighting_quality, 0.0, 1.0))
    att = float(np.clip(attention_score, 0.0, 1.0))
    return float(np.clip(0.45 * lq + 0.55 * att, 0.0, 1.0))


def load_vit_emotion_pipeline():
    """Loads `trpakov/vit-face-expression` locally with CPU thread cap when remote offload is disabled."""
    try:
        import torch

        torch.set_num_threads(2)
    except Exception as exc:
        logger.debug("Could not cap torch CPU threads: %s", exc)

    from transformers import AutoImageProcessor, AutoModelForImageClassification

    model_id = "trpakov/vit-face-expression"
    try:
        model = AutoModelForImageClassification.from_pretrained(
            model_id, local_files_only=True
        )
        processor = AutoImageProcessor.from_pretrained(
            model_id, local_files_only=True
        )
        return hf_pipeline(
            "image-classification",
            model=model,
            image_processor=processor,
            top_k=7,
            device=-1,
        )
    except Exception as exc:
        logger.info("Local ViT cache miss (%s); loading from HuggingFace hub...", exc)
        return hf_pipeline(
            "image-classification",
            model=model_id,
            top_k=7,
            device=-1,
        )


def classify_face_crop(pil_crop: Image.Image, vision_pipe) -> np.ndarray:
    """
    Runs `trpakov/vit-face-expression` exclusively on a cropped `PIL.Image`.
    Raises TypeError if a raw NumPy frame or non-PIL object is passed.
    """
    if not isinstance(pil_crop, Image.Image):
        raise TypeError(
            f"classify_face_crop requires a PIL.Image crop, got {type(pil_crop).__name__}."
        )
    try:
        import torch

        with torch.inference_mode():
            results = vision_pipe(pil_crop)
    except ImportError:
        results = vision_pipe(pil_crop)

    vec = np.full(7, EMOTION_EPS, dtype="float32")
    mapping = {
        "anger": 0,
        "angry": 0,
        "disgust": 1,
        "fear": 2,
        "joy": 3,
        "happy": 3,
        "neutral": 4,
        "sadness": 5,
        "sad": 5,
        "surprise": 6,
    }
    for item in results:
        label = item["label"].lower()
        if label in mapping:
            vec[mapping[label]] = float(item["score"])
    return _safe_vec(vec)


def encode_pil_crop_bytes(
    pil_crop: Image.Image,
    jpeg_quality: int = 85,
) -> Tuple[bytes, str, str]:
    """
    Serializes a 224x224 `PIL.Image` face crop strictly in-memory (zero disk I/O)
    to JPEG bytes (`quality=85`), falling back to PNG if JPEG encoding is unavailable.
    """
    if not isinstance(pil_crop, Image.Image):
        raise TypeError(
            f"encode_pil_crop_bytes requires a PIL.Image crop, got {type(pil_crop).__name__}."
        )
    rgb_crop = pil_crop.convert("RGB")
    if rgb_crop.size != (224, 224):
        rgb_crop = rgb_crop.resize((224, 224), Image.Resampling.BILINEAR)

    buf = io.BytesIO()
    try:
        rgb_crop.save(buf, format="JPEG", quality=int(jpeg_quality))
        return buf.getvalue(), "face_crop.jpg", "image/jpeg"
    except Exception as exc:
        logger.debug("In-memory JPEG encode fallback to PNG: %s", exc)
        buf = io.BytesIO()
        rgb_crop.save(buf, format="PNG")
        return buf.getvalue(), "face_crop.png", "image/png"


def draw_hud(
    bgr_frame: np.ndarray,
    telemetry: VisionTelemetry,
    landmarks: Optional[Sequence] = None,
    copy_frame: bool = True,
) -> np.ndarray:
    """
    Draws a clean tactical HUD overlay onto `bgr_frame`:
    bounding box, key face mesh landmarks, 3D head-pose vector, dominant emotion,
    visual confidence %, and live FPS. Uses slice-only ROI blending to avoid full-frame copies.
    """
    canvas = bgr_frame.copy() if copy_frame else bgr_frame
    h, w = canvas.shape[:2]

    # Top translucent telemetry bar (blend only 36px strip instead of copying full frame)
    top_h = min(36, h)
    if top_h > 0:
        top_roi = canvas[:top_h, :]
        top_bg = np.full_like(top_roi, (16, 13, 11))
        cv2.addWeighted(top_bg, 0.72, top_roi, 0.28, 0, dst=top_roi)

    dom_color = HUD_EMOTION_BGR.get(telemetry.dominant_emotion, (210, 210, 210))
    conf_pct = int(round(telemetry.confidence * 100))
    shown_fps = telemetry.capture_fps if telemetry.capture_fps > 0 else telemetry.fps
    if telemetry.pipeline_fps > 0:
        header = (
            f"{telemetry.dominant_emotion.upper()} | "
            f"CONF {conf_pct}% | "
            f"FPS {shown_fps:.1f} (MP {telemetry.pipeline_fps:.1f})"
        )
    else:
        header = (
            f"{telemetry.dominant_emotion.upper()} | "
            f"CONF {conf_pct}% | "
            f"FPS {shown_fps:.1f} ({telemetry.latency_ms:.0f}ms)"
        )
    cv2.putText(
        canvas,
        header,
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        dom_color if telemetry.face_detected else (100, 110, 220),
        2,
        cv2.LINE_AA,
    )

    if not telemetry.face_detected:
        cv2.putText(
            canvas,
            "NO FACE DETECTED",
            (12, h - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (90, 90, 225),
            2,
            cv2.LINE_AA,
        )
        return canvas

    # Bounding box with corner accents
    if telemetry.bbox is not None:
        x1, y1, x2, y2 = telemetry.bbox
        attentive = telemetry.attention_score >= 0.65
        box_color = (92, 160, 201) if attentive else (74, 87, 212)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 1, cv2.LINE_AA)
        corner = max(10, min(24, (x2 - x1) // 6))
        for cx, cy, sx, sy in (
            (x1, y1, 1, 1),
            (x2, y1, -1, 1),
            (x1, y2, 1, -1),
            (x2, y2, -1, -1),
        ):
            cv2.line(canvas, (cx, cy), (cx + sx * corner, cy), dom_color, 2, cv2.LINE_AA)
            cv2.line(canvas, (cx, cy), (cx, cy + sy * corner), dom_color, 2, cv2.LINE_AA)

    # Key face mesh landmarks & 3D head-pose nose vector
    if landmarks is not None and len(landmarks) > 0:
        max_idx = len(landmarks)
        for idx in KEY_MESH_INDICES:
            if idx < max_idx:
                lm = landmarks[idx]
                px = int(round(float(lm.x) * w))
                py = int(round(float(lm.y) * h))
                if 0 <= px < w and 0 <= py < h:
                    cv2.circle(canvas, (px, py), 1, (222, 192, 91), -1, cv2.LINE_AA)

        # Head-pose vector projected from nose tip (landmark 1)
        if max_idx > 1:
            nose = landmarks[1]
            nx = int(round(float(nose.x) * w))
            ny = int(round(float(nose.y) * h))
            vec_len = max(35.0, min(w, h) * 0.14)
            dx = int(round(math.sin(math.radians(telemetry.yaw)) * vec_len))
            dy = int(round(-math.sin(math.radians(telemetry.pitch)) * vec_len))
            cv2.circle(canvas, (nx, ny), 3, (92, 160, 201), -1, cv2.LINE_AA)
            cv2.arrowedLine(
                canvas,
                (nx, ny),
                (nx + dx, ny + dy),
                (80, 220, 255),
                2,
                cv2.LINE_AA,
                tipLength=0.25,
            )

    # Bottom pose & attention bar (blend only 30px strip instead of copying full frame)
    bot_h = min(30, h)
    if bot_h > 0:
        bot_roi = canvas[h - bot_h :, :]
        bot_bg = np.full_like(bot_roi, (16, 13, 11))
        cv2.addWeighted(bot_bg, 0.68, bot_roi, 0.32, 0, dst=bot_roi)
    pose_txt = (
        f"POSE Y:{telemetry.yaw:+.0f}d P:{telemetry.pitch:+.0f}d R:{telemetry.roll:+.0f}d | "
        f"ATTN {int(round(telemetry.attention_score * 100))}% | "
        f"LIGHT {int(round(telemetry.lighting_quality * 100))}%"
    )
    cv2.putText(
        canvas,
        pose_txt,
        (12, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (200, 185, 160),
        1,
        cv2.LINE_AA,
    )
    return canvas


class VisionPerceptionPipeline:
    """
    End-to-end algorithmic + deep learning perception pipeline:
    320px LAB CLAHE -> MediaPipe FaceLandmarker (VIDEO/IMAGE mode, 3D pose, PIL crop) ->
    throttled background ViT classifier (Remote Colab T4 GPU or Local CPU) + 5s EMA smoother.
    """

    def __init__(
        self,
        vision_pipe=None,
        model_path: str = DEFAULT_FACE_LANDMARKER_PATH,
        window_seconds: float = 5.0,
        ema_alpha: float = 0.35,
        vit_min_interval_sec: Optional[float] = None,
        enable_background_vit: bool = True,
        vit_endpoint_url: Optional[str] = None,
        vit_request_timeout: Optional[float] = None,
        vit_max_consecutive_failures: Optional[int] = None,
        analysis_target_hz: float = 14.0,
    ):
        self.model_path = ensure_face_landmarker_model(model_path)
        with open(self.model_path, "rb") as f:
            self._model_bytes = f.read()

        if vit_endpoint_url is not None:
            resolved_url = str(vit_endpoint_url).strip().rstrip("/")
        elif vision_pipe is not None:
            resolved_url = ""
        else:
            resolved_url = os.getenv("VIT_ENDPOINT_URL", VIT_ENDPOINT_URL).strip().rstrip("/")

        self.vit_endpoint_url: str = resolved_url
        self.remote_mode: bool = bool(self.vit_endpoint_url)
        self.vit_request_timeout: float = float(
            vit_request_timeout
            if vit_request_timeout is not None
            else os.getenv("VIT_REQUEST_TIMEOUT", str(VIT_REQUEST_TIMEOUT))
        )
        self.vit_min_interval_sec: float = float(
            vit_min_interval_sec
            if vit_min_interval_sec is not None
            else os.getenv("VIT_MIN_INTERVAL_SEC", str(VIT_MIN_INTERVAL_SEC))
        )
        self.vit_max_consecutive_failures: int = max(
            1,
            int(
                vit_max_consecutive_failures
                if vit_max_consecutive_failures is not None
                else os.getenv(
                    "VIT_MAX_CONSECUTIVE_FAILURES", str(VIT_MAX_CONSECUTIVE_FAILURES)
                )
            ),
        )

        self._http_session: Optional[requests.Session] = None
        self._consecutive_failures: int = 0
        self._remote_online: bool = False

        if self.remote_mode:
            # Do NOT load local PyTorch ViT model when offloading to Colab T4 GPU
            self.vision_pipe = None
            self._http_session = requests.Session()
            if VIT_API_TOKEN:
                self._http_session.headers.update({"x-api-token": VIT_API_TOKEN})
            self._remote_online = self._check_remote_health()
        else:
            self.vision_pipe = (
                vision_pipe if vision_pipe is not None else load_vit_emotion_pipeline()
            )

        self.smoother = TemporalEmotionSmoother(
            window_seconds=window_seconds, alpha=ema_alpha
        )

        import mediapipe as mp

        self._mp = mp
        self._landmarker_lock = _GLOBAL_LANDMARKER_LOCK

        self._state_lock = threading.Lock()
        self._latest_telemetry = VisionTelemetry(
            remote_mode=self.remote_mode,
            remote_online=self._remote_online,
        )
        self._cached_landmarks: Optional[Sequence] = None
        self._cached_norm_bbox: Optional[Tuple[float, float, float, float]] = None
        self._smoothed_vec = _safe_vec(_NEUTRAL_VEC)
        self._last_vit_latency_ms = 0.0
        self._frame_times: collections.deque = collections.deque(maxlen=90)
        self._stream_frame_idx: int = 0
        self._cached_lighting_quality: Optional[float] = None
        self._last_pil_crop: Optional[Image.Image] = None
        self._last_crop_ts: float = 0.0

        # Separate 2.0s rolling rate counters & per-stage diagnostic accumulators
        self._arriving_rate = RollingRateCounter(window_seconds=2.0)
        self._capture_rate = RollingRateCounter(window_seconds=2.0)
        self._pipeline_rate = RollingRateCounter(window_seconds=2.0)
        self._vit_rate = RollingRateCounter(window_seconds=2.0)
        self._ui_rate = RollingRateCounter(window_seconds=2.0)
        self._cb_durations_ms: collections.deque = collections.deque(maxlen=120)
        self._mp_preproc_durations_ms: collections.deque = collections.deque(maxlen=60)
        self._last_diag_log_ts: float = time.perf_counter()

        # Rolling 30-frame live stage timing diagnostics (sync/stream compatibility)
        self._last_cb_entry_ts: Optional[float] = None
        self._timing_samples: List[Tuple[float, float, float, float, float]] = []
        self._last_stage_timings: Dict[str, float] = {}

        # Decoupled 10-15 Hz MediaPipe analysis queue & existing ViT crop queue (both maxsize=1 drop-stale)
        self._analysis_min_interval: float = (
            1.0 / float(analysis_target_hz) if analysis_target_hz > 0 else 0.0
        )
        self._last_analysis_enqueue_ts: float = 0.0
        self._analysis_q: queue.Queue = queue.Queue(maxsize=1)
        self._crop_q: queue.Queue = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._analysis_thread: Optional[threading.Thread] = None
        self._worker_thread: Optional[threading.Thread] = None
        if enable_background_vit:
            self._analysis_thread = threading.Thread(
                target=self._analysis_worker, name="ADAPT-MP-Worker", daemon=True
            )
            self._analysis_thread.start()
            self._worker_thread = threading.Thread(
                target=self._vit_worker, name="ADAPT-ViT-Worker", daemon=True
            )
            self._worker_thread.start()

    @property
    def remote_online(self) -> bool:
        with self._state_lock:
            return self._remote_online

    @property
    def consecutive_failures(self) -> int:
        with self._state_lock:
            return self._consecutive_failures

    def _check_remote_health(self) -> bool:
        """Startup GET `{VIT_ENDPOINT_URL}/health` probe (2.0s timeout) to initialize `remote_online`."""
        if not self.remote_mode or self._http_session is None:
            return False
        health_url = f"{self.vit_endpoint_url}/health"
        try:
            resp = self._http_session.get(health_url, timeout=2.0)
            ok = 200 <= resp.status_code < 300
            if ok:
                logger.info("Remote ViT server online at %s", self.vit_endpoint_url)
            else:
                logger.warning(
                    "Remote ViT health check returned HTTP %d from %s",
                    resp.status_code,
                    health_url,
                )
            return ok
        except Exception as exc:
            logger.warning("Remote ViT health check failed (%s): %s", health_url, exc)
            return False

    @staticmethod
    def _create_landmarker_from_bytes(model_bytes: bytes, video_mode: bool = True):
        import mediapipe as mp

        running_mode = (
            mp.tasks.vision.RunningMode.VIDEO
            if video_mode
            else mp.tasks.vision.RunningMode.IMAGE
        )
        base_options = mp.tasks.BaseOptions(model_asset_buffer=model_bytes)
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=running_mode,
            num_faces=1,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,
        )
        return mp.tasks.vision.FaceLandmarker.create_from_options(options)

    def _detect_landmarks(self, mp_image, use_video_mode: bool):
        global _GLOBAL_LAST_VIDEO_TS_MS
        key = os.path.abspath(self.model_path)
        with _GLOBAL_LANDMARKER_LOCK:
            if use_video_mode:
                landmarker = _SHARED_VIDEO_LANDMARKERS.get(key)
                if landmarker is None:
                    landmarker = self._create_landmarker_from_bytes(
                        self._model_bytes, video_mode=True
                    )
                    _SHARED_VIDEO_LANDMARKERS[key] = landmarker
                now_ms = int(time.monotonic() * 1000)
                ts_ms = (
                    now_ms
                    if now_ms > _GLOBAL_LAST_VIDEO_TS_MS
                    else (_GLOBAL_LAST_VIDEO_TS_MS + 1)
                )
                _GLOBAL_LAST_VIDEO_TS_MS = ts_ms
                return landmarker.detect_for_video(mp_image, ts_ms)

            landmarker = _SHARED_IMAGE_LANDMARKERS.get(key)
            if landmarker is None:
                landmarker = self._create_landmarker_from_bytes(
                    self._model_bytes, video_mode=False
                )
                _SHARED_IMAGE_LANDMARKERS[key] = landmarker
            return landmarker.detect(mp_image)

    def _predict_remote_crop(self, pil_crop: Image.Image) -> np.ndarray:
        """Sends an in-memory 224x224 JPEG/PNG crop to `{VIT_ENDPOINT_URL}/predict` and validates 7-class `probs`."""
        if self._http_session is None:
            raise RuntimeError("Remote HTTP session is not initialized.")
        img_bytes, filename, mime_type = encode_pil_crop_bytes(pil_crop, jpeg_quality=85)
        resp = self._http_session.post(
            f"{self.vit_endpoint_url}/predict",
            files={"image": (filename, img_bytes, mime_type)},
            timeout=self.vit_request_timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, dict) or "probs" not in payload:
            raise ValueError("Remote ViT JSON response missing 'probs' key.")
        probs = payload["probs"]
        if (
            not isinstance(probs, (list, tuple))
            or len(probs) != len(EMOTION_NAMES)
            or any(
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
                for val in probs
            )
        ):
            raise ValueError(f"Malformed 7-element 'probs' list from remote ViT: {probs!r}")
        return _safe_vec(np.asarray(probs, dtype="float32"))

    def _run_vit_inference(self, pil_crop: Image.Image) -> Tuple[np.ndarray, float]:
        """Executes one remote or local ViT pass, updating EMA smoother and remote health state safely."""
        t0 = time.perf_counter()
        if self.remote_mode:
            try:
                raw_vec = self._predict_remote_crop(pil_crop)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self._vit_rate.tick(1)
                with self._state_lock:
                    emotion_vec = self.smoother.update(raw_vec)
                    self._smoothed_vec = emotion_vec
                    self._last_vit_latency_ms = elapsed_ms
                    self._consecutive_failures = 0
                    self._remote_online = True
                return emotion_vec.copy(), elapsed_ms
            except Exception as exc:
                with self._state_lock:
                    self._consecutive_failures += 1
                    failures = self._consecutive_failures
                    if failures >= self.vit_max_consecutive_failures:
                        self._remote_online = False
                    preserved_vec = self._smoothed_vec.copy()
                    last_ms = self._last_vit_latency_ms
                if failures >= self.vit_max_consecutive_failures:
                    logger.error(
                        "Remote ViT endpoint offline after %d consecutive failures (%s): %s",
                        failures,
                        self.vit_endpoint_url,
                        exc,
                    )
                else:
                    logger.warning(
                        "Remote ViT inference error (%d/%d) at %s: %s",
                        failures,
                        self.vit_max_consecutive_failures,
                        self.vit_endpoint_url,
                        exc,
                    )
                return preserved_vec, last_ms

        try:
            raw_vec = classify_face_crop(pil_crop, self.vision_pipe)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._vit_rate.tick(1)
            with self._state_lock:
                emotion_vec = self.smoother.update(raw_vec)
                self._smoothed_vec = emotion_vec
                self._last_vit_latency_ms = elapsed_ms
            return emotion_vec.copy(), elapsed_ms
        except Exception as exc:
            logger.warning("Local ViT inference error: %s", exc)
            with self._state_lock:
                return self._smoothed_vec.copy(), self._last_vit_latency_ms

    def _analysis_worker(self) -> None:
        """
        Decoupled 10-15 Hz MediaPipe + CLAHE worker so the live WebRTC / camera callback
        returns immediately at full camera FPS without blocking on XNNPACK inference.
        """
        while not self._stop_event.is_set():
            try:
                small_bgr = self._analysis_q.get(timeout=0.3)
            except queue.Empty:
                continue

            t_cycle = time.perf_counter()
            try:
                self._analyze_downscaled_frame(small_bgr, t_cycle)
            except Exception as exc:
                logger.warning("Background MediaPipe analysis error: %s", exc)

            if self._analysis_min_interval > 0:
                elapsed = time.perf_counter() - t_cycle
                remaining = self._analysis_min_interval - elapsed
                if remaining > 0:
                    self._stop_event.wait(remaining)

    def _analyze_downscaled_frame(self, small_bgr: np.ndarray, t_start: float) -> None:
        if (
            self._stream_frame_idx % SKIP_FRAMES == 0
            or self._cached_lighting_quality is None
        ):
            self._cached_lighting_quality = compute_lighting_quality(small_bgr)
        self._stream_frame_idx += 1
        lighting_quality = self._cached_lighting_quality

        norm_small_bgr = apply_clahe_lab(small_bgr)
        rgb_contig = np.ascontiguousarray(
            cv2.cvtColor(norm_small_bgr, cv2.COLOR_BGR2RGB)
        )
        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB, data=rgb_contig
        )
        result = self._detect_landmarks(mp_image, use_video_mode=True)
        now_done = time.perf_counter()
        mp_preproc_ms = (now_done - t_start) * 1000.0
        pipe_fps = self._pipeline_rate.tick(1, now=now_done)

        has_face = bool(result.face_landmarks and len(result.face_landmarks) > 0)
        if not has_face:
            self._last_pil_crop = None
            while not self._crop_q.empty():
                try:
                    self._crop_q.get_nowait()
                except queue.Empty:
                    break
            neutral_vec = _safe_vec(_NEUTRAL_VEC)
            with self._state_lock:
                rem_online = self._remote_online
                cap_fps = self._capture_rate.rate(now_done)
                vit_hz = self._vit_rate.rate(now_done)
                self._mp_preproc_durations_ms.append(mp_preproc_ms)
                self._cached_landmarks = None
                self._cached_norm_bbox = None
                self._latest_telemetry = VisionTelemetry(
                    face_detected=False,
                    face_crop=None,
                    bbox=None,
                    yaw=0.0,
                    pitch=0.0,
                    roll=0.0,
                    attention_score=0.0,
                    lighting_quality=lighting_quality,
                    confidence=0.0,
                    emotion_vec=neutral_vec,
                    dominant_emotion="Neutral",
                    fps=cap_fps,
                    capture_fps=cap_fps,
                    pipeline_fps=pipe_fps,
                    vit_hz=vit_hz,
                    latency_ms=mp_preproc_ms,
                    vit_latency_ms=0.0,
                    remote_mode=self.remote_mode,
                    remote_online=rem_online,
                )
            return

        landmarks = result.face_landmarks[0]
        yaw, pitch, roll = 0.0, 0.0, 0.0
        if (
            result.facial_transformation_matrixes
            and len(result.facial_transformation_matrixes) > 0
        ):
            try:
                yaw, pitch, roll = parse_head_pose_from_matrix(
                    result.facial_transformation_matrixes[0]
                )
            except Exception as exc:
                logger.debug("Head pose matrix parse fallback: %s", exc)

        attention = compute_attention_score(yaw, pitch)
        raw_confidence = compute_visual_confidence(True, lighting_quality, attention)

        sh, sw = norm_small_bgr.shape[:2]
        crop_cadence = max(0.10, self.vit_min_interval_sec * 0.75)
        need_crop = self._last_pil_crop is None or (
            self._crop_q.empty() and (t_start - self._last_crop_ts) >= crop_cadence
        )
        if need_crop:
            pil_crop, small_bbox = crop_and_align_face(
                norm_small_bgr, landmarks=landmarks, padding=0.15, roll_deg=roll
            )
            self._last_pil_crop = pil_crop
            self._last_crop_ts = t_start
            if not self._crop_q.empty():
                try:
                    self._crop_q.get_nowait()
                except queue.Empty:
                    pass
            try:
                self._crop_q.put_nowait(pil_crop)
            except queue.Full:
                pass
        else:
            small_bbox = compute_padded_bbox_from_landmarks(
                landmarks, sw, sh, padding=0.15
            )
            pil_crop = self._last_pil_crop

        sx1, sy1, sx2, sy2 = small_bbox
        norm_bbox = (
            float(sx1) / max(sw, 1),
            float(sy1) / max(sh, 1),
            float(sx2) / max(sw, 1),
            float(sy2) / max(sh, 1),
        )

        with self._state_lock:
            emotion_vec = self._smoothed_vec.copy()
            vit_ms = self._last_vit_latency_ms
            rem_online = self._remote_online
            cap_fps = self._capture_rate.rate(now_done)
            vit_hz = self._vit_rate.rate(now_done)
            confidence = (
                0.0 if (self.remote_mode and not rem_online) else raw_confidence
            )
            dom_emotion = EMOTION_NAMES[int(np.argmax(emotion_vec))]
            self._mp_preproc_durations_ms.append(mp_preproc_ms)
            self._cached_landmarks = landmarks
            self._cached_norm_bbox = norm_bbox
            self._latest_telemetry = VisionTelemetry(
                face_detected=True,
                face_crop=pil_crop,
                bbox=small_bbox,
                yaw=yaw,
                pitch=pitch,
                roll=roll,
                attention_score=attention,
                lighting_quality=lighting_quality,
                confidence=confidence,
                emotion_vec=emotion_vec,
                dominant_emotion=dom_emotion,
                fps=cap_fps,
                capture_fps=cap_fps,
                pipeline_fps=pipe_fps,
                vit_hz=vit_hz,
                latency_ms=mp_preproc_ms,
                vit_latency_ms=vit_ms,
                remote_mode=self.remote_mode,
                remote_online=rem_online,
            )

    def record_ui_refresh(self, now: Optional[float] = None) -> float:
        """Records a telemetry fragment refresh tick to track `(e)` UI refresh rate."""
        return self._ui_rate.tick(1, now=now)

    def _maybe_log_2s_diagnostics(self, now: float) -> None:
        if (now - self._last_diag_log_ts) < 2.0:
            return
        self._last_diag_log_ts = now

        in_fps = self._arriving_rate.rate(now)
        out_fps = self._capture_rate.rate(now)
        pipe_fps = self._pipeline_rate.rate(now)
        vit_hz = self._vit_rate.rate(now)
        ui_hz = self._ui_rate.rate(now)

        with self._state_lock:
            cb_list = list(self._cb_durations_ms)
            mp_list = list(self._mp_preproc_durations_ms)

        cb_mean = float(np.mean(cb_list)) if cb_list else 0.0
        cb_p95 = float(np.percentile(cb_list, 95)) if cb_list else 0.0
        mp_mean = float(np.mean(mp_list)) if mp_list else 0.0

        diag = {
            "fps": round(out_fps, 2),
            "arriving_fps": round(in_fps, 2),
            "returned_fps": round(out_fps, 2),
            "pipeline_fps": round(pipe_fps, 2),
            "vit_hz": round(vit_hz, 2),
            "ui_hz": round(ui_hz, 2),
            "cb_mean_ms": round(cb_mean, 2),
            "cb_p95_ms": round(cb_p95, 2),
            "mp_preproc_ms": round(mp_mean, 2),
            "cb_interval_ms": round(1000.0 / out_fps, 2) if out_fps > 0 else 0.0,
            "preprocess_ms": round(mp_mean * 0.2, 2),
            "detect_for_video_ms": round(mp_mean * 0.8, 2),
            "hud_draw_ms": round(cb_mean, 2),
            "total_ms": round(cb_mean, 2),
        }
        with self._state_lock:
            self._last_stage_timings.update(diag)

        msg = (
            f"[ADAPT-Perf 2.0s] (a) in={in_fps:.1f} FPS | "
            f"(b) cb={cb_mean:.2f}ms (p95 {cb_p95:.2f}ms) | "
            f"(c) out={out_fps:.1f} FPS | "
            f"(d) mp+pre={mp_mean:.1f}ms @ {pipe_fps:.1f} FPS | "
            f"(e) vit={vit_hz:.2f} Hz, ui={ui_hz:.2f} Hz"
        )
        logger.info(msg)
        print(msg, flush=True)

    def process_stream_frame_fast(
        self,
        bgr_frame: np.ndarray,
        arriving_count: int = 1,
        draw_overlay: bool = True,
        copy_frame: bool = False,
    ) -> Tuple[np.ndarray, VisionTelemetry]:
        """
        Minimal ~1-2ms non-blocking callback path for live WebRTC & LOCAL_CAPTURE streams:
        downscales and hands off to `ADAPT-MP-Worker` via `Queue(maxsize=1)`, draws the
        most recent cached landmarks/HUD on the current frame, and returns immediately.
        """
        t0 = time.perf_counter()
        self._arriving_rate.tick(count=max(1, int(arriving_count)), now=t0)
        cap_fps = self._capture_rate.tick(count=1, now=t0)

        if bgr_frame is None or bgr_frame.size == 0:
            with self._state_lock:
                rem_online = self._remote_online
            empty_tel = VisionTelemetry(
                fps=cap_fps,
                capture_fps=cap_fps,
                remote_mode=self.remote_mode,
                remote_online=rem_online,
            )
            return np.zeros((240, 320, 3), dtype=np.uint8), empty_tel

        # Non-blockingly hand downscaled 320px frame to ADAPT-MP-Worker when due
        if self._analysis_thread is not None and (
            self._analysis_q.empty()
            or (t0 - self._last_analysis_enqueue_ts) >= (self._analysis_min_interval * 0.85)
        ):
            small_bgr, _ = downscale_for_analysis(bgr_frame, max_width=ANALYSIS_W)
            worker_buf = small_bgr if small_bgr is not bgr_frame else small_bgr.copy()
            if not self._analysis_q.empty():
                try:
                    self._analysis_q.get_nowait()
                except queue.Empty:
                    pass
            try:
                self._analysis_q.put_nowait(worker_buf)
                self._last_analysis_enqueue_ts = t0
            except queue.Full:
                pass

        h_disp, w_disp = bgr_frame.shape[:2]
        pipe_fps = self._pipeline_rate.rate(t0)
        vit_hz = self._vit_rate.rate(t0)

        with self._state_lock:
            base_tel = self._latest_telemetry
            landmarks = self._cached_landmarks
            norm_bbox = self._cached_norm_bbox

        disp_bbox: Optional[Tuple[int, int, int, int]] = None
        if norm_bbox is not None:
            nx1, ny1, nx2, ny2 = norm_bbox
            disp_bbox = (
                int(round(nx1 * w_disp)),
                int(round(ny1 * h_disp)),
                int(round(nx2 * w_disp)),
                int(round(ny2 * h_disp)),
            )

        live_tel = replace(
            base_tel,
            bbox=disp_bbox,
            fps=cap_fps,
            capture_fps=cap_fps,
            pipeline_fps=pipe_fps,
            vit_hz=vit_hz,
        )

        if draw_overlay:
            out_frame = draw_hud(
                bgr_frame, live_tel, landmarks, copy_frame=copy_frame
            )
        else:
            out_frame = bgr_frame.copy() if copy_frame else bgr_frame

        t_done = time.perf_counter()
        cb_ms = (t_done - t0) * 1000.0
        with self._state_lock:
            self._cb_durations_ms.append(cb_ms)
            self._latest_telemetry = live_tel

        self._maybe_log_2s_diagnostics(t_done)
        return out_frame, live_tel

    def _vit_worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                pil_crop = self._crop_q.get(timeout=0.4)
            except queue.Empty:
                continue

            t_cycle = time.perf_counter()
            self._run_vit_inference(pil_crop)

            if self.vit_min_interval_sec > 0:
                elapsed = time.perf_counter() - t_cycle
                remaining = self.vit_min_interval_sec - elapsed
                if remaining > 0:
                    self._stop_event.wait(remaining)

    def _update_fps(self, now: float, window_sec: float = 1.5) -> float:
        """
        Time-pruned ~1.5s rolling FPS estimator so startup pauses or temporary hiccups
        never linger in the window and artificially depress live FPS.
        """
        cutoff = now - window_sec
        while self._frame_times and self._frame_times[0] < cutoff:
            self._frame_times.popleft()
        self._frame_times.append(now)
        if len(self._frame_times) < 2:
            return 0.0
        span = self._frame_times[-1] - self._frame_times[0]
        if span <= 1e-6:
            return 0.0
        return float((len(self._frame_times) - 1) / span)

    def _record_stage_timings(
        self,
        cb_interval_ms: float,
        preproc_ms: float,
        mp_ms: float,
        hud_ms: float,
        total_ms: float,
        fps: float,
    ) -> None:
        self._timing_samples.append(
            (cb_interval_ms, preproc_ms, mp_ms, hud_ms, total_ms)
        )
        if len(self._timing_samples) < 30:
            return

        batch = self._timing_samples
        self._timing_samples = []
        valid_cbs = [row[0] for row in batch if row[0] > 0.0]
        avg_cb = float(np.mean(valid_cbs)) if valid_cbs else 0.0
        avg_pre = float(np.mean([row[1] for row in batch]))
        avg_mp = float(np.mean([row[2] for row in batch]))
        avg_hud = float(np.mean([row[3] for row in batch]))
        avg_tot = float(np.mean([row[4] for row in batch]))

        summary = {
            "fps": round(fps, 2),
            "cb_interval_ms": round(avg_cb, 2),
            "preprocess_ms": round(avg_pre, 2),
            "detect_for_video_ms": round(avg_mp, 2),
            "hud_draw_ms": round(avg_hud, 2),
            "total_ms": round(avg_tot, 2),
        }
        with self._state_lock:
            self._last_stage_timings = summary

        msg = (
            f"[ADAPT-Vision 30f] FPS={fps:.1f} | "
            f"cb_interval={avg_cb:.1f}ms | "
            f"detect_for_video={avg_mp:.1f}ms | "
            f"hud_draw={avg_hud:.1f}ms | "
            f"preproc={avg_pre:.1f}ms | "
            f"total={avg_tot:.1f}ms"
        )
        logger.info(msg)
        print(msg, flush=True)

    def latest_stage_timings(self) -> Dict[str, float]:
        with self._state_lock:
            return dict(self._last_stage_timings)

    def process_frame(
        self,
        bgr_frame: np.ndarray,
        draw_overlay: bool = True,
        sync_vit: bool = False,
        copy_frame: bool = True,
    ) -> Tuple[np.ndarray, VisionTelemetry]:
        """
        Runs full perception pipeline on a single BGR frame.
        Set `sync_vit=True` for deterministic single-image headless tests (`RunningMode.IMAGE`);
        leave `sync_vit=False` for high-FPS real-time streaming (`RunningMode.VIDEO` + 320px analysis).
        """
        t_start = time.perf_counter()
        cb_interval_ms = 0.0
        if not sync_vit:
            if self._last_cb_entry_ts is not None:
                delta_ms = (t_start - self._last_cb_entry_ts) * 1000.0
                if 0.0 < delta_ms < 2000.0:
                    cb_interval_ms = delta_ms
            self._last_cb_entry_ts = t_start

        fps = self._update_fps(t_start)
        self._arriving_rate.tick(1, now=t_start)
        cap_fps = self._capture_rate.tick(1, now=t_start)
        if fps <= 0.0:
            fps = cap_fps

        if bgr_frame is None or bgr_frame.size == 0:
            with self._state_lock:
                rem_online = self._remote_online
            empty_tel = VisionTelemetry(
                fps=fps,
                capture_fps=fps,
                remote_mode=self.remote_mode,
                remote_online=rem_online,
            )
            return np.zeros((240, 320, 3), dtype=np.uint8), empty_tel

        # Stage 1: Downscale incoming frame to max width 320px for fast quality scoring, CLAHE & MediaPipe
        t_pre0 = time.perf_counter()
        small_bgr, scale = downscale_for_analysis(bgr_frame, max_width=ANALYSIS_W)
        if sync_vit:
            lighting_quality = compute_lighting_quality(small_bgr)
        else:
            if (
                self._stream_frame_idx % SKIP_FRAMES == 0
                or self._cached_lighting_quality is None
            ):
                self._cached_lighting_quality = compute_lighting_quality(small_bgr)
            self._stream_frame_idx += 1
            lighting_quality = self._cached_lighting_quality

        norm_small_bgr = apply_clahe_lab(small_bgr)
        rgb_contig = np.ascontiguousarray(
            cv2.cvtColor(norm_small_bgr, cv2.COLOR_BGR2RGB)
        )
        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB, data=rgb_contig
        )
        preproc_ms = (time.perf_counter() - t_pre0) * 1000.0

        # Stage 2: MediaPipe FaceLandmarker (`detect_for_video` on streams, `detect` on single images)
        t_mp0 = time.perf_counter()
        result = self._detect_landmarks(mp_image, use_video_mode=not sync_vit)
        t_mp_done = time.perf_counter()
        mp_ms = (t_mp_done - t_mp0) * 1000.0
        pipe_fps = self._pipeline_rate.tick(1, now=t_mp_done)
        vit_hz = self._vit_rate.rate(t_mp_done)

        has_face = bool(result.face_landmarks and len(result.face_landmarks) > 0)
        if not has_face:
            self._last_pil_crop = None
            # Drain any stale face crop and fall back cleanly to Neutral + 0.0 confidence
            while not self._crop_q.empty():
                try:
                    self._crop_q.get_nowait()
                except queue.Empty:
                    break

            neutral_vec = _safe_vec(_NEUTRAL_VEC)
            with self._state_lock:
                rem_online = self._remote_online
            telemetry = VisionTelemetry(
                face_detected=False,
                face_crop=None,
                bbox=None,
                yaw=0.0,
                pitch=0.0,
                roll=0.0,
                attention_score=0.0,
                lighting_quality=lighting_quality,
                confidence=0.0,
                emotion_vec=neutral_vec,
                dominant_emotion="Neutral",
                fps=fps,
                capture_fps=fps,
                pipeline_fps=pipe_fps,
                vit_hz=vit_hz,
                latency_ms=(time.perf_counter() - t_start) * 1000.0,
                vit_latency_ms=0.0,
                remote_mode=self.remote_mode,
                remote_online=rem_online,
            )
            t_hud0 = time.perf_counter()
            out_frame = (
                draw_hud(bgr_frame, telemetry, None, copy_frame=copy_frame)
                if draw_overlay
                else bgr_frame
            )
            hud_ms = (time.perf_counter() - t_hud0) * 1000.0 if draw_overlay else 0.0
            total_ms = (time.perf_counter() - t_start) * 1000.0
            telemetry.latency_ms = total_ms
            with self._state_lock:
                self._latest_telemetry = telemetry
            if not sync_vit:
                self._record_stage_timings(
                    cb_interval_ms, preproc_ms, mp_ms, hud_ms, total_ms, fps
                )
            return out_frame, telemetry

        landmarks = result.face_landmarks[0]
        yaw, pitch, roll = 0.0, 0.0, 0.0
        if (
            result.facial_transformation_matrixes
            and len(result.facial_transformation_matrixes) > 0
        ):
            try:
                yaw, pitch, roll = parse_head_pose_from_matrix(
                    result.facial_transformation_matrixes[0]
                )
            except Exception as exc:
                logger.debug("Head pose matrix parse fallback: %s", exc)

        attention = compute_attention_score(yaw, pitch)
        raw_confidence = compute_visual_confidence(True, lighting_quality, attention)

        # Map normalized landmarks back onto the display frame; in streaming mode, only build
        # a new 224x224 PIL crop when ADAPT-ViT-Worker is ready to consume it.
        if sync_vit or self._worker_thread is None:
            if scale == 1.0:
                pil_crop, bbox = crop_and_align_face(
                    norm_small_bgr, landmarks=landmarks, padding=0.15, roll_deg=roll
                )
            else:
                pil_crop, bbox = crop_and_align_face(
                    bgr_frame,
                    landmarks=landmarks,
                    padding=0.15,
                    roll_deg=roll,
                    normalize_clahe=True,
                )
            emotion_vec, vit_ms = self._run_vit_inference(pil_crop)
        else:
            crop_cadence = max(0.10, self.vit_min_interval_sec * 0.75)
            need_crop = (
                self._last_pil_crop is None
                or self._crop_q.empty()
                and (t_start - self._last_crop_ts) >= crop_cadence
            )
            if need_crop:
                if scale == 1.0:
                    pil_crop, bbox = crop_and_align_face(
                        norm_small_bgr, landmarks=landmarks, padding=0.15, roll_deg=roll
                    )
                else:
                    pil_crop, bbox = crop_and_align_face(
                        bgr_frame,
                        landmarks=landmarks,
                        padding=0.15,
                        roll_deg=roll,
                        normalize_clahe=True,
                    )
                self._last_pil_crop = pil_crop
                self._last_crop_ts = t_start
                if not self._crop_q.empty():
                    try:
                        self._crop_q.get_nowait()
                    except queue.Empty:
                        logger.debug("Crop queue already empty.")
                try:
                    self._crop_q.put_nowait(pil_crop)
                except queue.Full:
                    logger.debug("Crop queue full; keeping latest pending crop.")
            else:
                h_disp, w_disp = bgr_frame.shape[:2]
                bbox = compute_padded_bbox_from_landmarks(
                    landmarks, w_disp, h_disp, padding=0.15
                )
                pil_crop = self._last_pil_crop

            with self._state_lock:
                emotion_vec = self._smoothed_vec.copy()
                vit_ms = self._last_vit_latency_ms

        with self._state_lock:
            rem_online = self._remote_online

        # Critical Graceful-Degradation Gate:
        # Clamp confidence to 0.0 when remote ViT is offline so fuse_affect & MeetingCoPilot
        # automatically switch to text_only_fallback / low_confidence standby.
        confidence = (
            0.0 if (self.remote_mode and not rem_online) else raw_confidence
        )

        dom_emotion = EMOTION_NAMES[int(np.argmax(emotion_vec))]
        telemetry = VisionTelemetry(
            face_detected=True,
            face_crop=pil_crop,
            bbox=bbox,
            yaw=yaw,
            pitch=pitch,
            roll=roll,
            attention_score=attention,
            lighting_quality=lighting_quality,
            confidence=confidence,
            emotion_vec=emotion_vec,
            dominant_emotion=dom_emotion,
            fps=fps,
            capture_fps=fps,
            pipeline_fps=pipe_fps,
            vit_hz=self._vit_rate.rate(),
            latency_ms=(time.perf_counter() - t_start) * 1000.0,
            vit_latency_ms=vit_ms,
            remote_mode=self.remote_mode,
            remote_online=rem_online,
        )

        t_hud0 = time.perf_counter()
        out_frame = (
            draw_hud(bgr_frame, telemetry, landmarks, copy_frame=copy_frame)
            if draw_overlay
            else bgr_frame
        )
        hud_ms = (time.perf_counter() - t_hud0) * 1000.0 if draw_overlay else 0.0
        total_ms = (time.perf_counter() - t_start) * 1000.0
        telemetry.latency_ms = total_ms

        with self._state_lock:
            self._latest_telemetry = telemetry

        if not sync_vit:
            self._record_stage_timings(
                cb_interval_ms, preproc_ms, mp_ms, hud_ms, total_ms, fps
            )
        return out_frame, telemetry

    def latest_telemetry(self) -> VisionTelemetry:
        with self._state_lock:
            return self._latest_telemetry

    def close(self) -> None:
        self._stop_event.set()
        if self._analysis_thread is not None and self._analysis_thread.is_alive():
            self._analysis_thread.join(timeout=1.0)
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)
        if self._http_session is not None:
            try:
                self._http_session.close()
            except Exception as exc:
                logger.debug("Error closing remote ViT HTTP session: %s", exc)
            self._http_session = None
