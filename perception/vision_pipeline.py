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
from dataclasses import dataclass, field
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
) -> np.ndarray:
    """
    Draws a clean tactical HUD overlay onto `bgr_frame`:
    bounding box, key face mesh landmarks, 3D head-pose vector, dominant emotion,
    visual confidence %, and live FPS.
    """
    canvas = bgr_frame.copy()
    h, w = canvas.shape[:2]

    # Top translucent telemetry bar
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, 36), (16, 13, 11), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)

    dom_color = HUD_EMOTION_BGR.get(telemetry.dominant_emotion, (210, 210, 210))
    conf_pct = int(round(telemetry.confidence * 100))
    header = (
        f"{telemetry.dominant_emotion.upper()} | "
        f"CONF {conf_pct}% | "
        f"FPS {telemetry.fps:.1f} ({telemetry.latency_ms:.0f}ms)"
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

    # Bottom pose & attention bar
    overlay_b = canvas.copy()
    cv2.rectangle(overlay_b, (0, h - 30), (w, h), (16, 13, 11), -1)
    cv2.addWeighted(overlay_b, 0.68, canvas, 0.32, 0, canvas)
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
            self._remote_online = self._check_remote_health()
        else:
            self.vision_pipe = (
                vision_pipe if vision_pipe is not None else load_vit_emotion_pipeline()
            )

        self.smoother = TemporalEmotionSmoother(
            window_seconds=window_seconds, alpha=ema_alpha
        )

        self._landmarker_lock = threading.Lock()
        self._video_landmarker = None
        self._image_landmarker = None
        self._last_video_ts_ms: int = 0
        if enable_background_vit:
            self._video_landmarker = self._create_landmarker_from_bytes(
                self._model_bytes, video_mode=True
            )
        else:
            self._image_landmarker = self._create_landmarker_from_bytes(
                self._model_bytes, video_mode=False
            )

        self._state_lock = threading.Lock()
        self._latest_telemetry = VisionTelemetry(
            remote_mode=self.remote_mode,
            remote_online=self._remote_online,
        )
        self._smoothed_vec = _safe_vec(_NEUTRAL_VEC)
        self._last_vit_latency_ms = 0.0
        self._frame_times: collections.deque = collections.deque(maxlen=30)
        self._stream_frame_idx: int = 0
        self._cached_lighting_quality: Optional[float] = None

        self._crop_q: queue.Queue = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        if enable_background_vit:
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
        with self._landmarker_lock:
            if use_video_mode:
                if self._video_landmarker is None:
                    self._video_landmarker = self._create_landmarker_from_bytes(
                        self._model_bytes, video_mode=True
                    )
                now_ms = int(time.monotonic() * 1000)
                ts_ms = (
                    now_ms
                    if now_ms > self._last_video_ts_ms
                    else (self._last_video_ts_ms + 1)
                )
                self._last_video_ts_ms = ts_ms
                return self._video_landmarker.detect_for_video(mp_image, ts_ms)

            if self._image_landmarker is None:
                self._image_landmarker = self._create_landmarker_from_bytes(
                    self._model_bytes, video_mode=False
                )
            return self._image_landmarker.detect(mp_image)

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
            with self._state_lock:
                emotion_vec = self.smoother.update(raw_vec)
                self._smoothed_vec = emotion_vec
                self._last_vit_latency_ms = elapsed_ms
            return emotion_vec.copy(), elapsed_ms
        except Exception as exc:
            logger.warning("Local ViT inference error: %s", exc)
            with self._state_lock:
                return self._smoothed_vec.copy(), self._last_vit_latency_ms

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

    def _update_fps(self, now: float) -> float:
        self._frame_times.append(now)
        if len(self._frame_times) < 2:
            return 0.0
        span = self._frame_times[-1] - self._frame_times[0]
        if span <= 1e-6:
            return 0.0
        return float((len(self._frame_times) - 1) / span)

    def process_frame(
        self,
        bgr_frame: np.ndarray,
        draw_overlay: bool = True,
        sync_vit: bool = False,
    ) -> Tuple[np.ndarray, VisionTelemetry]:
        """
        Runs full perception pipeline on a single BGR frame.
        Set `sync_vit=True` for deterministic single-image headless tests (`RunningMode.IMAGE`);
        leave `sync_vit=False` for high-FPS real-time streaming (`RunningMode.VIDEO` + 320px analysis).
        """
        import mediapipe as mp

        t_start = time.perf_counter()
        fps = self._update_fps(t_start)

        if bgr_frame is None or bgr_frame.size == 0:
            with self._state_lock:
                rem_online = self._remote_online
            empty_tel = VisionTelemetry(
                fps=fps,
                remote_mode=self.remote_mode,
                remote_online=rem_online,
            )
            return np.zeros((240, 320, 3), dtype=np.uint8), empty_tel

        # Downscale incoming frame to max width 320px for fast quality scoring, CLAHE, and MediaPipe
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
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_contig)

        result = self._detect_landmarks(mp_image, use_video_mode=not sync_vit)

        has_face = bool(result.face_landmarks and len(result.face_landmarks) > 0)
        if not has_face:
            # Drain any stale face crop and fall back cleanly to Neutral + 0.0 confidence
            while not self._crop_q.empty():
                try:
                    self._crop_q.get_nowait()
                except queue.Empty:
                    break

            neutral_vec = _safe_vec(_NEUTRAL_VEC)
            latency_ms = (time.perf_counter() - t_start) * 1000.0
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
                latency_ms=latency_ms,
                vit_latency_ms=0.0,
                remote_mode=self.remote_mode,
                remote_online=rem_online,
            )
            with self._state_lock:
                self._latest_telemetry = telemetry
            out_frame = draw_hud(bgr_frame, telemetry, None) if draw_overlay else bgr_frame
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

        # Map normalized landmarks back onto the full display frame for bbox & 224x224 PIL crop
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

        if sync_vit or self._worker_thread is None:
            emotion_vec, vit_ms = self._run_vit_inference(pil_crop)
        else:
            if not self._crop_q.empty():
                try:
                    self._crop_q.get_nowait()
                except queue.Empty:
                    logger.debug("Crop queue already empty.")
            try:
                self._crop_q.put_nowait(pil_crop)
            except queue.Full:
                logger.debug("Crop queue full; keeping latest pending crop.")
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
        latency_ms = (time.perf_counter() - t_start) * 1000.0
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
            latency_ms=latency_ms,
            vit_latency_ms=vit_ms,
            remote_mode=self.remote_mode,
            remote_online=rem_online,
        )
        with self._state_lock:
            self._latest_telemetry = telemetry

        out_frame = (
            draw_hud(bgr_frame, telemetry, landmarks) if draw_overlay else bgr_frame
        )
        return out_frame, telemetry

    def latest_telemetry(self) -> VisionTelemetry:
        with self._state_lock:
            return self._latest_telemetry

    def close(self) -> None:
        self._stop_event.set()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)
        if self._http_session is not None:
            try:
                self._http_session.close()
            except Exception as exc:
                logger.debug("Error closing remote ViT HTTP session: %s", exc)
            self._http_session = None
        with self._landmarker_lock:
            for attr in ("_video_landmarker", "_image_landmarker"):
                lm = getattr(self, attr, None)
                if lm is not None:
                    try:
                        lm.close()
                    except Exception as exc:
                        logger.debug("Error closing FaceLandmarker (%s): %s", attr, exc)
                    setattr(self, attr, None)
