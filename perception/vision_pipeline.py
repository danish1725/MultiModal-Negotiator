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

from core.constants import EMOTION_EPS, EMOTION_NAMES, _NEUTRAL_VEC
from perception.preprocess import (
    TemporalEmotionSmoother,
    _safe_vec,
    apply_clahe_lab,
    compute_lighting_quality,
    crop_and_align_face,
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

# Representative subset of MediaPipe 478 face-mesh indices for a clean HUD overlay
KEY_MESH_INDICES: Tuple[int, ...] = (
    # Jaw & contour
    10, 152, 234, 454, 127, 356, 172, 397,
    # Left & right eyes
    33, 133, 159, 145, 263, 362, 386, 374,
    # Eyebrows
    70, 105, 107, 300, 334, 336,
    # Nose bridge & tip
    1, 2, 4, 6, 168, 98, 327,
    # Mouth outer/inner corners
    61, 291, 0, 17, 13, 14,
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
    """Loads `trpakov/vit-face-expression` preferring local HuggingFace cache."""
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
    LAB CLAHE -> MediaPipe FaceLandmarker (3D pose, landmarks, PIL crop) ->
    throttled background ViT facial expression classifier + 5s EMA temporal smoother.
    """

    def __init__(
        self,
        vision_pipe=None,
        model_path: str = DEFAULT_FACE_LANDMARKER_PATH,
        window_seconds: float = 5.0,
        ema_alpha: float = 0.35,
        vit_min_interval_sec: float = 0.20,
        enable_background_vit: bool = True,
    ):
        self.model_path = ensure_face_landmarker_model(model_path)
        self.vision_pipe = (
            vision_pipe if vision_pipe is not None else load_vit_emotion_pipeline()
        )
        self.smoother = TemporalEmotionSmoother(
            window_seconds=window_seconds, alpha=ema_alpha
        )
        self.vit_min_interval_sec = float(vit_min_interval_sec)

        self._landmarker = self._create_landmarker(self.model_path)
        self._landmarker_lock = threading.Lock()

        self._state_lock = threading.Lock()
        self._latest_telemetry = VisionTelemetry()
        self._smoothed_vec = _safe_vec(_NEUTRAL_VEC)
        self._last_vit_latency_ms = 0.0
        self._frame_times: collections.deque = collections.deque(maxlen=30)

        self._crop_q: queue.Queue = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        if enable_background_vit:
            self._worker_thread = threading.Thread(
                target=self._vit_worker, name="ADAPT-ViT-Worker", daemon=True
            )
            self._worker_thread.start()

    @staticmethod
    def _create_landmarker(model_path: str):
        import mediapipe as mp

        with open(model_path, "rb") as f:
            model_bytes = f.read()

        base_options = mp.tasks.BaseOptions(model_asset_buffer=model_bytes)
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        return mp.tasks.vision.FaceLandmarker.create_from_options(options)

    def _vit_worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                pil_crop = self._crop_q.get(timeout=0.4)
            except queue.Empty:
                continue

            t0 = time.perf_counter()
            try:
                raw_vec = classify_face_crop(pil_crop, self.vision_pipe)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                with self._state_lock:
                    self._smoothed_vec = self.smoother.update(raw_vec)
                    self._last_vit_latency_ms = elapsed_ms
            except Exception as exc:
                logger.warning("Background ViT inference error: %s", exc)

            if self.vit_min_interval_sec > 0:
                time.sleep(self.vit_min_interval_sec)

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
        Set `sync_vit=True` for deterministic single-image headless tests;
        leave `sync_vit=False` for high-FPS real-time streaming.
        """
        import mediapipe as mp

        t_start = time.perf_counter()
        fps = self._update_fps(t_start)

        if bgr_frame is None or bgr_frame.size == 0:
            empty_tel = VisionTelemetry(fps=fps)
            return np.zeros((240, 320, 3), dtype=np.uint8), empty_tel

        lighting_quality = compute_lighting_quality(bgr_frame)
        norm_bgr = apply_clahe_lab(bgr_frame)
        rgb_contig = np.ascontiguousarray(cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_contig)

        with self._landmarker_lock:
            result = self._landmarker.detect(mp_image)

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
        confidence = compute_visual_confidence(True, lighting_quality, attention)
        pil_crop, bbox = crop_and_align_face(
            norm_bgr, landmarks=landmarks, padding=0.15, roll_deg=roll
        )

        if sync_vit or self._worker_thread is None:
            t_vit = time.perf_counter()
            raw_vec = classify_face_crop(pil_crop, self.vision_pipe)
            vit_ms = (time.perf_counter() - t_vit) * 1000.0
            with self._state_lock:
                emotion_vec = self.smoother.update(raw_vec)
                self._smoothed_vec = emotion_vec
                self._last_vit_latency_ms = vit_ms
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
        with self._landmarker_lock:
            if self._landmarker is not None:
                try:
                    self._landmarker.close()
                except Exception as exc:
                    logger.debug("Error closing FaceLandmarker: %s", exc)
                self._landmarker = None
