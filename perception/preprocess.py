"""
perception/preprocess.py
------------------------
Algorithmic computer vision preprocessing for ADAPT:
- LAB-space CLAHE lighting normalization
- Luminance + Laplacian sharpness lighting quality metric in [0, 1]
- 15%-padded face bounding-box crop & in-plane roll alignment -> PIL.Image
- 5-second sliding-window Exponential Moving Average (EMA) affect smoother
"""

import collections
import math
import time
from typing import Iterable, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from core.constants import ANALYSIS_W, EMOTION_EPS, NUM_EMOTIONS, _NEUTRAL_VEC


def downscale_for_analysis(
    bgr_frame: np.ndarray,
    max_width: int = ANALYSIS_W,
) -> Tuple[np.ndarray, float]:
    """
    Downscales `bgr_frame` proportionally so width <= `max_width` (default 320px)
    for lightweight CPU quality scoring, CLAHE, and MediaPipe inference.
    Returns `(downscaled_bgr, scale_factor)`.
    """
    if bgr_frame is None or bgr_frame.size == 0:
        raise ValueError("downscale_for_analysis requires a non-empty BGR frame.")
    h, w = bgr_frame.shape[:2]
    if max_width <= 0 or w <= max_width:
        return bgr_frame, 1.0
    scale = float(max_width) / float(w)
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(bgr_frame, (int(max_width), new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def _safe_vec(v) -> np.ndarray:
    """Normalizes a 7-class affect vector safely, guarding against NaN/zero division."""
    arr = np.nan_to_num(np.asarray(v, dtype="float32"), nan=EMOTION_EPS)
    if arr.shape != (NUM_EMOTIONS,):
        return np.asarray(_NEUTRAL_VEC, dtype="float32")
    arr = np.maximum(arr, EMOTION_EPS)
    total = float(arr.sum())
    if total <= 0.0 or not np.isfinite(total):
        return np.asarray(_NEUTRAL_VEC, dtype="float32")
    return (arr / total).astype("float32")


def apply_clahe_lab(
    bgr_frame: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """
    Applies Contrast Limited Adaptive Histogram Equalization (CLAHE) to the
    L-channel in CIE LAB color space so dim environments remain recognizable.
    """
    if bgr_frame is None or bgr_frame.size == 0:
        raise ValueError("apply_clahe_lab requires a non-empty BGR frame.")
    if bgr_frame.ndim != 3 or bgr_frame.shape[2] != 3:
        raise ValueError(f"Expected 3-channel BGR image, got shape {bgr_frame.shape}.")

    lab = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid_size)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def assess_frame_quality(bgr_frame: np.ndarray) -> dict:
    """
    Evaluates frame exposure (mean luminance) and focus sharpness (Laplacian variance),
    returning component metrics and an overall `lighting_quality` score in [0.0, 1.0].
    """
    if bgr_frame is None or bgr_frame.size == 0:
        return {
            "lighting_quality": 0.0,
            "mean_luminance": 0.0,
            "laplacian_var": 0.0,
            "exposure_score": 0.0,
            "sharpness_score": 0.0,
        }

    gray = (
        cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
        if bgr_frame.ndim == 3
        else bgr_frame
    )
    mean_lum = float(np.mean(gray))
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Exposure curve: ideal luminance band [75, 190], tapering smoothly to 0 at extremes
    if mean_lum < 75.0:
        exposure_score = float(np.clip(mean_lum / 75.0, 0.0, 1.0))
    elif mean_lum > 190.0:
        exposure_score = float(np.clip((255.0 - mean_lum) / 65.0, 0.0, 1.0))
    else:
        exposure_score = 1.0

    # Sharpness curve: Laplacian variance >= 110 reaches full score
    sharpness_score = float(np.clip(lap_var / 110.0, 0.0, 1.0))

    lighting_quality = float(
        np.clip(0.60 * exposure_score + 0.40 * sharpness_score, 0.0, 1.0)
    )
    return {
        "lighting_quality": lighting_quality,
        "mean_luminance": mean_lum,
        "laplacian_var": lap_var,
        "exposure_score": exposure_score,
        "sharpness_score": sharpness_score,
    }


def compute_lighting_quality(bgr_frame: np.ndarray) -> float:
    """Returns scalar `lighting_quality` in [0.0, 1.0]."""
    return assess_frame_quality(bgr_frame)["lighting_quality"]


def _extract_xy_points(
    landmarks: Sequence, frame_w: int, frame_h: int
) -> np.ndarray:
    """Converts normalized MediaPipe landmarks or pixel (x, y) pairs to pixel coords."""
    if not landmarks:
        return np.empty((0, 2), dtype="float32")
    first = landmarks[0]
    if hasattr(first, "x") and hasattr(first, "y"):
        pts = [(lm.x * frame_w, lm.y * frame_h) for lm in landmarks]
        return np.asarray(pts, dtype="float32")

    pts = []
    for lm in landmarks:
        x_val, y_val = float(lm[0]), float(lm[1])
        if 0.0 <= x_val <= 1.05 and 0.0 <= y_val <= 1.05:
            pts.append((x_val * frame_w, y_val * frame_h))
        else:
            pts.append((x_val, y_val))
    return np.asarray(pts, dtype="float32")


def compute_padded_bbox_from_landmarks(
    landmarks: Sequence,
    frame_w: int,
    frame_h: int,
    padding: float = 0.15,
) -> Tuple[int, int, int, int]:
    """
    Computes the 15%-padded display-frame `(x1, y1, x2, y2)` bounding box directly
    from normalized MediaPipe landmarks without image warping or PIL conversion.
    """
    if not landmarks:
        return (0, 0, min(1, frame_w), min(1, frame_h))
    first = landmarks[0]
    if hasattr(first, "x") and hasattr(first, "y"):
        xs = [lm.x for lm in landmarks]
        ys = [lm.y for lm in landmarks]
        rx1, rx2 = float(min(xs)) * frame_w, float(max(xs)) * frame_w
        ry1, ry2 = float(min(ys)) * frame_h, float(max(ys)) * frame_h
    else:
        pts = _extract_xy_points(landmarks, frame_w, frame_h)
        rx1, ry1 = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
        rx2, ry2 = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))

    box_w = max(rx2 - rx1, 2.0)
    box_h = max(ry2 - ry1, 2.0)
    pad_x = box_w * float(padding)
    pad_y = box_h * float(padding)

    x1 = max(0, int(math.floor(rx1 - pad_x)))
    y1 = max(0, int(math.floor(ry1 - pad_y)))
    x2 = min(frame_w, int(math.ceil(rx2 + pad_x)))
    y2 = min(frame_h, int(math.ceil(ry2 + pad_y)))
    if x2 <= x1:
        x2 = min(frame_w, x1 + 1)
    if y2 <= y1:
        y2 = min(frame_h, y1 + 1)
    return (x1, y1, x2, y2)


def crop_and_align_face(
    bgr_frame: np.ndarray,
    landmarks: Optional[Sequence] = None,
    bbox: Optional[Tuple[int, int, int, int]] = None,
    padding: float = 0.15,
    roll_deg: Optional[float] = None,
    target_size: Optional[Tuple[int, int]] = (224, 224),
    normalize_clahe: bool = False,
) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
    """
    Computes a 15%-padded face bounding box from landmarks or explicit bbox,
    optionally aligns in-plane head roll so eyes are horizontal, and returns
    (PIL.Image RGB crop, clamped pixel bbox (x1, y1, x2, y2)).
    """
    if bgr_frame is None or bgr_frame.size == 0:
        raise ValueError("crop_and_align_face requires a non-empty BGR frame.")

    h, w = bgr_frame.shape[:2]
    pts: Optional[np.ndarray] = None

    if bbox is not None:
        rx1, ry1, rx2, ry2 = [float(c) for c in bbox]
    elif landmarks is not None and len(landmarks) > 0:
        pts = _extract_xy_points(landmarks, w, h)
        rx1, ry1 = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
        rx2, ry2 = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
    else:
        raise ValueError("Either `landmarks` or `bbox` must be provided.")

    # Estimate in-plane eye roll if MediaPipe 468/478 face landmarks are available
    if roll_deg is None and pts is not None and len(pts) > 263:
        left_eye = pts[33]   # Subject's right / image-left outer eye corner
        right_eye = pts[263]  # Subject's left / image-right outer eye corner
        dx = float(right_eye[0] - left_eye[0])
        dy = float(right_eye[1] - left_eye[1])
        if abs(dx) > 1e-3:
            roll_deg = math.degrees(math.atan2(dy, dx))

    box_w = max(rx2 - rx1, 2.0)
    box_h = max(ry2 - ry1, 2.0)
    pad_x = box_w * float(padding)
    pad_y = box_h * float(padding)

    x1 = max(0, int(math.floor(rx1 - pad_x)))
    y1 = max(0, int(math.floor(ry1 - pad_y)))
    x2 = min(w, int(math.ceil(rx2 + pad_x)))
    y2 = min(h, int(math.ceil(ry2 + pad_y)))

    if x2 <= x1:
        x2 = min(w, x1 + 1)
    if y2 <= y1:
        y2 = min(h, y1 + 1)

    crop_bgr = bgr_frame[y1:y2, x1:x2]
    if roll_deg is not None and 1.5 < abs(float(roll_deg)) < 60.0:
        # Rotate only a local margin around the face ROI instead of warping the entire frame
        margin = int(math.ceil(0.45 * max(x2 - x1, y2 - y1)))
        wx1 = max(0, x1 - margin)
        wy1 = max(0, y1 - margin)
        wx2 = min(w, x2 + margin)
        wy2 = min(h, y2 + margin)
        sub_bgr = bgr_frame[wy1:wy2, wx1:wx2]
        sh, sw = sub_bgr.shape[:2]
        local_cx = 0.5 * ((x1 - wx1) + (x2 - wx1))
        local_cy = 0.5 * ((y1 - wy1) + (y2 - wy1))
        rot_mat = cv2.getRotationMatrix2D((local_cx, local_cy), float(roll_deg), 1.0)
        warped_sub = cv2.warpAffine(
            sub_bgr,
            rot_mat,
            (sw, sh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        crop_bgr = warped_sub[y1 - wy1 : y2 - wy1, x1 - wx1 : x2 - wx1]
    if normalize_clahe and crop_bgr.size > 0:
        crop_bgr = apply_clahe_lab(crop_bgr)
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    pil_crop = Image.fromarray(crop_rgb)
    if target_size is not None:
        pil_crop = pil_crop.resize(target_size, Image.Resampling.BILINEAR)

    return pil_crop, (x1, y1, x2, y2)


class TemporalEmotionSmoother:
    """
    5-second sliding-window Exponential Moving Average (EMA) smoother
    for 7-dimensional emotion probability distributions.
    """

    def __init__(self, window_seconds: float = 5.0, alpha: float = 0.35):
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive.")
        if not (0.0 < alpha <= 1.0):
            raise ValueError("alpha must be in (0.0, 1.0].")
        self.window_seconds = float(window_seconds)
        self.alpha = float(alpha)
        self._samples: collections.deque = collections.deque()

    def reset(self) -> None:
        self._samples.clear()

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()

    def update(
        self, emotion_vec: Union[Sequence[float], np.ndarray], timestamp: Optional[float] = None
    ) -> np.ndarray:
        now = time.monotonic() if timestamp is None else float(timestamp)
        clean = _safe_vec(emotion_vec)
        self._prune(now)
        self._samples.append((now, clean))
        return self._compute_ema()

    def current(self, timestamp: Optional[float] = None) -> np.ndarray:
        now = time.monotonic() if timestamp is None else float(timestamp)
        self._prune(now)
        if not self._samples:
            return _safe_vec(_NEUTRAL_VEC)
        return self._compute_ema()

    def _compute_ema(self) -> np.ndarray:
        if not self._samples:
            return _safe_vec(_NEUTRAL_VEC)
        ema = self._samples[0][1].copy()
        for _, sample in list(self._samples)[1:]:
            ema = (self.alpha * sample) + ((1.0 - self.alpha) * ema)
        return _safe_vec(ema)
