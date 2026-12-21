"""
perception/screen_capture.py
----------------------------
Thread-safe screen-region capture (`mss`) and webcam/video fallback sources for
ADAPT Live Call & Meeting Co-Pilot Mode (Zoom, Google Meet, Microsoft Teams).
Feeds frames directly into `perception.vision_pipeline.VisionPerceptionPipeline`.
"""

import logging
import os
import threading
import time
from typing import Callable, Dict, Optional, Tuple, Union

import cv2
import numpy as np

from perception.vision_pipeline import (
    RollingRateCounter,
    VisionPerceptionPipeline,
    VisionTelemetry,
)

logger = logging.getLogger(__name__)

SCREEN_REGION_PRESETS: Tuple[str, ...] = (
    "Left Half of Screen",
    "Right Half of Screen",
    "Center Call Tile",
    "Full Primary Screen",
    "Custom Coordinates",
)


def build_headless_demo_frame(
    width: int = 640, height: int = 480, phase: float = 0.0
) -> np.ndarray:
    """
    Generates a clean synthetic portrait BGR frame so headless environments or
    machines without an active display/webcam never crash during Co-Pilot testing.
    """
    x_grad = np.linspace(34, 118, width, dtype=np.float32)
    y_grad = np.linspace(28, 98, height, dtype=np.float32)[:, None]
    bg = np.clip(0.5 * (x_grad + y_grad), 0, 255).astype(np.uint8)
    frame = cv2.merge([bg, bg, bg])

    dx = int(round(8.0 * np.sin(phase)))
    cx, cy = (width // 2) + dx, height // 2
    cv2.ellipse(frame, (cx, cy), (95, 125), 0, 0, 360, (145, 165, 195), -1, cv2.LINE_AA)
    cv2.circle(frame, (cx - 35, cy - 25), 12, (40, 45, 55), -1, cv2.LINE_AA)
    cv2.circle(frame, (cx + 35, cy - 25), 12, (40, 45, 55), -1, cv2.LINE_AA)
    cv2.ellipse(frame, (cx, cy + 40), (35, 14), 0, 10, 170, (70, 80, 140), 3, cv2.LINE_AA)
    cv2.line(frame, (cx, cy - 15), (cx - 5, cy + 15), (110, 125, 150), 2, cv2.LINE_AA)
    return frame


class ScreenCaptureSource:
    """
    Thread-safe `mss` screen region grabber.
    Uses `threading.local()` so each calling thread maintains its own OS handle
    (preventing Windows GDI thread-affinity errors in background workers).
    """

    def __init__(
        self,
        preset: str = "Right Half of Screen",
        custom_region: Optional[Dict[str, int]] = None,
        monitor_index: int = 1,
        max_width: int = 720,
    ):
        self._lock = threading.Lock()
        self._tls = threading.local()
        self.preset = preset if preset in SCREEN_REGION_PRESETS else "Right Half of Screen"
        self.custom_region = custom_region or {
            "left": 0,
            "top": 0,
            "width": 640,
            "height": 480,
        }
        self.monitor_index = int(monitor_index)
        self.max_width = int(max_width)
        self._phase = 0.0

    def configure(
        self,
        preset: Optional[str] = None,
        custom_region: Optional[Dict[str, int]] = None,
    ) -> None:
        with self._lock:
            if preset is not None and preset in SCREEN_REGION_PRESETS:
                self.preset = preset
            if custom_region is not None:
                self.custom_region = {
                    "left": max(0, int(custom_region.get("left", 0))),
                    "top": max(0, int(custom_region.get("top", 0))),
                    "width": max(64, int(custom_region.get("width", 640))),
                    "height": max(64, int(custom_region.get("height", 480))),
                }

    def _get_sct(self):
        sct = getattr(self._tls, "sct", None)
        if sct is None:
            import mss

            sct = mss.mss()
            self._tls.sct = sct
        return sct

    def resolve_bbox(
        self, monitor_rect: Dict[str, int], preset: str, custom: Dict[str, int]
    ) -> Dict[str, int]:
        m_left = int(monitor_rect.get("left", 0))
        m_top = int(monitor_rect.get("top", 0))
        m_w = max(128, int(monitor_rect.get("width", 1280)))
        m_h = max(128, int(monitor_rect.get("height", 720)))

        if preset == "Left Half of Screen":
            return {
                "left": m_left,
                "top": m_top,
                "width": m_w // 2,
                "height": m_h,
            }
        if preset == "Right Half of Screen":
            half_w = m_w // 2
            return {
                "left": m_left + half_w,
                "top": m_top,
                "width": m_w - half_w,
                "height": m_h,
            }
        if preset == "Center Call Tile":
            tile_w = int(m_w * 0.60)
            tile_h = int(m_h * 0.70)
            return {
                "left": m_left + (m_w - tile_w) // 2,
                "top": m_top + (m_h - tile_h) // 2,
                "width": tile_w,
                "height": tile_h,
            }
        if preset == "Custom Coordinates":
            c_left = max(m_left, int(custom.get("left", m_left)))
            c_top = max(m_top, int(custom.get("top", m_top)))
            c_w = max(64, min(int(custom.get("width", 640)), m_w))
            c_h = max(64, min(int(custom.get("height", 480)), m_h))
            return {"left": c_left, "top": c_top, "width": c_w, "height": c_h}

        # Default: Full Primary Screen
        return {"left": m_left, "top": m_top, "width": m_w, "height": m_h}

    def read(self) -> Tuple[bool, np.ndarray]:
        with self._lock:
            preset = self.preset
            custom = dict(self.custom_region)
            max_w = self.max_width
            self._phase += 0.2

        try:
            sct = self._get_sct()
            monitors = sct.monitors
            mon_idx = self.monitor_index if len(monitors) > self.monitor_index else 0
            bbox = self.resolve_bbox(monitors[mon_idx], preset, custom)
            shot = sct.grab(bbox)
            bgra = np.asarray(shot, dtype=np.uint8)

            h, w = bgra.shape[:2]
            if max_w > 0 and w > max_w:
                scale = max_w / float(w)
                new_h = max(64, int(round(h * scale)))
                bgra = cv2.resize(bgra, (max_w, new_h), interpolation=cv2.INTER_AREA)
            bgr = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
            return True, bgr
        except Exception as exc:
            logger.warning("ScreenCaptureSource fallback to synthetic frame: %s", exc)
            return False, build_headless_demo_frame(phase=self._phase)

    def close(self) -> None:
        sct = getattr(self._tls, "sct", None)
        if sct is not None:
            try:
                sct.close()
            except Exception as exc:
                logger.debug("Closing mss handle note: %s", exc)
            self._tls.sct = None


class VideoFileOrCamSource:
    """
    Fallback video source supporting a local webcam (`int` index), a video file
    path (`str`), or `"synthetic"` headless frames without crashing if hardware
    is absent.
    """

    def __init__(
        self,
        source: Union[int, str, None] = 0,
        mirror_webcam: bool = True,
        max_width: int = 480,
    ):
        self._lock = threading.Lock()
        self.source = source
        self.mirror_webcam = bool(mirror_webcam)
        self.max_width = int(max_width)
        self._cap: Optional[cv2.VideoCapture] = None
        self._is_file = isinstance(source, str) and source != "synthetic"
        self._synthetic_only = source == "synthetic" or source is None
        self._phase = 0.0

    def _ensure_capture(self) -> Optional[cv2.VideoCapture]:
        if self._synthetic_only:
            return None
        if self._cap is not None and self._cap.isOpened():
            return self._cap
        if isinstance(self.source, str) and not os.path.exists(self.source):
            logger.warning("Video file %r not found; falling back to synthetic frame.", self.source)
            self._synthetic_only = True
            return None
        try:
            if os.name == "nt" and isinstance(self.source, int):
                cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
                if cap is None or not cap.isOpened():
                    if cap is not None:
                        cap.release()
                    cap = cv2.VideoCapture(self.source)
            else:
                cap = cv2.VideoCapture(self.source)
            if cap is not None and cap.isOpened():
                if isinstance(self.source, int):
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, min(self.max_width, 480))
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
                    cap.set(cv2.CAP_PROP_FPS, 24)
                self._cap = cap
                return self._cap
            if cap is not None:
                cap.release()
        except Exception as exc:
            logger.warning("VideoCapture open failed (%s); using synthetic fallback.", exc)
        self._synthetic_only = True
        return None

    def read(self) -> Tuple[bool, np.ndarray]:
        with self._lock:
            self._phase += 0.25
            cap = self._ensure_capture()
            if cap is None:
                return False, build_headless_demo_frame(phase=self._phase)

            ok, frame = cap.read()
            if (not ok or frame is None) and self._is_file:
                # Loop sample video clip cleanly back to frame 0
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()

            if not ok or frame is None:
                logger.debug("Frame read empty; returning synthetic fallback frame.")
                return False, build_headless_demo_frame(phase=self._phase)

            if not self._is_file and self.mirror_webcam:
                frame = cv2.flip(frame, 1)

            h, w = frame.shape[:2]
            if self.max_width > 0 and w > self.max_width:
                scale = self.max_width / float(w)
                new_h = max(64, int(round(h * scale)))
                frame = cv2.resize(
                    frame, (self.max_width, new_h), interpolation=cv2.INTER_AREA
                )
            return True, frame

    def close(self) -> None:
        with self._lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception as exc:
                    logger.debug("Error releasing VideoCapture: %s", exc)
                self._cap = None


class CoPilotCaptureRunner:
    """
    Background worker piping frames from `ScreenCaptureSource` or `VideoFileOrCamSource`
    through `VisionPerceptionPipeline` and invoking an optional telemetry listener.
    The annotated frame is stored as BGR and converted to RGB lazily in latest_snapshot().
    """

    def __init__(
        self,
        pipeline: VisionPerceptionPipeline,
        target_fps: float = 20.0,
    ):
        self._pipeline = pipeline
        self.target_interval = 1.0 / max(float(target_fps), 1.0)
        self._lock = threading.Lock()
        self._source: Optional[Union[ScreenCaptureSource, VideoFileOrCamSource]] = None
        self._on_telemetry: Optional[Callable[[VisionTelemetry], None]] = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._latest_bgr: Optional[np.ndarray] = None
        self._latest_telemetry: VisionTelemetry = VisionTelemetry()
        self._privacy_mode = False
        self._loop_rate = RollingRateCounter(window_seconds=2.0)

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop_event.is_set()

    def set_privacy_mode(self, enabled: bool) -> None:
        if enabled:
            self.stop()
        with self._lock:
            self._privacy_mode = bool(enabled)
            if self._privacy_mode:
                self._latest_bgr = None
                self._latest_telemetry = VisionTelemetry()

    def start(
        self,
        source: Union[ScreenCaptureSource, VideoFileOrCamSource],
        on_telemetry: Optional[Callable[[VisionTelemetry], None]] = None,
    ) -> None:
        self.stop()
        with self._lock:
            if self._privacy_mode:
                logger.info("CoPilotCaptureRunner blocked start because Privacy Mode is active.")
                return
            self._source = source
            self._on_telemetry = on_telemetry
            self._stop_event.clear()
            self._loop_rate.reset()
            self._thread = threading.Thread(
                target=self._loop, name="ADAPT-CoPilot-Capture", daemon=True
            )
            self._thread.start()

    def _loop(self) -> None:
        last_log = time.perf_counter()
        read_acc = proc_acc = 0.0
        n_acc = 0

        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            with self._lock:
                src = self._source
                cb = self._on_telemetry
                priv = self._privacy_mode

            if priv or src is None:
                break

            try:
                _, bgr = src.read()
                t_read = time.perf_counter()
                annotated_bgr, telemetry = self._pipeline.process_stream_frame_fast(
                    bgr, arriving_count=1, draw_overlay=True, copy_frame=False
                )
                t_proc = time.perf_counter()
                with self._lock:
                    self._latest_bgr = annotated_bgr
                    self._latest_telemetry = telemetry
                if cb is not None:
                    cb(telemetry)

                read_acc += (t_read - t0) * 1000.0
                proc_acc += (t_proc - t_read) * 1000.0
                n_acc += 1
                self._loop_rate.tick(1, now=t_proc)
            except Exception as exc:
                logger.warning("CoPilotCaptureRunner frame iteration error: %s", exc)

            now = time.perf_counter()
            if (now - last_log) >= 2.0 and n_acc > 0:
                print(
                    f"[ADAPT-ScreenCap 2.0s] loop={self._loop_rate.rate(now):.1f} FPS | "
                    f"read(grab+resize)={read_acc / n_acc:.1f}ms | "
                    f"process={proc_acc / n_acc:.1f}ms",
                    flush=True,
                )
                last_log = now
                read_acc = proc_acc = 0.0
                n_acc = 0

            sleep_for = self.target_interval - (time.perf_counter() - t0)
            if sleep_for > 0.001:
                self._stop_event.wait(sleep_for)

        with self._lock:
            if self._source is not None:
                try:
                    self._source.close()
                except Exception as exc:
                    logger.debug("Source close warning: %s", exc)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        with self._lock:
            if self._source is not None:
                try:
                    self._source.close()
                except Exception as exc:
                    logger.debug("Source close warning on stop: %s", exc)
                self._source = None
            self._thread = None

    def latest_snapshot(self) -> Tuple[Optional[np.ndarray], VisionTelemetry]:
        with self._lock:
            bgr = self._latest_bgr
            tel = self._latest_telemetry
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr is not None else None
        return rgb, tel

class LocalCameraStreamRunner:
    """
    Optional `LOCAL_CAPTURE=1` direct OpenCV capture worker (`cv2.CAP_DSHOW` on Windows).
    Bypasses `streamlit-webrtc` and `aiortc` VP8 encode/decode completely when browser
    and Streamlit server share the same machine, capturing at ~24 FPS while providing
    a downscaled RGB preview buffer for a 5-10 Hz Streamlit UI fragment.
    """

    def __init__(
        self,
        pipeline: VisionPerceptionPipeline,
        source: Union[int, str] = 0,
        target_fps: float = 24.0,
        preview_width: int = 384,
        on_telemetry: Optional[Callable[[VisionTelemetry, float], None]] = None,
    ):
        self._pipeline = pipeline
        self._source_spec = source
        self.target_fps = float(max(target_fps, 1.0))
        self.target_interval = 1.0 / self.target_fps
        self.preview_width = int(preview_width)
        self._on_telemetry = on_telemetry

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cam_source: Optional[VideoFileOrCamSource] = None
        self._privacy_mode = False
        self._latest_preview_rgb: Optional[np.ndarray] = None
        self._latest_telemetry: VisionTelemetry = pipeline.latest_telemetry()
        self._display_rate = RollingRateCounter(window_seconds=2.0)

    @property
    def is_running(self) -> bool:
        return (
            self._thread is not None
            and self._thread.is_alive()
            and not self._stop_event.is_set()
        )

    def set_privacy_mode(self, enabled: bool) -> None:
        if enabled:
            self.stop()
        with self._lock:
            self._privacy_mode = bool(enabled)
            if self._privacy_mode:
                self._latest_preview_rgb = None
                self._latest_telemetry = VisionTelemetry(
                    remote_mode=self._pipeline.remote_mode,
                    remote_online=self._pipeline.remote_online,
                )

    def start(self, source: Optional[Union[int, str]] = None) -> None:
        if self.is_running and source is None:
            return
        self.stop()
        with self._lock:
            if self._privacy_mode:
                return
            chosen = self._source_spec if source is None else source
            self._cam_source = VideoFileOrCamSource(
                source=chosen, mirror_webcam=True, max_width=480
            )
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._loop, name="ADAPT-LocalCam-Capture", daemon=True
            )
            self._thread.start()

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            with self._lock:
                cam = self._cam_source
                priv = self._privacy_mode
                cb = self._on_telemetry

            if priv or cam is None:
                break

            try:
                _, bgr = cam.read()
                annotated_bgr, tel = self._pipeline.process_stream_frame_fast(
                    bgr, arriving_count=1, draw_overlay=True, copy_frame=False
                )
                h, w = annotated_bgr.shape[:2]
                if self.preview_width > 0 and w > self.preview_width:
                    new_h = max(64, int(round(h * (self.preview_width / float(w)))))
                    preview_bgr = cv2.resize(
                        annotated_bgr,
                        (self.preview_width, new_h),
                        interpolation=cv2.INTER_AREA,
                    )
                else:
                    preview_bgr = annotated_bgr
                preview_rgb = cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB)
                now = time.perf_counter()
                with self._lock:
                    self._latest_preview_rgb = preview_rgb
                    self._latest_telemetry = tel
                if cb is not None:
                    cb(tel, now)
            except Exception as exc:
                logger.warning("LocalCameraStreamRunner frame error: %s", exc)

            elapsed = time.perf_counter() - t0
            sleep_for = self.target_interval - elapsed
            if sleep_for > 0.001:
                self._stop_event.wait(sleep_for)

        with self._lock:
            if self._cam_source is not None:
                try:
                    self._cam_source.close()
                except Exception as exc:
                    logger.debug("LocalCameraStreamRunner close warning: %s", exc)
                self._cam_source = None

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        with self._lock:
            if self._cam_source is not None:
                try:
                    self._cam_source.close()
                except Exception as exc:
                    logger.debug("LocalCameraStreamRunner close on stop warning: %s", exc)
                self._cam_source = None
            self._thread = None

    def consume_preview(self) -> Tuple[Optional[np.ndarray], VisionTelemetry, float]:
        """Returns `(rgb_preview, telemetry, displayed_preview_fps)` for a 5-10 Hz UI fragment."""
        disp_fps = self._display_rate.tick(1)
        with self._lock:
            rgb_copy = (
                self._latest_preview_rgb.copy()
                if self._latest_preview_rgb is not None
                else None
            )
            return rgb_copy, self._latest_telemetry, disp_fps
