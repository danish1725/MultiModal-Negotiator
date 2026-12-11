"""
perception/test_cam.py
----------------------
Standalone verification tool for the Stage 2 perception pipeline.
- `--headless`: Runs deterministic verification on synthetic frames and prints
  FPS, latency (ms), head pose, visual confidence, and 7-class emotion vector.
- Default (no flags): Opens live webcam (`cv2.VideoCapture(0)`) with real-time HUD.
"""

import argparse
import logging
import math
import os
import sys
import time

import cv2
import numpy as np

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if WORKSPACE_DIR not in sys.path:
    sys.path.insert(0, WORKSPACE_DIR)

from core.constants import EMOTION_NAMES
from perception.preprocess import crop_and_align_face
from perception.vision_pipeline import (
    VisionPerceptionPipeline,
    classify_face_crop,
    parse_head_pose_from_matrix,
)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _build_synthetic_test_frame(width: int = 640, height: int = 480) -> np.ndarray:
    """Creates a structured dim-lit synthetic portrait frame for headless testing."""
    x_grad = np.linspace(30, 115, width, dtype=np.float32)
    y_grad = np.linspace(25, 95, height, dtype=np.float32)[:, None]
    bg = np.clip(0.5 * (x_grad + y_grad), 0, 255).astype(np.uint8)
    frame = cv2.merge([bg, bg, bg])

    cx, cy = width // 2, height // 2
    # Shaded oval head + facial contrast features
    cv2.ellipse(frame, (cx, cy), (95, 125), 0, 0, 360, (145, 165, 195), -1, cv2.LINE_AA)
    cv2.circle(frame, (cx - 35, cy - 25), 12, (40, 45, 55), -1, cv2.LINE_AA)
    cv2.circle(frame, (cx + 35, cy - 25), 12, (40, 45, 55), -1, cv2.LINE_AA)
    cv2.ellipse(frame, (cx, cy + 40), (35, 14), 0, 10, 170, (70, 80, 140), 3, cv2.LINE_AA)
    cv2.line(frame, (cx, cy - 15), (cx - 6, cy + 15), (110, 125, 150), 2, cv2.LINE_AA)
    return frame


def _synthetic_pose_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    y, p, r = map(math.radians, (yaw_deg, pitch_deg, roll_deg))
    ry = np.array(
        [[math.cos(y), 0.0, math.sin(y)], [0.0, 1.0, 0.0], [-math.sin(y), 0.0, math.cos(y)]]
    )
    rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(p), -math.sin(p)], [0.0, math.sin(p), math.cos(p)]]
    )
    rz = np.array(
        [[math.cos(r), -math.sin(r), 0.0], [math.sin(r), math.cos(r), 0.0], [0.0, 0.0, 1.0]]
    )
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = ry @ rx @ rz
    return mat


def run_headless(image_path: str = "") -> int:
    print("=== ADAPT Stage 2 Perception Verification (Headless Mode) ===")
    pipeline = VisionPerceptionPipeline(enable_background_vit=False)
    try:
        if image_path and os.path.exists(image_path):
            frame = cv2.imread(image_path)
            if frame is None:
                raise ValueError(f"Could not decode image at {image_path}")
        else:
            frame = _build_synthetic_test_frame()

        # Run 5 frames to populate rolling FPS & measure end-to-end latency
        telemetry = None
        annotated = None
        for _ in range(5):
            annotated, telemetry = pipeline.process_frame(
                frame, draw_overlay=True, sync_vit=True
            )

        assert annotated is not None and annotated.shape == frame.shape
        assert telemetry is not None

        # If synthetic geometry triggers zero-face fallback, also verify PIL crop -> ViT & 3D pose parser
        if not telemetry.face_detected:
            pil_crop, bbox = crop_and_align_face(
                frame, bbox=(225, 115, 415, 365), padding=0.15, roll_deg=4.0
            )
            t0 = time.perf_counter()
            crop_vec = classify_face_crop(pil_crop, pipeline.vision_pipe)
            vit_ms = (time.perf_counter() - t0) * 1000.0
            smoothed_vec = pipeline.smoother.update(crop_vec)
            yaw, pitch, roll = parse_head_pose_from_matrix(
                _synthetic_pose_matrix(8.5, -4.0, 2.5)
            )
            dom = EMOTION_NAMES[int(np.argmax(smoothed_vec))]
            print(
                f"Pipeline Zero-Face Fallback : face_detected={telemetry.face_detected} "
                f"| confidence={telemetry.confidence:.2f}"
            )
            print(
                f"FPS: {telemetry.fps:.2f} | Pipeline Latency: {telemetry.latency_ms:.2f} ms "
                f"| ViT Crop Latency: {vit_ms:.2f} ms"
            )
            print(
                f"Lighting Quality: {telemetry.lighting_quality:.3f} | "
                f"Crop PIL Size: {pil_crop.size} (bbox={bbox})"
            )
            print(f"Head Pose (deg) : yaw={yaw:+.2f}, pitch={pitch:+.2f}, roll={roll:+.2f}")
            emo_str = ", ".join(
                f"{name}={val:.3f}" for name, val in zip(EMOTION_NAMES, smoothed_vec)
            )
            print(f"Dominant Emotion: {dom} | Vector: [{emo_str}]")
        else:
            print(
                f"Face Detected   : {telemetry.face_detected} | "
                f"Confidence: {telemetry.confidence:.2f} | "
                f"Attention: {telemetry.attention_score:.2f}"
            )
            print(
                f"FPS: {telemetry.fps:.2f} | Frame Latency: {telemetry.latency_ms:.2f} ms "
                f"| ViT Latency: {telemetry.vit_latency_ms:.2f} ms"
            )
            print(
                f"Head Pose (deg) : yaw={telemetry.yaw:+.2f}, "
                f"pitch={telemetry.pitch:+.2f}, roll={telemetry.roll:+.2f}"
            )
            emo_str = ", ".join(
                f"{name}={val:.3f}"
                for name, val in zip(EMOTION_NAMES, telemetry.emotion_vec)
            )
            print(
                f"Dominant Emotion: {telemetry.dominant_emotion} | Vector: [{emo_str}]"
            )

        print("=== Headless Verification PASSED ===")
        return 0
    finally:
        pipeline.close()


def run_live_webcam(camera_index: int = 0) -> int:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        logger.error("Unable to open webcam index %d.", camera_index)
        return 1

    pipeline = VisionPerceptionPipeline(enable_background_vit=True)
    logger.info("Live webcam started. Press 'q' to exit.")
    last_log = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                logger.warning("Failed reading webcam frame.")
                break

            frame = cv2.flip(frame, 1)
            annotated, tel = pipeline.process_frame(
                frame, draw_overlay=True, sync_vit=False
            )

            now = time.monotonic()
            if now - last_log >= 1.0:
                emo_str = ", ".join(
                    f"{n[:3]}={v:.2f}" for n, v in zip(EMOTION_NAMES, tel.emotion_vec)
                )
                print(
                    f"FPS={tel.fps:5.1f} | Lat={tel.latency_ms:5.1f}ms | "
                    f"Face={tel.face_detected} | Conf={tel.confidence:.2f} | "
                    f"Pose(Y={tel.yaw:+.1f}, P={tel.pitch:+.1f}, R={tel.roll:+.1f}) | "
                    f"{tel.dominant_emotion} [{emo_str}]"
                )
                last_log = now

            cv2.imshow("ADAPT Stage 2 Perception HUD", annotated)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
        return 0
    finally:
        pipeline.close()
        cap.release()
        cv2.destroyAllWindows()


def main() -> int:
    parser = argparse.ArgumentParser(description="ADAPT Stage 2 Vision Pipeline Tester")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run automated headless verification on a synthetic frame and exit.",
    )
    parser.add_argument(
        "--image",
        type=str,
        default="",
        help="Optional path to a static image file for --headless inspection.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam device index for live mode (default: 0).",
    )
    args = parser.parse_args()

    if args.headless:
        return run_headless(image_path=args.image)
    return run_live_webcam(camera_index=args.camera)


if __name__ == "__main__":
    sys.exit(main())
