"""
perception package
------------------
Algorithmic + Deep Learning computer vision pipeline for Project ADAPT.
"""

from perception.preprocess import (
    TemporalEmotionSmoother,
    _safe_vec,
    apply_clahe_lab,
    assess_frame_quality,
    compute_lighting_quality,
    crop_and_align_face,
    downscale_for_analysis,
)
from perception.screen_capture import (
    SCREEN_REGION_PRESETS,
    CoPilotCaptureRunner,
    LocalCameraStreamRunner,
    ScreenCaptureSource,
    VideoFileOrCamSource,
    build_headless_demo_frame,
)
from perception.vision_pipeline import (
    DEFAULT_FACE_LANDMARKER_PATH,
    FACE_LANDMARKER_URL,
    RollingRateCounter,
    VisionPerceptionPipeline,
    VisionTelemetry,
    classify_face_crop,
    compute_attention_score,
    compute_visual_confidence,
    draw_hud,
    ensure_face_landmarker_model,
    load_vit_emotion_pipeline,
    parse_head_pose_from_matrix,
)

__all__ = [
    "CoPilotCaptureRunner",
    "DEFAULT_FACE_LANDMARKER_PATH",
    "FACE_LANDMARKER_URL",
    "LocalCameraStreamRunner",
    "RollingRateCounter",
    "SCREEN_REGION_PRESETS",
    "ScreenCaptureSource",
    "TemporalEmotionSmoother",
    "VideoFileOrCamSource",
    "VisionPerceptionPipeline",
    "VisionTelemetry",
    "_safe_vec",
    "apply_clahe_lab",
    "assess_frame_quality",
    "build_headless_demo_frame",
    "classify_face_crop",
    "compute_attention_score",
    "compute_lighting_quality",
    "compute_visual_confidence",
    "crop_and_align_face",
    "downscale_for_analysis",
    "draw_hud",
    "ensure_face_landmarker_model",
    "load_vit_emotion_pipeline",
    "parse_head_pose_from_matrix",
]
