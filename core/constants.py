"""
core/constants.py
-----------------
Shared constants for emotion taxonomy, RL action space, walk-away guardrails,
video frame analysis sizing, and remote Colab GPU ViT offload configuration.
"""

import os

from dotenv import load_dotenv

load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

NUM_EMOTIONS = 7
EMOTION_NAMES = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
EMOTION_COLORS = ["#d4574a", "#8e44ad", "#9b59b6", "#f0c040", "#95a5a6", "#5bc0de", "#e67e22"]
EMOTION_EPS = 0.004
_NEUTRAL_VEC = [EMOTION_EPS] * 4 + [1.0 - 6 * EMOTION_EPS] + [EMOTION_EPS] * 2

IDX_ANG, IDX_DIS, IDX_FEA = 0, 1, 2
IDX_HAP, IDX_NEU, IDX_SAD, IDX_SUR = 3, 4, 5, 6

ACTION_NAMES = {
    0: "stay_firm",
    1: "small_concession",
    2: "medium_concession",
    3: "counter_offer",
    4: "accept_deal",
    5: "call_bluff",
    6: "walk_away",
}

WA_INSULT_RATIO = 0.30
WA_REPEAT_N = 3
WA_NONSENSE_N = 4
WA_PATIENCE_START = 12
WA_NEGATIVE_N = 3
WA_STALL_N = 5

ANALYSIS_W = 320
ANALYSIS_H = 240
SKIP_FRAMES = 5

# Remote Colab T4 GPU ViT Offload Configuration
VIT_ENDPOINT_URL = os.getenv("VIT_ENDPOINT_URL", "").strip().rstrip("/")
VIT_REQUEST_TIMEOUT = float(os.getenv("VIT_REQUEST_TIMEOUT", "1.8"))
VIT_MIN_INTERVAL_SEC = float(os.getenv("VIT_MIN_INTERVAL_SEC", "0.40"))
VIT_MAX_CONSECUTIVE_FAILURES = int(os.getenv("VIT_MAX_CONSECUTIVE_FAILURES", "3"))

# Optional Local OpenCV Direct Capture Mode (bypasses streamlit-webrtc / aiortc when "1")
LOCAL_CAPTURE = os.getenv("LOCAL_CAPTURE", "0").strip().lower() in ("1", "true", "yes")

# Optional Lite UI Mode (disables backdrop-filter blurs, fixed fluted gradients & CSS animations when "1")
LITE_UI = os.getenv("LITE_UI", "0").strip().lower() in ("1", "true", "yes")
