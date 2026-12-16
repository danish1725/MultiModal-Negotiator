"""
tests/test_copilot.py
---------------------
Stage 4.5 unit and integration tests for Live Call & Meeting Co-Pilot Mode:
- All 4 tactical nudge triggers (`frustration_spike`, `attention_drop`, `hesitation`, `receptive_window`)
- Low visual confidence (`< 0.25`) false-nudge suppression
- Topic marker logging into `meeting_events` & Tab 3 timeline compatibility
- ScreenCaptureSource region presets & VideoFileOrCamSource headless fallback
"""

import os
import sys

import numpy as np
import pytest

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if WORKSPACE_DIR not in sys.path:
    sys.path.insert(0, WORKSPACE_DIR)

from core.constants import (
    IDX_ANG,
    IDX_DIS,
    IDX_FEA,
    IDX_HAP,
    IDX_NEU,
    IDX_SAD,
    IDX_SUR,
    _NEUTRAL_VEC,
)
from core.copilot import MeetingCoPilot
from core.nlg import NLPEngine
from core.strategy import compute_session_scorecard
from perception.screen_capture import ScreenCaptureSource, VideoFileOrCamSource


def _affect(**weights) -> np.ndarray:
    name_to_idx = {
        "angry": IDX_ANG,
        "disgust": IDX_DIS,
        "fear": IDX_FEA,
        "happy": IDX_HAP,
        "neutral": IDX_NEU,
        "sad": IDX_SAD,
        "surprise": IDX_SUR,
    }
    vec = np.full(7, 0.01, dtype="float32")
    for k, val in weights.items():
        vec[name_to_idx[k]] = float(val)
    return vec / float(vec.sum())


def test_low_visual_confidence_suppresses_false_nudges():
    cp = MeetingCoPilot(cooldown_sec=3.0)
    extreme_anger = _affect(angry=0.75, disgust=0.20)

    # Even with extreme anger & zero attention, confidence < 0.25 must stay neutral
    nudge = cp.update(
        affect_vec=extreme_anger,
        attention_score=0.10,
        visual_confidence=0.20,
        timestamp=1.0,
    )
    assert nudge["nudge_type"] == "low_confidence"
    assert len(cp.meeting_events) == 0


def test_all_four_tactical_nudge_triggers_fire_accurately():
    cp = MeetingCoPilot(cooldown_sec=2.0, attention_drop_seconds=3.0)
    neutral = np.array(_NEUTRAL_VEC, dtype="float32")

    # Baseline steady engagement
    n0 = cp.update(neutral, attention_score=0.90, visual_confidence=0.88, timestamp=0.0)
    assert n0["nudge_type"] == "steady_engagement"

    # 1) Receptive Window / Buy Signal (elevated Happy + strong attention)
    happy_vec = _affect(happy=0.68, neutral=0.22)
    n_buy = cp.update(happy_vec, attention_score=0.85, visual_confidence=0.90, timestamp=3.0)
    assert n_buy["nudge_type"] == "receptive_window"

    # 2) Hesitation / Skepticism (Fear / Surprise / Sadness tension)
    hesitant_vec = _affect(fear=0.28, surprise=0.22, sad=0.16, neutral=0.25)
    n_hes = cp.update(hesitant_vec, attention_score=0.80, visual_confidence=0.85, timestamp=6.0)
    assert n_hes["nudge_type"] == "hesitation"

    # 3) Focus / Attention Drop (sustained low attention / look-away > 3.0s)
    cp.update(neutral, attention_score=0.30, visual_confidence=0.85, timestamp=9.0)
    # At +2.0s (<= 3.0s) attention_drop should NOT have fired yet
    n_mid = cp.update(neutral, attention_score=0.25, visual_confidence=0.85, timestamp=11.0)
    assert n_mid["nudge_type"] != "attention_drop"
    # At +3.5s (> 3.0s) sustained look-away triggers attention_drop
    n_att = cp.update(neutral, attention_score=0.25, visual_confidence=0.85, timestamp=12.6)
    assert n_att["nudge_type"] == "attention_drop"

    # 4) Tension / Frustration Spike (rising Angry/Disgust, highest priority overrides immediately)
    cp.log_topic_marker("Price Pitched", note="Quoted $1,200/yr", timestamp=13.0)
    frustrated_vec = _affect(angry=0.45, disgust=0.22, neutral=0.20)
    n_frust = cp.update(
        frustrated_vec, attention_score=0.85, visual_confidence=0.92, timestamp=13.5
    )
    assert n_frust["nudge_type"] == "frustration_spike"


def test_topic_markers_attach_to_meeting_events_and_export_timeline():
    cp = MeetingCoPilot(cooldown_sec=1.0)
    neutral = np.array(_NEUTRAL_VEC, dtype="float32")
    cp.update(neutral, attention_score=0.90, visual_confidence=0.85, timestamp=1.0)

    ev1 = cp.log_topic_marker("Price Pitched", note="Proposed $1,150 package")
    assert ev1["event_kind"] == "topic_marker"
    assert ev1["topic"] == "Price Pitched"
    assert ev1["trigger_offer"] == 1150.0
    assert cp.current_topic == "Price Pitched"

    ev2 = cp.log_topic_marker("Objection", note="Pushback on Q3 onboarding timeline")
    assert ev2["topic"] == "Objection"
    assert len(cp.meeting_events) == 2

    # Exported coaching state must be directly consumable by Tab 3 Scorecard & NLG
    exported = cp.to_coaching_state(listing_price=1200.0, min_acceptable=900.0)
    scorecard = compute_session_scorecard(exported)
    assert scorecard["turns"] == 2
    assert scorecard["final_price"] == 1150.0
    assert len(exported["timeline_events"]) == 2

    nlp = NLPEngine(api_key="")
    suggestion = nlp.generate_live_suggestion(
        topic=cp.current_topic,
        affect_summary=cp.rolling_affect_summary(),
        product_name="Enterprise CRM",
    )
    assert isinstance(suggestion, str) and len(suggestion) > 20


def test_screen_capture_presets_and_headless_fallback_source():
    sc = ScreenCaptureSource(preset="Left Half of Screen")
    mon = {"left": 0, "top": 0, "width": 1920, "height": 1080}

    assert sc.resolve_bbox(mon, "Left Half of Screen", {}) == {
        "left": 0,
        "top": 0,
        "width": 960,
        "height": 1080,
    }
    assert sc.resolve_bbox(mon, "Right Half of Screen", {}) == {
        "left": 960,
        "top": 0,
        "width": 960,
        "height": 1080,
    }

    # Headless fallback video source never crashes when hardware/files are absent
    fallback_src = VideoFileOrCamSource(source="synthetic")
    try:
        _, frame = fallback_src.read()
        assert frame.ndim == 3 and frame.shape[2] == 3
        assert frame.dtype == np.uint8
    finally:
        fallback_src.close()
        sc.close()
