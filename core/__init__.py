"""
core package
------------
Business logic, domain profiles, scraping, NLG, and RL strategy for ADAPT.
"""

from core.constants import (
    ACTION_NAMES,
    ANALYSIS_H,
    ANALYSIS_W,
    EMOTION_COLORS,
    EMOTION_EPS,
    EMOTION_NAMES,
    IDX_ANG,
    IDX_DIS,
    IDX_FEA,
    IDX_HAP,
    IDX_NEU,
    IDX_SAD,
    IDX_SUR,
    NUM_EMOTIONS,
    SKIP_FRAMES,
    WA_INSULT_RATIO,
    WA_NEGATIVE_N,
    WA_NONSENSE_N,
    WA_PATIENCE_START,
    WA_REPEAT_N,
    WA_STALL_N,
    _NEUTRAL_VEC,
)
from core.copilot import MEETING_TOPICS, NUDGE_PRIORITIES, MeetingCoPilot
from core.fusion import (
    FIRM_ACTIONS,
    FRUSTRATION_SPIKE_THRESHOLD,
    MAX_VISION_WEIGHT,
    VISION_CONFIDENCE_FLOOR,
    compute_event_delta,
    compute_incongruence_score,
    fuse_affect,
)
from core.nlg import NLPEngine, classify_intent, extract_price
from core.scraper import scrape_product_url
from core.strategy import (
    DEFAULT_PROFILE_ID,
    RLNegotiationAgent,
    compute_session_scorecard,
    get_profile,
    load_profiles,
)

__all__ = [
    "ACTION_NAMES",
    "ANALYSIS_H",
    "ANALYSIS_W",
    "DEFAULT_PROFILE_ID",
    "EMOTION_COLORS",
    "EMOTION_EPS",
    "EMOTION_NAMES",
    "FIRM_ACTIONS",
    "FRUSTRATION_SPIKE_THRESHOLD",
    "IDX_ANG",
    "IDX_DIS",
    "IDX_FEA",
    "IDX_HAP",
    "IDX_NEU",
    "IDX_SAD",
    "IDX_SUR",
    "MAX_VISION_WEIGHT",
    "MEETING_TOPICS",
    "MeetingCoPilot",
    "NLPEngine",
    "NUDGE_PRIORITIES",
    "NUM_EMOTIONS",
    "RLNegotiationAgent",
    "SKIP_FRAMES",
    "VISION_CONFIDENCE_FLOOR",
    "WA_INSULT_RATIO",
    "WA_NEGATIVE_N",
    "WA_NONSENSE_N",
    "WA_PATIENCE_START",
    "WA_REPEAT_N",
    "WA_STALL_N",
    "_NEUTRAL_VEC",
    "classify_intent",
    "compute_event_delta",
    "compute_incongruence_score",
    "compute_session_scorecard",
    "extract_price",
    "fuse_affect",
    "get_profile",
    "load_profiles",
    "scrape_product_url",
]
