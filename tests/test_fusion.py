"""
tests/test_fusion.py
--------------------
Stage 3 unit and integration tests for uncertainty-aware multimodal fusion,
confidence-scaled incongruence scoring, and event-aligned frustration-spike
de-escalation.
"""

import os
import sys

import numpy as np
import pytest
from stable_baselines3 import PPO

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if WORKSPACE_DIR not in sys.path:
    sys.path.insert(0, WORKSPACE_DIR)

from core.constants import IDX_ANG, IDX_DIS, IDX_HAP, IDX_NEU, _NEUTRAL_VEC
from core.fusion import (
    compute_event_delta,
    compute_incongruence_score,
    fuse_affect,
)
from core.nlg import NLPEngine
from core.strategy import RLNegotiationAgent

PHASE2_BRAIN_PATH = os.path.join(WORKSPACE_DIR, "phase2_brain.zip")


@pytest.fixture(scope="module")
def rl_model():
    return PPO.load(PHASE2_BRAIN_PATH)


def _make_vec(dominant_idx: int, score: float = 0.82) -> np.ndarray:
    rem = (1.0 - score) / 6.0
    vec = np.full(7, rem, dtype="float32")
    vec[dominant_idx] = score
    return vec


def test_privacy_mode_and_zero_confidence_force_zero_vision_weight_and_incongruence():
    calm_face = np.array([0.01, 0.01, 0.01, 0.48, 0.47, 0.01, 0.01], dtype="float32")
    hostile_text = np.array([0.78, 0.14, 0.02, 0.01, 0.03, 0.01, 0.01], dtype="float32")

    # 1. privacy_mode=True even with high vision_confidence
    res_priv = fuse_affect(calm_face, hostile_text, vision_confidence=0.95, privacy_mode=True)
    inc_priv = compute_incongruence_score(
        calm_face, hostile_text, vision_confidence=0.95, privacy_mode=True
    )
    assert res_priv["w_vis"] == 0.0
    assert res_priv["w_text"] == 1.0
    assert res_priv["active_modality"] == "text_only_fallback"
    assert inc_priv == 0.0

    # 2. vision_confidence=0.0 (no face detected)
    res_zero = fuse_affect(calm_face, hostile_text, vision_confidence=0.0, privacy_mode=False)
    inc_zero = compute_incongruence_score(
        calm_face, hostile_text, vision_confidence=0.0, privacy_mode=False
    )
    assert res_zero["w_vis"] == 0.0
    assert res_zero["w_text"] == 1.0
    assert res_zero["active_modality"] == "text_only_fallback"
    assert inc_zero == 0.0

    # 3. Sub-threshold vision_confidence (< 0.25) falls back to text-only fusion
    res_low = fuse_affect(calm_face, hostile_text, vision_confidence=0.20, privacy_mode=False)
    inc_low = compute_incongruence_score(
        calm_face, hostile_text, vision_confidence=0.10, privacy_mode=False
    )
    assert res_low["w_vis"] == 0.0
    assert res_low["active_modality"] == "text_only_fallback"
    assert inc_low < 0.10


def test_high_vision_confidence_produces_multimodal_fusion_weights():
    happy_face = _make_vec(IDX_HAP, 0.85)
    angry_text = _make_vec(IDX_ANG, 0.80)

    res = fuse_affect(happy_face, angry_text, vision_confidence=0.80, privacy_mode=False)
    expected_w_vis = 0.65 * 0.80
    expected_w_text = 1.0 - expected_w_vis

    assert res["active_modality"] == "multimodal"
    assert res["w_vis"] == pytest.approx(expected_w_vis, abs=1e-6)
    assert res["w_text"] == pytest.approx(expected_w_text, abs=1e-6)
    assert float(res["fused_vec"].sum()) == pytest.approx(1.0, abs=1e-5)
    # Both Happy (vision) and Angry (text) contribute meaningfully to fused distribution
    assert res["fused_vec"][IDX_HAP] > 0.35
    assert res["fused_vec"][IDX_ANG] > 0.25

    inc_high = compute_incongruence_score(happy_face, angry_text, vision_confidence=0.90)
    inc_mid = compute_incongruence_score(happy_face, angry_text, vision_confidence=0.45)
    assert inc_high > inc_mid > 0.0


def test_compute_event_delta_detects_frustration_spike_after_firm_actions():
    prev_neutral = np.array(_NEUTRAL_VEC, dtype="float32")
    curr_frustrated = np.array([0.55, 0.22, 0.05, 0.03, 0.10, 0.03, 0.02], dtype="float32")

    ev_firm = compute_event_delta(
        prev_neutral, curr_frustrated, last_offer=150.0, last_action="stay_firm", turn=2
    )
    assert ev_firm["frustration_spike"] is True
    assert ev_firm["neg_delta"] >= 0.15
    assert ev_firm["trigger_action"] == "stay_firm"
    assert ev_firm["trigger_offer"] == 150.0
    assert ev_firm["turn"] == 2
    assert "Frustration spike" in ev_firm["event_note"]

    ev_bluff = compute_event_delta(
        prev_neutral, curr_frustrated, last_offer=150.0, last_action=5, turn=3
    )
    assert ev_bluff["frustration_spike"] is True
    assert ev_bluff["trigger_action"] == "call_bluff"

    # Same emotional shift after a concession is NOT classified as a firm-move spike
    ev_conc = compute_event_delta(
        prev_neutral, curr_frustrated, last_offer=150.0, last_action="small_concession", turn=3
    )
    assert ev_conc["frustration_spike"] is False


def test_strategy_frustration_spike_populates_timeline_and_rationale(rl_model):
    neutral = np.array(_NEUTRAL_VEC, dtype="float32")
    frustrated = np.array([0.62, 0.20, 0.04, 0.02, 0.08, 0.02, 0.02], dtype="float32")

    # A) Deterministic stay_firm -> frustration_spike check
    det_agent = RLNegotiationAgent(
        rl_model=None,
        profile_id="sales_training",
        nlp_engine=NLPEngine(api_key=""),
    )
    det_agent.reset(
        listing_price=1000.0,
        min_acceptable=750.0,
        product_name="CRM Suite",
        profile_id="sales_training",
    )
    # Gap = (1000 - 880)/1000 = 0.12 (<= 0.15) -> heuristic selects stay_firm (0)
    det_r1 = det_agent.process_message(
        "I can offer $880",
        neutral,
        neutral,
        vision_confidence=0.90,
        privacy_mode=False,
        text_vec=neutral,
    )
    assert det_r1["action_name"] == "stay_firm"

    det_r2 = det_agent.process_message(
        "Seriously? Fine, $885 is pushing my budget",
        frustrated,
        frustrated,
        vision_confidence=0.90,
        privacy_mode=False,
        text_vec=frustrated,
    )
    det_ev = det_agent.state["timeline_events"][-1]
    assert det_ev["frustration_spike"] is True
    assert det_ev["trigger_action"] == "stay_firm"
    assert det_ev["neg_delta"] >= 0.15
    assert "Frustration spike" in det_r2["decision_rationale"]
    assert "de-escalation" in det_r2["decision_rationale"]
    assert det_agent.state["seller_price"] >= det_agent.state["min_acceptable"]

    # B) PPO phase2_brain.zip firm move -> frustration_spike check + privacy_mode check
    agent = RLNegotiationAgent(
        rl_model=rl_model,
        profile_id="sales_training",
        nlp_engine=NLPEngine(api_key=""),
    )
    agent.reset(
        listing_price=1000.0,
        min_acceptable=750.0,
        product_name="CRM Suite",
        profile_id="sales_training",
    )

    res1 = agent.process_message(
        "Hi, can we discuss pricing?",
        neutral,
        neutral,
        vision_confidence=0.90,
        privacy_mode=False,
        text_vec=neutral,
    )
    assert res1["action_name"] in ("stay_firm", "call_bluff")
    assert len(agent.state["timeline_events"]) == 1
    assert agent.state["timeline_events"][0]["frustration_spike"] is False

    res2 = agent.process_message(
        "That price is too rigid, I can do $820",
        frustrated,
        frustrated,
        vision_confidence=0.90,
        privacy_mode=False,
        text_vec=frustrated,
    )
    assert len(agent.state["timeline_events"]) == 2
    latest_ev = agent.state["timeline_events"][-1]
    assert latest_ev["frustration_spike"] is True
    assert latest_ev["trigger_action"] in ("stay_firm", "call_bluff")
    assert latest_ev["neg_delta"] >= 0.15
    assert "Frustration spike" in res2["decision_rationale"]
    assert "de-escalation" in res2["decision_rationale"]
    assert agent.state["seller_price"] >= agent.state["min_acceptable"]
    assert "I hear your concern" in res2["response"]

    # Turn 3: Verify privacy_mode=True forces w_vis=0.0 and bluff_score=0.0 inside strategy
    res3 = agent.process_message(
        "What about $840?",
        _make_vec(IDX_HAP, 0.90),
        frustrated,
        bluff_score=0.85,
        vision_confidence=0.95,
        privacy_mode=True,
        text_vec=frustrated,
    )
    assert res3["w_vis"] == 0.0
    assert res3["w_text"] == 1.0
    assert res3["bluff_score"] == 0.0
    assert res3["active_modality"] == "text_only_fallback"
