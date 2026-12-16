"""
tests/test_core_strategy.py
---------------------------
Stage 1 verification suite for core/ modules, domain profiles, BATNA guardrails,
and phase2_brain.zip PPO compatibility.
"""

import os
import sys
import numpy as np
import pytest
from stable_baselines3 import PPO

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if WORKSPACE_DIR not in sys.path:
    sys.path.insert(0, WORKSPACE_DIR)

from core.constants import ACTION_NAMES, _NEUTRAL_VEC
from core.nlg import NLPEngine, classify_intent
from core.strategy import RLNegotiationAgent, compute_session_scorecard, load_profiles

PHASE2_BRAIN_PATH = os.path.join(WORKSPACE_DIR, "phase2_brain.zip")
EXPECTED_PROFILES = ("sales_training", "ecommerce_marketplace", "b2b_procurement")


@pytest.fixture(scope="module")
def rl_model():
    assert os.path.exists(PHASE2_BRAIN_PATH), "phase2_brain.zip must exist in workspace root"
    return PPO.load(PHASE2_BRAIN_PATH)


@pytest.fixture
def offline_nlp():
    # Explicit empty key ensures tests run deterministically offline without network calls
    return NLPEngine(api_key="")


def test_profiles_schema_complete():
    profiles = load_profiles()
    for pid in EXPECTED_PROFILES:
        assert pid in profiles, f"Missing required domain profile: {pid}"
        prof = profiles[pid]
        for key in (
            "role_framing",
            "default_listing_price",
            "batna_floor_ratio",
            "concession_scale",
            "tone_policy",
            "coaching_hints",
        ):
            assert key in prof, f"Profile {pid} missing field {key}"


@pytest.mark.parametrize("profile_id", EXPECTED_PROFILES)
def test_phase2_brain_valid_actions_across_profiles(rl_model, offline_nlp, profile_id):
    agent = RLNegotiationAgent(
        rl_model=rl_model,
        profile_id=profile_id,
        nlp_engine=offline_nlp,
    )
    neutral = np.array(_NEUTRAL_VEC, dtype="float32")

    obs = agent._get_observation(neutral, bluff_prob=0.15)
    assert obs.shape == (24,)
    assert obs.dtype == np.float32
    assert np.all(obs >= 0.0) and np.all(obs <= 1.0)

    raw_action, _ = rl_model.predict(obs, deterministic=True)
    assert int(raw_action) in range(7)

    # Simulate multi-turn progression within valid negotiation range
    lp = agent.state["listing_price"]
    offers = [round(lp * 0.65, 2), round(lp * 0.72, 2), round(lp * 0.78, 2)]
    for offer in offers:
        res = agent.process_message(f"I can offer ${offer}", neutral, neutral, bluff_score=0.1)
        assert res["action_name"] in ACTION_NAMES.values()
        assert agent.state["actions"][-1] in range(7)
        assert isinstance(res["decision_rationale"], str) and len(res["decision_rationale"]) > 10
        assert isinstance(res["response"], str) and len(res["response"]) > 0


@pytest.mark.parametrize("profile_id", EXPECTED_PROFILES)
def test_batna_guardrail_never_drops_below_min_acceptable(rl_model, offline_nlp, profile_id):
    # Test both RL-backed and heuristic fallback agents near the BATNA boundary
    neutral = np.array(_NEUTRAL_VEC, dtype="float32")

    for model_under_test in (rl_model, None):
        agent = RLNegotiationAgent(
            rl_model=model_under_test,
            profile_id=profile_id,
            nlp_engine=offline_nlp,
        )
        # Set listing_price close to min_acceptable so any concession tries to cross the floor
        agent.reset(
            listing_price=200.0,
            min_acceptable=195.0,
            product_name="Test Asset",
            profile_id=profile_id,
        )

        # Send varying sub-BATNA offers (avoiding 3x identical offer repeat walkaway & <30% insult)
        sub_batna_offers = [110, 120, 130, 140, 150, 160, 175, 185, 190]
        for offer in sub_batna_offers:
            if agent.state["negotiation_over"]:
                break
            res = agent.process_message(
                f"My offer is ${offer}",
                neutral,
                neutral,
                bluff_score=0.05,
            )
            assert agent.state["seller_price"] >= agent.state["min_acceptable"], (
                f"Seller price {agent.state['seller_price']} dropped below "
                f"min_acceptable {agent.state['min_acceptable']}"
            )
            assert res["deal_made"] is False, (
                f"Agent must never accept sub-BATNA offer ${offer} (< $195.0)"
            )


@pytest.mark.parametrize("profile_id", EXPECTED_PROFILES)
def test_deal_closing_offer_sets_deal_made_cleanly(rl_model, offline_nlp, profile_id):
    agent = RLNegotiationAgent(
        rl_model=rl_model,
        profile_id=profile_id,
        nlp_engine=offline_nlp,
    )
    neutral = np.array(_NEUTRAL_VEC, dtype="float32")
    closing_price = agent.state["listing_price"]

    res = agent.process_message(
        f"Sounds fair, I will pay ${closing_price:.0f}",
        neutral,
        neutral,
        bluff_score=0.0,
    )

    assert res["deal_made"] is True
    assert res["walkaway"] is False
    assert res["action_name"] == "accept_deal"
    assert res["agreed_price"] == pytest.approx(closing_price)
    assert agent.state["deal_made"] is True
    assert agent.state["negotiation_over"] is True
    assert agent.state["seller_price"] >= agent.state["min_acceptable"]
    assert "Accepted deal" in res["decision_rationale"]


def test_session_scorecard_and_coaching_recap(rl_model, offline_nlp):
    agent = RLNegotiationAgent(
        rl_model=rl_model,
        profile_id="b2b_procurement",
        nlp_engine=offline_nlp,
    )
    neutral = np.array(_NEUTRAL_VEC, dtype="float32")
    agent.process_message(
        "We can offer $4100",
        neutral,
        neutral,
        vision_confidence=0.80,
        privacy_mode=False,
    )
    agent.process_message(
        "Agreed, we will pay $4500",
        neutral,
        neutral,
        vision_confidence=0.90,
        privacy_mode=False,
    )

    scorecard = compute_session_scorecard(agent.state)
    assert scorecard["deal_status"] == "Deal Closed"
    assert scorecard["turns"] == 2
    assert scorecard["avg_visual_confidence"] == pytest.approx(0.85)
    assert scorecard["final_price"] >= scorecard["min_acceptable"]

    recap = offline_nlp.generate_coaching_recap(
        state=agent.state,
        profile=agent.profile,
        product_name=agent.product_name,
    )
    assert "1." in recap and "2." in recap and "3." in recap


def test_offline_greeting_question_and_offer_produce_distinct_natural_dialogue(rl_model, offline_nlp):
    agent = RLNegotiationAgent(
        rl_model=rl_model,
        profile_id="ecommerce_marketplace",
        nlp_engine=offline_nlp,
    )
    agent.reset(
        listing_price=200.0,
        min_acceptable=120.0,
        product_name="Wireless Noise-Canceling Headphones",
        profile_id="ecommerce_marketplace",
    )
    neutral = np.array(_NEUTRAL_VEC, dtype="float32")

    # Verify offline heuristic intent classification for all 3 turns
    assert classify_intent("Hi", client=None) == "greeting"
    assert classify_intent("Tell me more about the headphones", client=None) == "question"
    assert classify_intent("I offer $150", client=None) == "price_offer"

    res_greet = agent.process_message("Hi", neutral, neutral)
    res_question = agent.process_message("Tell me more about the headphones", neutral, neutral)
    res_offer = agent.process_message("I offer $150", neutral, neutral)

    responses = [res_greet["response"], res_question["response"], res_offer["response"]]
    assert len(set(responses)) == 3, f"Expected 3 distinct responses, got: {responses}"
    assert offline_nlp.last_nlg_mode == "offline_fallback"
    assert bool(offline_nlp.last_nlg_error)

    # Greeting must be warm & non-robotic (no "I'm holding at $200.")
    assert "holding at" not in res_greet["response"].lower()
    assert "$200" in res_greet["response"]

    # Question response must surface product quality/value details
    assert "holding at" not in res_question["response"].lower()
    assert any(
        kw in res_question["response"].lower()
        for kw in ("condition", "quality", "performance", "value", "details")
    )

    # Offer response must reference bargaining / target price while respecting BATNA
    assert f"${agent.state['seller_price']:.0f}" in res_offer["response"]
    assert agent.state["seller_price"] >= agent.state["min_acceptable"]
    assert len(agent.state["chat_history"]) == 6


def test_gemini_diagnostics_and_history_context_forwarding():
    captured_prompts = []

    class _MockResp:
        def __init__(self, text: str):
            self.text = text

    class _MockModels:
        def __init__(self):
            self.fail_next = False

        def generate_content(self, model: str, contents: str):
            captured_prompts.append(contents)
            if self.fail_next:
                raise RuntimeError("Quota exceeded 429")
            return _MockResp("Happy to share—these headphones have 30-hour battery life and are $200.")

    class _MockClient:
        def __init__(self):
            self.models = _MockModels()

    nlp = NLPEngine(api_key="")
    nlp.client = _MockClient()
    neutral = np.array(_NEUTRAL_VEC, dtype="float32")

    reply_ok = nlp.generate(
        action=0,
        face_vec=neutral,
        fused_vec=neutral,
        sp=200.0,
        ctx={
            "user_message": "Tell me more about the headphones",
            "recent_history": [
                {"role": "user", "text": "Hi"},
                {"role": "assistant", "text": "Hi! Asking $200—what would you like to know?"},
            ],
            "turn": 2,
            "product_name": "Wireless Headphones",
            "intent": "question",
            "listing_price": 200.0,
        },
    )
    assert nlp.last_nlg_mode == "gemini"
    assert nlp.last_nlg_error == ""
    assert "$200" in reply_ok
    assert "Tell me more about the headphones" in captured_prompts[-1]
    assert "Recent conversation history" in captured_prompts[-1]

    # Simulate Gemini API error -> logs warning, sets offline_fallback + exact error message
    nlp.client.models.fail_next = True
    reply_fb = nlp.generate(
        action=0,
        face_vec=neutral,
        fused_vec=neutral,
        sp=200.0,
        ctx={
            "user_message": "I offer $150",
            "turn": 3,
            "product_name": "Wireless Headphones",
            "intent": "price_offer",
            "buyer_offered": 150.0,
            "listing_price": 200.0,
        },
    )
    assert nlp.last_nlg_mode == "offline_fallback"
    assert "RuntimeError: Quota exceeded 429" in nlp.last_nlg_error
    assert "$200" in reply_fb
