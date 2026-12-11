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
from core.nlg import NLPEngine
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
