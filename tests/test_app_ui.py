"""
tests/test_app_ui.py
--------------------
Stage 4 end-to-end headless Streamlit UI verification using `streamlit.testing.v1.AppTest`.
Simulates a complete 3-turn negotiation session, Privacy Mode toggle, Domain Profile
controls, Tab 1 rationale badges + fragment telemetry, and Tab 2 Scorecard, Dual-Axis
Timeline, and AI Coaching Recap with zero Python tracebacks.
"""

import os
import sys

from streamlit.testing.v1 import AppTest

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if WORKSPACE_DIR not in sys.path:
    sys.path.insert(0, WORKSPACE_DIR)

APP_PATH = os.path.join(WORKSPACE_DIR, "app.py")


def test_full_3_turn_streamlit_session_privacy_toggle_and_coaching_tab():
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    # Ensure offline deterministic NLG inside UI test so no external network calls occur
    os.environ["GEMINI_API_KEY"] = ""

    at.run(timeout=45)
    assert not at.exception, f"Initial load exception: {at.exception}"
    assert at.session_state["started"] is True

    # Verify Domain Profile selector renders all 3 formatted profile labels
    prof_box = at.selectbox(key="profile_selectbox")
    assert set(prof_box.options) == {
        "Sales Training",
        "Marketplace Bargaining",
        "B2B Procurement",
    }

    # Turn 1: Opening question in default multimodal mode
    at.chat_input(key="live_chat_input").set_value(
        "Hi, is there any flexibility on the price?"
    ).run(timeout=30)
    assert not at.exception, f"Turn 1 exception: {at.exception}"
    assert at.session_state["agent"].state["turn"] == 1

    # Toggle Privacy Mode (Text-Only) ON
    at.toggle(key="privacy_toggle").set_value(True).run(timeout=30)
    assert not at.exception, f"Privacy toggle exception: {at.exception}"
    assert at.session_state["privacy_mode"] is True

    # Turn 2: Counter-offer while Privacy Mode is active
    at.chat_input(key="live_chat_input").set_value(
        "That feels rigid! Can you do $165?"
    ).run(timeout=30)
    assert not at.exception, f"Turn 2 exception: {at.exception}"
    assert at.session_state["agent"].state["turn"] == 2
    last_msg = at.session_state["messages"][-1]
    assert last_msg["role"] == "assistant"
    assert last_msg["modality"] == "text_only_fallback"
    assert len(last_msg["rationale"]) > 10

    # Turn 3: Deal-closing offer at full listing target ($200)
    at.chat_input(key="live_chat_input").set_value(
        "Alright, deal — I will pay $200"
    ).run(timeout=30)
    assert not at.exception, f"Turn 3 exception: {at.exception}"
    state = at.session_state["agent"].state
    assert state["turn"] == 3
    assert state["deal_made"] is True
    assert state["negotiation_over"] is True

    # Tab 2: Trigger "Generate AI Coaching Recap" button and verify 3 takeaways render
    at.button(key="generate_recap_btn").click().run(timeout=30)
    assert not at.exception, f"Coaching recap exception: {at.exception}"
    recap = at.session_state["coaching_recap"]
    assert "1." in recap and "2." in recap and "3." in recap
