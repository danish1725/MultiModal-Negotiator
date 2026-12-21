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

    # Tab 2: Re-enable camera mode, exercise Start/Stop Capture, log moment & live suggestion
    at.toggle(key="privacy_toggle").set_value(False).run(timeout=30)
    assert not at.exception, f"Privacy untoggle exception: {at.exception}"
    at.button(key="copilot_start_btn").click().run(timeout=30)
    assert not at.exception, f"Co-Pilot start capture exception: {at.exception}"
    at.button(key="copilot_stop_btn").click().run(timeout=30)
    assert not at.exception, f"Co-Pilot stop capture exception: {at.exception}"

    at.text_input(key="copilot_moment_note").set_value("Quoted $195 bundle").run(timeout=30)
    assert not at.exception, f"Co-Pilot note exception: {at.exception}"
    at.button(key="moment_price_btn").click().run(timeout=30)
    assert not at.exception, f"Co-Pilot moment button exception: {at.exception}"
    assert len(at.session_state["copilot"].meeting_events) >= 1

    at.button(key="copilot_suggest_btn").click().run(timeout=30)
    assert not at.exception, f"Co-Pilot live suggestion exception: {at.exception}"
    assert len(at.session_state["copilot_suggestion"]) > 15

    # Tab 3: Trigger "Generate AI Coaching Recap" for Practice Session, then switch to Live Call Co-Pilot
    at.button(key="generate_recap_btn").click().run(timeout=30)
    assert not at.exception, f"Coaching recap exception: {at.exception}"
    recap = at.session_state["coaching_recap"]
    assert "1." in recap and "2." in recap and "3." in recap

    at.segmented_control(key="coaching_session_selector").set_value(
        "Live Call Co-Pilot (Tab 2)"
    ).run(timeout=30)
    assert not at.exception, f"Tab 3 session selector exception: {at.exception}"
    at.button(key="generate_recap_btn").click().run(timeout=30)
    assert not at.exception, f"Co-Pilot coaching recap exception: {at.exception}"
    cp_recap = at.session_state["copilot_coaching_recap"]
    assert "1." in cp_recap and "2." in cp_recap and "3." in cp_recap

    # Verify Frosted-Glass Navy/Cream/Coral stylesheet & components rendered via st.html
    rendered_html = "\n".join(getattr(h, "body", "") or "" for h in at.get("html"))
    assert "Plus+Jakarta+Sans" in rendered_html
    assert "#14213D" in rendered_html
    assert "#F4EDE0" in rendered_html
    assert "#FF6B5B" in rendered_html
    assert "adapt-header-wrap" in rendered_html
    assert "adapt-nudge-card" in rendered_html
    assert "adapt-feature-strip" in rendered_html


def test_streamlit_config_toml_tokens():
    import tomllib

    cfg_path = os.path.join(WORKSPACE_DIR, ".streamlit", "config.toml")
    assert os.path.exists(cfg_path)
    with open(cfg_path, "rb") as f:
        cfg = tomllib.load(f)
    theme = cfg["theme"]
    assert theme["base"] == "dark"
    assert theme["primaryColor"] == "#FF6B5B"
    assert theme["backgroundColor"] == "#14213D"
    assert theme["secondaryBackgroundColor"] == "#1B2B4B"
    assert theme["textColor"] == "#F4EDE0"
    assert theme["font"] == "sans serif"


def test_lite_ui_flag_disables_backdrop_blur_and_preserves_palette(monkeypatch):
    from ui.theme import build_theme_css, is_lite_ui_enabled

    monkeypatch.setenv("LITE_UI", "0")
    assert is_lite_ui_enabled() is False
    frosted_css = build_theme_css()
    assert "backdrop-filter: blur(" in frosted_css
    assert "#14213D" in frosted_css
    assert "#F4EDE0" in frosted_css
    assert "#FF6B5B" in frosted_css

    monkeypatch.setenv("LITE_UI", "1")
    assert is_lite_ui_enabled() is True
    lite_css = build_theme_css()
    assert "blur(" not in lite_css
    assert "backdrop-filter: none !important;" in lite_css
    assert "transition: none !important;" in lite_css
    assert "animation: none !important;" in lite_css
    assert "background-attachment: scroll !important;" in lite_css
    # Exact Navy / Cream / Coral palette must remain intact
    assert "#14213D" in lite_css
    assert "#F4EDE0" in lite_css
    assert "#FF6B5B" in lite_css

    # Verify full Streamlit app renders cleanly with LITE_UI=1 active
    os.environ["GEMINI_API_KEY"] = ""
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run(timeout=45)
    assert not at.exception, f"LITE_UI=1 AppTest exception: {at.exception}"
    rendered_html = "\n".join(getattr(h, "body", "") or "" for h in at.get("html"))
    assert "blur(" not in rendered_html
    assert "backdrop-filter: none !important;" in rendered_html
    assert "#14213D" in rendered_html
    assert "#F4EDE0" in rendered_html
    assert "#FF6B5B" in rendered_html


def test_feature_strip_three_rate_text_and_theme_css_optimizations(monkeypatch):
    import ui.theme as theme_mod

    # 1) Verify CSS optimizations: :has(iframe) flat rule, scroll attachment, single <link> font load, lru_cache
    monkeypatch.setenv("LITE_UI", "0")
    theme_mod.build_theme_css.cache_clear()
    css_first = theme_mod.build_theme_css()
    css_second = theme_mod.build_theme_css()
    assert css_first is css_second
    assert theme_mod.build_theme_css.cache_info().hits >= 1

    assert '[data-testid="stVerticalBlockBorderWrapper"]:has(iframe)' in css_first
    assert "background: rgba(20, 33, 61, 0.88) !important;" in css_first
    assert "backdrop-filter: blur(16px)" in css_first
    assert "background-attachment: scroll !important;" in css_first
    assert "background-attachment: fixed" not in css_first
    assert "@import" not in css_first
    assert '<link href="https://fonts.googleapis.com/css2?family=Inter:' in css_first
    assert "Plus+Jakarta+Sans" in css_first

    # 2) Verify render_feature_strip multi-rate text, legacy fallback, and privacy mode
    rendered_blocks = []
    monkeypatch.setattr(theme_mod.st, "html", lambda markup: rendered_blocks.append(markup))

    theme_mod.render_feature_strip(
        fps=18.4,
        confidence=0.82,
        modality="multimodal",
        profile="Marketplace Bargaining",
        capture_fps=18.4,
        pipeline_fps=12.6,
        vit_hz=2.1,
    )
    assert "18.4 FPS video · 12.6 Hz analysis · 2.1 Hz emotion" in rendered_blocks[-1]

    # Backward-compatible call without optional rate kwargs
    theme_mod.render_feature_strip(
        fps=18.4,
        confidence=0.82,
        modality="multimodal",
        profile="Marketplace Bargaining",
    )
    assert ">18.4 FPS<" in rendered_blocks[-1]

    # Privacy / text-only fallback still shows OFF
    theme_mod.render_feature_strip(
        fps=18.4,
        confidence=0.0,
        modality="text_only_fallback",
        profile="Marketplace Bargaining",
        capture_fps=18.4,
        pipeline_fps=12.6,
        vit_hz=2.1,
    )
    assert "OFF (Text-Only)" in rendered_blocks[-1]
