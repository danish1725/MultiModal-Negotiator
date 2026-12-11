"""
app.py
------
ADAPT Assistant & Post-Session Coaching Dashboard (Stage 4)
Thin Streamlit UI wired to `core/` (strategy, fusion, NLG, profiles, scraper)
and `perception/` (MediaPipe FaceLandmarker + CLAHE + ViT crop pipeline).
"""

import logging
import os
import threading
import warnings
from typing import Optional

import av
import cv2
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from dotenv import load_dotenv
from stable_baselines3 import PPO
from streamlit_webrtc import RTCConfiguration, webrtc_streamer
from transformers import pipeline as hf_pipeline

from core import (
    ACTION_NAMES,
    DEFAULT_PROFILE_ID,
    EMOTION_COLORS,
    EMOTION_NAMES,
    IDX_ANG,
    IDX_DIS,
    IDX_FEA,
    IDX_HAP,
    IDX_NEU,
    IDX_SUR,
    RLNegotiationAgent,
    WA_NEGATIVE_N,
    WA_NONSENSE_N,
    WA_PATIENCE_START,
    WA_STALL_N,
    _NEUTRAL_VEC,
    classify_intent,
    compute_incongruence_score,
    compute_session_scorecard,
    extract_price,
    fuse_affect,
    get_profile,
    load_profiles,
    scrape_product_url,
)
from perception import (
    VisionPerceptionPipeline,
    VisionTelemetry,
    _safe_vec,
    load_vit_emotion_pipeline,
)

warnings.filterwarnings("ignore")
load_dotenv()
logger = logging.getLogger(__name__)

RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)


# ==============================================================================
# CACHED MODELS & THREAD-SAFE VISION BRIDGE
# ==============================================================================
@st.cache_resource
def load_models():
    logger.info("[ADAPT] Loading Pretrained Vision Model...")
    vision_pipe = load_vit_emotion_pipeline()

    logger.info("[ADAPT] Loading Pretrained Text Model...")
    text_model_id = "j-hartmann/emotion-english-distilroberta-base"
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        t_model = AutoModelForSequenceClassification.from_pretrained(
            text_model_id, local_files_only=True
        )
        t_tok = AutoTokenizer.from_pretrained(text_model_id, local_files_only=True)
        text_pipe = hf_pipeline(
            "text-classification",
            model=t_model,
            tokenizer=t_tok,
            top_k=7,
            device=-1,
        )
    except Exception as exc:
        logger.info("Local text cache miss (%s); loading from hub...", exc)
        text_pipe = hf_pipeline(
            "text-classification",
            model=text_model_id,
            top_k=7,
            device=-1,
        )

    return vision_pipe, text_pipe


@st.cache_resource
def load_rl_model():
    if os.path.exists("phase2_brain.zip"):
        return PPO.load("phase2_brain.zip")
    return None


@st.cache_resource
def get_shared_vision_pipeline() -> VisionPerceptionPipeline:
    vm_pipe, _ = load_models()
    return VisionPerceptionPipeline(vision_pipe=vm_pipe)


class VisionBridge:
    """
    Thread-safe bridge between `streamlit-webrtc`'s background `video_frame_callback`
    thread and Streamlit's `@st.fragment(run_every=1.0)` UI loop.
    Never accesses `st.session_state` from the WebRTC worker thread.
    """

    def __init__(self, pipeline: VisionPerceptionPipeline):
        self._pipeline = pipeline
        self._lock = threading.Lock()
        self._privacy_mode = False
        self._telemetry = VisionTelemetry()

    def set_privacy_mode(self, enabled: bool) -> None:
        with self._lock:
            self._privacy_mode = bool(enabled)
            if self._privacy_mode:
                self._telemetry = VisionTelemetry()

    def process_video_frame(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)

        with self._lock:
            priv = self._privacy_mode

        if priv:
            h, w = img.shape[:2]
            dark = np.zeros_like(img)
            cv2.putText(
                dark,
                "PRIVACY MODE (TEXT-ONLY)",
                (max(12, w // 8), h // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (92, 160, 201),
                2,
                cv2.LINE_AA,
            )
            return av.VideoFrame.from_ndarray(dark, format="bgr24")

        annotated, tel = self._pipeline.process_frame(
            img, draw_overlay=True, sync_vit=False
        )
        with self._lock:
            self._telemetry = tel
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    def snapshot(self) -> VisionTelemetry:
        with self._lock:
            if self._privacy_mode:
                return VisionTelemetry()
            return self._telemetry


def make_video_frame_callback(bridge: VisionBridge):
    """Creates a closure bound to `bridge` for `webrtc_streamer(video_frame_callback=...)`."""

    def _callback(frame: av.VideoFrame) -> av.VideoFrame:
        return bridge.process_video_frame(frame)

    return _callback


# ==============================================================================
# MULTIMODAL TEXT & BLUFF HELPERS
# ==============================================================================
def text_emotion_from_message(text: str, text_pipe) -> np.ndarray:
    if not text:
        return _safe_vec(_NEUTRAL_VEC)
    results = text_pipe(text[:512])[0]
    vec = np.full(7, 0.004, dtype="float32")
    mapping = {
        "anger": 0,
        "disgust": 1,
        "fear": 2,
        "joy": 3,
        "neutral": 4,
        "sadness": 5,
        "surprise": 6,
    }
    for r in results:
        label = r["label"].lower()
        if label in mapping:
            vec[mapping[label]] = float(r["score"])
    return _safe_vec(vec)


def compute_bluff_score(
    face_vec: np.ndarray, text_vec: np.ndarray, vision_confidence: float = 1.0
) -> float:
    return compute_incongruence_score(
        face_vec, text_vec, vision_confidence=vision_confidence
    )


# ==============================================================================
# PLOTLY VISUALIZATION BUILDERS
# ==============================================================================
def incongruence_gauge_chart(score: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(float(score) * 100.0, 1),
            number=dict(suffix="%", font=dict(color="#c9a05c", size=22)),
            gauge=dict(
                axis=dict(range=[0, 100]),
                bar=dict(color="#c9a05c"),
                steps=[
                    dict(range=[0, 40], color="rgba(46, 204, 113, 0.14)"),
                    dict(range=[40, 65], color="rgba(230, 126, 34, 0.16)"),
                    dict(range=[65, 100], color="rgba(212, 87, 74, 0.22)"),
                ],
                threshold=dict(line=dict(color="#d4574a", width=2), value=45),
            ),
            title=dict(
                text="Affect Incongruence / Bluff Index",
                font=dict(color="#b8aa96", size=11),
            ),
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=18, r=18, t=32, b=8),
        height=175,
    )
    return fig


def emotion_distribution_chart(
    face_vec, fused_vec, privacy_mode: bool = False
) -> go.Figure:
    fp = [0.0] * 7 if privacy_mode else [round(v * 100, 1) for v in _safe_vec(face_vec)]
    mp = [round(v * 100, 1) for v in _safe_vec(fused_vec)]
    fig = go.Figure()
    if not privacy_mode:
        fig.add_trace(
            go.Bar(
                name="Face (ViT Crop)",
                x=EMOTION_NAMES,
                y=fp,
                marker_color=EMOTION_COLORS,
                text=[f"{p:.0f}%" for p in fp],
                textposition="outside",
            )
        )
    fig.add_trace(
        go.Bar(
            name="Text-Only Fused" if privacy_mode else "Fused Affect",
            x=EMOTION_NAMES,
            y=mp,
            marker_color=(
                EMOTION_COLORS if privacy_mode else ["rgba(232,220,200,0.22)"] * 7
            ),
            marker_line=dict(color=EMOTION_COLORS, width=2),
            text=[f"{p:.0f}%" for p in mp],
            textposition="outside",
        )
    )
    fig.update_layout(
        barmode="group",
        xaxis=dict(showgrid=False, tickfont=dict(color="#cbbba2", size=11)),
        yaxis=dict(range=[0, 118], showticklabels=False, showgrid=False),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(color="#b8aa96", size=10),
            bgcolor="rgba(0,0,0,0)",
        ),
        margin=dict(l=8, r=8, t=24, b=8),
        height=230,
    )
    return fig


def coaching_timeline_chart(state: dict) -> go.Figure:
    """
    Dual-axis Plotly timeline:
    - Left Y-axis ($): Seller Target Trajectory, Counterpart Offers, and BATNA Floor.
    - Right Y-axis (%): Fused Negative Affect & Positive Affect per turn.
    - Annotated markers for `frustration_spike` and high-incongruence `bluff` events.
    """
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    turns = int(state.get("turn", 0))
    lp = float(state.get("listing_price", 200.0))
    ma = float(state.get("min_acceptable", 120.0))
    price_hist = list(state.get("price_history") or [lp])

    x_price = list(range(len(price_hist)))
    fig.add_trace(
        go.Scatter(
            x=x_price,
            y=price_hist,
            mode="lines+markers",
            name="Assistant Target ($)",
            line=dict(color="#c9a05c", width=3),
            marker=dict(size=8, color="#c9a05c"),
        ),
        secondary_y=False,
    )

    # BATNA floor horizontal line
    max_x = max(turns, 1)
    fig.add_trace(
        go.Scatter(
            x=[0, max_x],
            y=[ma, ma],
            mode="lines",
            name=f"BATNA Floor (${ma:.0f})",
            line=dict(color="#d4574a", width=2, dash="dash"),
        ),
        secondary_y=False,
    )

    # Counterpart offers aligned to their exact turn index (1..turns)
    turn_offers = state.get("turn_buyer_offers") or []
    offer_x = [idx + 1 for idx, val in enumerate(turn_offers) if val is not None]
    offer_y = [float(val) for val in turn_offers if val is not None]
    if offer_x:
        fig.add_trace(
            go.Scatter(
                x=offer_x,
                y=offer_y,
                mode="lines+markers",
                name="Counterpart Offer ($)",
                line=dict(color="#5bc0de", width=2.5, dash="dot"),
                marker=dict(size=8, symbol="diamond", color="#5bc0de"),
            ),
            secondary_y=False,
        )

    # Negative & Positive Affect trajectories across turns 1..N
    fused_hist = state.get("fused_emotion_history") or []
    if fused_hist:
        t_axis = list(range(1, len(fused_hist) + 1))
        neg_series = [
            round((float(v[IDX_ANG]) + float(v[IDX_DIS]) + float(v[IDX_FEA])) * 100.0, 1)
            for v in fused_hist
        ]
        pos_series = [
            round((float(v[IDX_HAP]) + float(v[IDX_SUR])) * 100.0, 1)
            for v in fused_hist
        ]

        fig.add_trace(
            go.Scatter(
                x=t_axis,
                y=neg_series,
                mode="lines+markers",
                name="Negative Affect (%)",
                line=dict(color="#e67e22", width=2),
                fill="tozeroy",
                fillcolor="rgba(212, 87, 74, 0.10)",
            ),
            secondary_y=True,
        )
        fig.add_trace(
            go.Scatter(
                x=t_axis,
                y=pos_series,
                mode="lines+markers",
                name="Positive Affect (%)",
                line=dict(color="#2ecc71", width=2),
            ),
            secondary_y=True,
        )

        # Annotate frustration spikes and bluff turns from timeline_events & bluff_history
        events = state.get("timeline_events") or []
        bluff_hist = state.get("bluff_history") or []
        spike_x, spike_y, spike_texts = [], [], []
        bluff_x, bluff_y, bluff_texts = [], [], []

        for ev in events:
            t_idx = int(ev.get("turn", 0))
            if ev.get("frustration_spike") and 1 <= t_idx <= len(neg_series):
                spike_x.append(t_idx)
                spike_y.append(neg_series[t_idx - 1])
                spike_texts.append(ev.get("event_note", "Frustration Spike"))

        for idx, b_val in enumerate(bluff_hist):
            t_idx = idx + 1
            if float(b_val) > 0.45 and 1 <= t_idx <= len(neg_series):
                bluff_x.append(t_idx)
                bluff_y.append(neg_series[t_idx - 1])
                bluff_texts.append(f"Turn {t_idx}: Incongruence/Bluff ({float(b_val):.0%})")

        if spike_x:
            fig.add_trace(
                go.Scatter(
                    x=spike_x,
                    y=spike_y,
                    mode="markers+text",
                    name="⚡ Frustration Spike",
                    text=["⚡ Spike"] * len(spike_x),
                    textposition="top center",
                    hovertext=spike_texts,
                    marker=dict(
                        size=14,
                        symbol="star",
                        color="#ff5252",
                        line=dict(width=1.5, color="#ffffff"),
                    ),
                ),
                secondary_y=True,
            )

        if bluff_x:
            fig.add_trace(
                go.Scatter(
                    x=bluff_x,
                    y=bluff_y,
                    mode="markers+text",
                    name="🎭 Bluff Alert",
                    text=["🎭 Bluff"] * len(bluff_x),
                    textposition="bottom center",
                    hovertext=bluff_texts,
                    marker=dict(
                        size=13,
                        symbol="triangle-up",
                        color="#f0c040",
                        line=dict(width=1.5, color="#1a1400"),
                    ),
                ),
                secondary_y=True,
            )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(22,19,16,0.65)",
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            font=dict(color="#cbbba2", size=11),
        ),
        margin=dict(l=16, r=16, t=42, b=16),
        height=370,
    )
    fig.update_xaxes(
        title_text="Negotiation Turn",
        dtick=1,
        gridcolor="rgba(255,255,255,0.06)",
        tickfont=dict(color="#b8aa96"),
    )
    fig.update_yaxes(
        title_text="Price ($)",
        gridcolor="rgba(255,255,255,0.06)",
        tickprefix="$",
        tickfont=dict(color="#c9a05c"),
        secondary_y=False,
    )
    fig.update_yaxes(
        title_text="Affect Intensity (%)",
        range=[0, 105],
        showgrid=False,
        ticksuffix="%",
        tickfont=dict(color="#e67e22"),
        secondary_y=True,
    )
    return fig


# ==============================================================================
# SESSION STATE & FRAGMENT TELEMETRY PANEL
# ==============================================================================
def _ss(key: str, default):
    if key not in st.session_state:
        st.session_state[key] = default


def _start_session(
    listing_price: float,
    min_acceptable: float,
    product_name: str,
    profile_id: str,
    product_info: Optional[dict] = None,
) -> None:
    info = product_info or {}
    st.session_state.product_info = info
    st.session_state.agent.reset(
        listing_price=listing_price,
        min_acceptable=min_acceptable,
        product_name=product_name,
        product_info=info,
        profile_id=profile_id,
    )
    prof = get_profile(profile_id)
    counterpart = prof.get("counterpart_label", "Buyer")
    desc_snippet = f" ({info.get('description', '')[:70]}…)" if info.get("description") else ""
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                f"Welcome! **{product_name}** is listed at **${listing_price:.0f}**{desc_snippet}. "
                f"As your counterpart, what offer or question would you like to open with, {counterpart}?"
            ),
            "action": "opening_anchor",
            "rationale": (
                f"Initialized '{prof.get('label', profile_id)}' anchor at ${listing_price:.2f} "
                f"(BATNA floor ${min(min_acceptable, listing_price):.2f})."
            ),
            "modality": (
                "text_only_fallback"
                if st.session_state.get("privacy_mode")
                else "multimodal"
            ),
            "event_note": None,
            "frustration_spike": False,
            "walkaway": False,
            "deal_made": False,
            "agreed_price": None,
            "reason": None,
            "is_bluff": False,
        }
    ]
    st.session_state.started = True
    st.session_state.face_vec = list(_NEUTRAL_VEC)
    st.session_state.last_text_vec = list(_NEUTRAL_VEC)
    st.session_state.fused_vec = list(_NEUTRAL_VEC)
    st.session_state.bluff_score = 0.0
    st.session_state.last_debug = {}
    st.session_state.pending_input = None
    st.session_state.coaching_recap = ""


@st.fragment(run_every=1.0)
def render_live_telemetry_panel() -> None:
    """
    Auto-refreshing 1 Hz telemetry panel isolated in a Streamlit fragment
    so live camera metrics, bars, and charts update smoothly without resetting chat input.
    """
    bridge: VisionBridge = st.session_state.vision_bridge
    priv: bool = bool(st.session_state.privacy_mode)
    tel: VisionTelemetry = bridge.snapshot()
    agent: RLNegotiationAgent = st.session_state.agent
    s = agent.state

    live_face = _safe_vec(_NEUTRAL_VEC) if priv else _safe_vec(tel.emotion_vec)
    live_conf = 0.0 if priv else float(tel.confidence)
    live_attn = 0.0 if priv else float(tel.attention_score)
    last_text = _safe_vec(st.session_state.get("last_text_vec", _NEUTRAL_VEC))

    # Keep latest camera vector accessible for the next chat turn submission
    st.session_state.face_vec = live_face.tolist()
    st.session_state.vision_confidence = live_conf

    fusion_live = fuse_affect(
        live_face, last_text, vision_confidence=live_conf, privacy_mode=priv
    )
    w_vis_pct = int(round(fusion_live["w_vis"] * 100))
    w_txt_pct = 100 - w_vis_pct

    # Displayed fused vector reflects latest turn or live preview before turn 1
    shown_fused = (
        fusion_live["fused_vec"]
        if s["turn"] == 0
        else _safe_vec(st.session_state.get("fused_vec", fusion_live["fused_vec"]))
    )
    shown_bluff = (
        0.0
        if priv
        else float(st.session_state.get("bluff_score", 0.0))
    )

    with st.container(border=True):
        hdr_l, hdr_r = st.columns([3, 2])
        with hdr_l:
            st.markdown("#### 🧠 Live Multimodal Telemetry")
        with hdr_r:
            if priv:
                st.badge("🔒 Privacy Mode (Text-Only)", color="orange")
            elif tel.face_detected and live_conf >= 0.25:
                st.badge(f"📸 Multimodal • {tel.fps:.1f} FPS", color="green")
            else:
                st.badge(f"⚠️ Text Fallback • {tel.fps:.1f} FPS", color="yellow")

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Turn", f"{s['turn']}/{agent.MAX_TURNS}", border=True)
        k2.metric("Target ($)", f"${s['seller_price']:.0f}", border=True)
        k3.metric("BATNA ($)", f"${s['min_acceptable']:.0f}", border=True)
        k4.metric(
            "Vision FPS",
            "OFF" if priv else f"{tel.fps:.1f}",
            border=True,
        )

        # Progress & fusion split bars
        b1, b2 = st.columns(2)
        with b1:
            st.progress(
                live_conf,
                text=(
                    "Visual Confidence: Disabled (Privacy Mode)"
                    if priv
                    else f"Visual Confidence: {live_conf:.0%}"
                ),
            )
            pose_summary = (
                "Head-Pose Attention: Off"
                if priv
                else (
                    f"Head-Pose Attention: {live_attn:.0%} "
                    f"(Y:{tel.yaw:+.0f}° P:{tel.pitch:+.0f}°)"
                )
            )
            st.progress(live_attn, text=pose_summary)

        with b2:
            st.progress(
                fusion_live["w_vis"],
                text=f"Fusion Split — Vision {w_vis_pct}% | Text {w_txt_pct}%",
            )
            pat_ratio = float(np.clip(s["patience"] / WA_PATIENCE_START, 0.0, 1.0))
            st.progress(
                pat_ratio,
                text=f"Assistant Patience: {s['patience']}/{WA_PATIENCE_START}",
            )

        g_col, s_col = st.columns([3, 2])
        with g_col:
            st.plotly_chart(
                incongruence_gauge_chart(shown_bluff),
                width="stretch",
                config={"displayModeBar": False},
                key="frag_incongruence_gauge",
            )
        with s_col:
            st.caption("**Guardrail Counters**")
            st.metric(
                "Negative Streak",
                f"{s['negative_streak']} / {WA_NEGATIVE_N}",
                border=True,
            )
            st.metric(
                "Stall / Nonsense",
                f"{s['stall_turns']}/{WA_STALL_N} • {s['nonsense_streak']}/{WA_NONSENSE_N}",
                border=True,
            )

        st.plotly_chart(
            emotion_distribution_chart(live_face, shown_fused, privacy_mode=priv),
            width="stretch",
            config={"displayModeBar": False},
            key="frag_emotion_bars",
        )


# ==============================================================================
# MAIN STREAMLIT APPLICATION
# ==============================================================================
def render_app():
    st.set_page_config(
        page_title="ADAPT — Multimodal Negotiation Assistant",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    _ss("agent", None)
    _ss("messages", [])
    _ss("started", False)
    _ss("face_vec", list(_NEUTRAL_VEC))
    _ss("last_text_vec", list(_NEUTRAL_VEC))
    _ss("fused_vec", list(_NEUTRAL_VEC))
    _ss("bluff_score", 0.0)
    _ss("last_debug", {})
    _ss("product_info", {})
    _ss("pending_input", None)
    _ss("profile_id", DEFAULT_PROFILE_ID)
    _ss("vision_confidence", 0.0)
    _ss("privacy_mode", False)
    _ss("coaching_recap", "")
    _ss("vision_bridge", None)

    _, text_pipe = load_models()
    rl_model = load_rl_model()
    profiles = load_profiles()

    if st.session_state.vision_bridge is None:
        st.session_state.vision_bridge = VisionBridge(get_shared_vision_pipeline())

    if st.session_state.agent is None:
        st.session_state.agent = RLNegotiationAgent(
            rl_model=rl_model,
            profile_id=st.session_state.profile_id,
        )

    # ------------------------------------------------------------------
    # SIDEBAR: Domain Profile Selector, Privacy Mode & Session Setup
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Session & Controls")

        privacy_toggled = st.toggle(
            "🔒 Privacy Mode (Text-Only)",
            value=bool(st.session_state.privacy_mode),
            key="privacy_toggle",
            help="Immediately disables camera perception and switches affect fusion to 100% text-only.",
        )
        st.session_state.privacy_mode = privacy_toggled
        st.session_state.vision_bridge.set_privacy_mode(privacy_toggled)
        if privacy_toggled:
            st.badge("🔒 Privacy Mode (Text-Only)", color="orange")

        st.divider()

        profile_keys = list(profiles.keys())
        current_idx = (
            profile_keys.index(st.session_state.profile_id)
            if st.session_state.profile_id in profile_keys
            else 0
        )
        selected_pid = st.selectbox(
            "Domain Profile",
            options=profile_keys,
            index=current_idx,
            key="profile_selectbox",
            format_func=lambda pid: profiles[pid].get("label", pid),
        )
        profile_changed = selected_pid != st.session_state.profile_id
        st.session_state.profile_id = selected_pid
        active_prof = get_profile(selected_pid)

        st.caption(f"**Role Framing:** {active_prof.get('role_framing', '')}")
        st.caption(f"**Tone Policy:** {active_prof.get('tone_policy', '')}")

        def_lp = int(active_prof.get("default_listing_price", 200))
        def_ma = max(
            1, int(round(def_lp * float(active_prof.get("batna_floor_ratio", 0.60))))
        )
        def_pn = active_prof.get("default_product", "Wireless Headphones")

        setup_tab_m, setup_tab_u = st.tabs(["📝 Manual", "🔗 Product URL"])
        with setup_tab_m:
            pn = st.text_input(
                "Product / Deal Name",
                value=def_pn,
                key=f"pn_{selected_pid}",
            )
            lp = st.number_input(
                "Listing / Target Price ($)",
                value=def_lp,
                min_value=1,
                key=f"lp_{selected_pid}",
            )
            ma = st.number_input(
                "BATNA Floor / Min Acceptable ($)",
                value=def_ma,
                min_value=1,
                max_value=max(1, int(lp)),
                key=f"ma_{selected_pid}",
            )
            if st.button(
                "🚀 Start / Reset Session",
                type="primary",
                width="stretch",
                key="start_reset_btn",
            ):
                _start_session(lp, ma, pn, selected_pid)
                st.rerun()

        with setup_tab_u:
            url_in = st.text_input("Product URL", "", placeholder="https://…")
            lp_ov = st.number_input(
                "Override Target Price ($, 0=auto)", value=0, min_value=0
            )
            if st.button("🌐 Fetch URL & Start", width="stretch"):
                with st.spinner("Scraping product metadata…"):
                    info = scrape_product_url(url_in)
                if info.get("error"):
                    st.warning(f"Scrape fallback: {info['error']}")
                pname = info.get("title") or def_pn
                ulp = (
                    float(lp_ov)
                    if lp_ov > 0
                    else (float(info["price"]) if info.get("price") else float(def_lp))
                )
                uma = round(ulp * float(active_prof.get("batna_floor_ratio", 0.68)), 2)
                _start_session(ulp, uma, pname, selected_pid, product_info=info)
                st.rerun()

        # Auto-initialize default session on first load or unstarted profile switch
        if not st.session_state.started or (
            profile_changed and st.session_state.agent.state.get("turn", 0) == 0
        ):
            _start_session(lp, ma, pn, selected_pid)

    # ------------------------------------------------------------------
    # PROCESS PENDING CHAT TURN
    # ------------------------------------------------------------------
    _pending = st.session_state.get("pending_input")
    if _pending and st.session_state.get("started"):
        with st.spinner("🧠 Evaluating affect fusion & PPO strategy..."):
            _text = _pending["text"]
            _priv = bool(_pending.get("privacy_mode", False))
            _face = (
                _safe_vec(_NEUTRAL_VEC)
                if _priv
                else np.array(_pending["face_vec"], dtype="float32")
            )
            _vconf = 0.0 if _priv else float(_pending.get("vision_confidence", 0.0))
            _text_vec = text_emotion_from_message(_text, text_pipe)
            _fusion = fuse_affect(_face, _text_vec, _vconf, privacy_mode=_priv)
            _fused = _fusion["fused_vec"]
            _bluff = compute_incongruence_score(
                _face, _text_vec, _vconf, privacy_mode=_priv
            )
            _result = st.session_state.agent.process_message(
                _text,
                _face,
                _fused,
                _bluff,
                vision_confidence=_vconf,
                privacy_mode=_priv,
                text_vec=_text_vec,
            )

        st.session_state.last_text_vec = _text_vec.tolist()
        st.session_state.fused_vec = _result["fused_vec"]
        st.session_state.bluff_score = _result["bluff_score"]
        st.session_state.last_debug = _result
        st.session_state.coaching_recap = ""  # Invalidate cached recap after new turn

        latest_ev = _result.get("latest_event") or {}
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": _result["response"],
                "action": _result["action_name"],
                "rationale": _result.get("decision_rationale", ""),
                "coaching_hint": _result.get("coaching_hint", ""),
                "modality": _result.get("active_modality", "multimodal"),
                "w_vis": _result.get("w_vis", 0.0),
                "w_text": _result.get("w_text", 1.0),
                "event_note": latest_ev.get("event_note"),
                "frustration_spike": bool(latest_ev.get("frustration_spike", False)),
                "walkaway": _result.get("walkaway", False),
                "deal_made": _result.get("deal_made", False),
                "agreed_price": _result.get("agreed_price"),
                "reason": _result.get("reason"),
                "is_bluff": _result.get("is_bluff", False),
            }
        )
        st.session_state.pending_input = None

    # ------------------------------------------------------------------
    # HEADER & ACTIVE BADGES
    # ------------------------------------------------------------------
    s = st.session_state.agent.state
    active_profile = st.session_state.agent.profile

    title_col, badge_col = st.columns([3, 2])
    with title_col:
        st.title("🧠 ADAPT Negotiation & Coaching Assistant")
        st.caption(
            f"**Profile:** `{active_profile.get('label')}` • "
            f"**Deal:** `{st.session_state.agent.product_name}` • "
            "MediaPipe FaceLandmarker + ViT + DistilRoBERTa + PPO RL + Gemini 2.5 Flash"
        )
    with badge_col:
        with st.container(horizontal=True):
            st.badge(f"Profile: {active_profile.get('label')}", color="blue")
            if st.session_state.privacy_mode:
                st.badge("🔒 Privacy Mode (Text-Only)", color="orange")
            else:
                st.badge("📸 Multimodal Camera Enabled", color="green")

    # ------------------------------------------------------------------
    # TWO-TAB WORKSPACE
    # ------------------------------------------------------------------
    tab_live, tab_coach = st.tabs(
        [
            "💬 Tab 1 — Live Negotiation Assistant",
            "📈 Tab 2 — Post-Session Coaching & Timeline",
        ]
    )

    # ==================================================================
    # TAB 1: LIVE NEGOTIATION ASSISTANT
    # ==================================================================
    with tab_live:
        col_left, col_right = st.columns([1.05, 0.95])

        with col_left:
            # 1) Camera Feed (immediately disabled when Privacy Mode is ON)
            with st.container(border=True):
                if st.session_state.privacy_mode:
                    st.badge("🔒 Privacy Mode (Text-Only)", color="orange")
                    st.caption(
                        "Camera processing is disabled. Affect fusion is locked to "
                        "**100% Text Semantics** (`w_vis = 0%`, `incongruence = 0%`)."
                    )
                elif _is_live_webrtc_runtime():
                    webrtc_streamer(
                        key="adapt_webrtc_cam",
                        video_frame_callback=make_video_frame_callback(
                            st.session_state.vision_bridge
                        ),
                        rtc_configuration=RTC_CONFIGURATION,
                        media_stream_constraints={
                            "video": {
                                "width": {"ideal": 480, "max": 640},
                                "height": {"ideal": 360, "max": 480},
                                "frameRate": {"ideal": 15, "max": 20},
                            },
                            "audio": False,
                        },
                        async_processing=True,
                    )
                else:
                    st.caption("📸 Camera stream inactive in headless test runner.")

            # 2) Live Negotiation Chat + Compact "Why this move?" Badges
            with st.container(border=True):
                st.markdown("#### 💬 Negotiation Dialogue")
                chat_box = st.container(height=360)
                with chat_box:
                    for msg in st.session_state.messages:
                        with st.chat_message(msg["role"]):
                            st.markdown(msg["content"])

                            if msg["role"] == "assistant":
                                mod_label = (
                                    "🔒 Text-Only"
                                    if msg.get("modality") == "text_only_fallback"
                                    else "🔀 Multimodal"
                                )
                                action_tag = msg.get("action", "stay_firm")
                                spike_tag = (
                                    " • ⚡ Frustration Spike De-escalation"
                                    if msg.get("frustration_spike")
                                    else ""
                                )
                                bluff_tag = (
                                    " • 🎭 Bluff Call"
                                    if msg.get("is_bluff")
                                    else ""
                                )

                                with st.expander(
                                    f"Why this move? — `{action_tag}` ({mod_label}{spike_tag}{bluff_tag})",
                                    expanded=False,
                                ):
                                    if msg.get("rationale"):
                                        st.caption(f"**Decision Rationale:** {msg['rationale']}")
                                    if msg.get("event_note"):
                                        st.caption(f"**Event Alignment:** {msg['event_note']}")
                                    if msg.get("coaching_hint"):
                                        st.caption(f"💡 **Tactical Hint:** {msg['coaching_hint']}")

                                if msg.get("deal_made"):
                                    agreed_val = (
                                        msg["agreed_price"]
                                        if msg.get("agreed_price") is not None
                                        else s["seller_price"]
                                    )
                                    st.success(
                                        f"🎉 Deal Agreed at **${agreed_val:.2f}**!"
                                    )
                                if msg.get("walkaway") and msg.get("reason"):
                                    st.error(f"⚠️ Walk-away: {msg['reason']}")

                if s.get("negotiation_over"):
                    if s.get("deal_made"):
                        st.success(
                            "🎉 Session complete — Deal closed! Open **Tab 2** for your Coaching Scorecard & Timeline."
                        )
                    else:
                        st.warning(
                            "⚠️ Session concluded — Assistant walked away to protect BATNA. Open **Tab 2** for Coaching Recap."
                        )
                else:
                    user_input = st.chat_input(
                        f"Send an offer or question on {st.session_state.agent.product_name}…",
                        key="live_chat_input",
                    )
                    if user_input:
                        snap = st.session_state.vision_bridge.snapshot()
                        live_priv = bool(st.session_state.privacy_mode)
                        snap_face = (
                            list(_NEUTRAL_VEC)
                            if live_priv
                            else snap.emotion_vec.tolist()
                        )
                        snap_conf = 0.0 if live_priv else float(snap.confidence)

                        st.session_state.messages.append(
                            {
                                "role": "user",
                                "content": user_input,
                            }
                        )
                        st.session_state.pending_input = {
                            "text": user_input,
                            "face_vec": snap_face,
                            "vision_confidence": snap_conf,
                            "privacy_mode": live_priv,
                        }
                        st.rerun()

        with col_right:
            render_live_telemetry_panel()

    # ==================================================================
    # TAB 2: POST-SESSION COACHING & TIMELINE
    # ==================================================================
    with tab_coach:
        scorecard = compute_session_scorecard(s)

        st.subheader("📊 Session Scorecard")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Deal Status",
            scorecard["deal_status"],
            f"{scorecard['turns']} turn(s)",
            border=True,
        )
        m2.metric(
            "Final / Current vs Target",
            f"${scorecard['final_price']:.2f}",
            (
                f"Target ${scorecard['listing_price']:.0f} • "
                f"BATNA ${scorecard['min_acceptable']:.0f}"
            ),
            border=True,
        )
        m3.metric(
            "Total Concessions",
            f"{scorecard['total_concessions']}",
            f"{scorecard['batna_retention_pct']:.0f}% BATNA margin retained",
            border=True,
        )
        m4.metric(
            "Avg Visual Confidence",
            f"{scorecard['avg_visual_confidence']:.0%}",
            (
                "Text-Only / Camera Off"
                if scorecard["avg_visual_confidence"] < 0.01
                else f"{scorecard['frustration_spikes']} spike(s) • {scorecard['bluff_alerts']} bluff(s)"
            ),
            border=True,
        )

        with st.container(border=True):
            st.markdown("#### 📈 Offer Trajectory & Affect Event Timeline")
            st.caption(
                "Tracks Assistant Target ($) and Counterpart Offers ($) against Negative & Positive Affect (%), "
                "highlighting post-move frustration spikes (⚡) and incongruence/bluff alerts (🎭)."
            )
            st.plotly_chart(
                coaching_timeline_chart(s),
                width="stretch",
                config={"displayModeBar": False},
                key="coaching_dual_axis_timeline",
            )

            events = s.get("timeline_events") or []
            if events:
                with st.expander(f"📋 Turn-by-Turn Affect Event Log ({len(events)} turns)", expanded=False):
                    for ev in events:
                        icon = "⚡" if ev.get("frustration_spike") else "•"
                        st.markdown(
                            f"{icon} **Turn {ev.get('turn')}** "
                            f"(`prev move: {ev.get('trigger_action') or 'opening'}`) — "
                            f"{ev.get('event_note')}"
                        )

        with st.container(border=True):
            recap_hdr_l, recap_hdr_r = st.columns([3, 1])
            with recap_hdr_l:
                st.markdown("#### 🎓 AI Negotiation Coaching Recap")
                st.caption(
                    "Synthesizes 3 actionable takeaways from your price discipline, emotional pacing, and BATNA retention."
                )
            with recap_hdr_r:
                gen_clicked = st.button(
                    "✨ Generate AI Coaching Recap",
                    type="primary",
                    width="stretch",
                    key="generate_recap_btn",
                )

            if gen_clicked:
                with st.spinner("Synthesizing 3 actionable coaching takeaways…"):
                    st.session_state.coaching_recap = (
                        st.session_state.agent.nlp.generate_coaching_recap(
                            state=s,
                            profile=active_profile,
                            product_name=st.session_state.agent.product_name,
                        )
                    )

            if st.session_state.coaching_recap:
                st.markdown(st.session_state.coaching_recap)
            else:
                st.info(
                    "Click **✨ Generate AI Coaching Recap** above after one or more negotiation turns "
                    "to receive 3 tailored takeaways."
                )


def _is_live_webrtc_runtime() -> bool:
    """Returns True in a live Streamlit server; False inside `st.testing.v1.AppTest` mock runtime."""
    try:
        from streamlit.runtime.runtime import Runtime

        return Runtime.exists() and hasattr(Runtime.instance(), "_session_mgr")
    except Exception:
        return False


def _is_streamlit_runtime() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


if __name__ == "__main__" or _is_streamlit_runtime():
    render_app()
