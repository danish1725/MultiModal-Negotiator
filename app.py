"""
app.py
------
ADAPT Assistant & Post-Session Coaching Dashboard
Frosted-Glass Navy / Cream / Coral Streamlit UI wired to `ui/theme.py`,
`core/` (strategy, fusion, NLG, profiles, scraper, copilot), and
`perception/` (MediaPipe FaceLandmarker + CLAHE + ViT crop + mss capture).
"""

from dataclasses import replace
import logging
import os
import threading
import time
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
    LOCAL_CAPTURE,
    MeetingCoPilot,
    RLNegotiationAgent,
    VIT_ENDPOINT_URL,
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
    CoPilotCaptureRunner,
    LocalCameraStreamRunner,
    SCREEN_REGION_PRESETS,
    ScreenCaptureSource,
    VideoFileOrCamSource,
    VisionPerceptionPipeline,
    VisionTelemetry,
    _safe_vec,
    load_vit_emotion_pipeline,
)
from ui.theme import (
    COLORS,
    PLOTLY_THEME,
    apply_plotly_theme,
    inject_theme,
    render_feature_strip,
    render_header,
    render_nudge_card,
    render_status_banner,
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
    remote_vit_url = os.getenv("VIT_ENDPOINT_URL", VIT_ENDPOINT_URL).strip()
    if remote_vit_url:
        logger.info(
            "[ADAPT] Remote ViT endpoint configured (%s); skipping local PyTorch ViT load.",
            remote_vit_url,
        )
        vision_pipe = None
    else:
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


@st.cache_resource
def get_copilot_vision_pipeline() -> VisionPerceptionPipeline:
    vm_pipe, _ = load_models()
    return VisionPerceptionPipeline(vision_pipe=vm_pipe)


def _is_local_capture_enabled() -> bool:
    raw = os.getenv("LOCAL_CAPTURE")
    if raw is None:
        return bool(LOCAL_CAPTURE)
    return raw.strip().lower() in ("1", "true", "yes")


class VisionBridge:
    """
    Thread-safe bridge between `streamlit-webrtc`'s `queued_video_frames_callback`
    (or `LOCAL_CAPTURE=1` thread) and Streamlit's `@st.fragment` UI loop.
    Never accesses `st.session_state` or blocks on MediaPipe/ViT inside the callback.
    """

    def __init__(self, pipeline: VisionPerceptionPipeline):
        self._pipeline = pipeline
        self._lock = threading.Lock()
        self._privacy_mode = False
        self._telemetry = pipeline.latest_telemetry()
        self._last_frame_ts: float = 0.0

    def set_privacy_mode(self, enabled: bool) -> None:
        with self._lock:
            self._privacy_mode = bool(enabled)
            if self._privacy_mode:
                self._last_frame_ts = 0.0
                self._telemetry = VisionTelemetry(
                    remote_mode=self._pipeline.remote_mode,
                    remote_online=self._pipeline.remote_online,
                )

    def ingest_telemetry(self, tel: VisionTelemetry, now: Optional[float] = None) -> None:
        ts = time.perf_counter() if now is None else float(now)
        with self._lock:
            if not self._privacy_mode:
                self._telemetry = tel
                self._last_frame_ts = ts

    def record_ui_refresh(self) -> float:
        return self._pipeline.record_ui_refresh()

    def process_video_frame(
        self, frame: av.VideoFrame, arriving_count: int = 1
    ) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)

        with self._lock:
            priv = self._privacy_mode

        if priv:
            h, w = img.shape[:2]
            dark = np.full_like(img, (46, 24, 14))
            cv2.putText(
                dark,
                "PRIVACY MODE (TEXT-ONLY)",
                (max(12, w // 8), h // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (91, 107, 255),
                2,
                cv2.LINE_AA,
            )
            return av.VideoFrame.from_ndarray(dark, format="bgr24")

        annotated, tel = self._pipeline.process_stream_frame_fast(
            img,
            arriving_count=arriving_count,
            draw_overlay=True,
            copy_frame=False,
        )
        now = time.perf_counter()
        with self._lock:
            self._telemetry = tel
            self._last_frame_ts = now
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    def snapshot(self) -> VisionTelemetry:
        with self._lock:
            if self._privacy_mode:
                return VisionTelemetry(
                    remote_mode=self._pipeline.remote_mode,
                    remote_online=self._pipeline.remote_online,
                )
            if (
                self._last_frame_ts > 0.0
                and (time.perf_counter() - self._last_frame_ts) > 2.5
            ):
                return replace(
                    self._telemetry,
                    fps=0.0,
                    capture_fps=0.0,
                    pipeline_fps=0.0,
                    vit_hz=0.0,
                )
            return self._telemetry


def make_video_frame_callback(bridge: VisionBridge):
    """Single-frame callback closure bound to `bridge`."""

    def _callback(frame: av.VideoFrame) -> av.VideoFrame:
        return bridge.process_video_frame(frame, arriving_count=1)

    return _callback


def make_queued_video_frames_callback(bridge: VisionBridge):
    """
    Async `recv_queued` callback for `webrtc_streamer(queued_video_frames_callback=...)`:
    skips any queued frame backlog straight to `frames[-1]` while counting all arriving frames.
    """

    async def _queued_callback(frames: list[av.VideoFrame]) -> list[av.VideoFrame]:
        if not frames:
            return []
        out = bridge.process_video_frame(frames[-1], arriving_count=len(frames))
        return [out]

    return _queued_callback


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
# PLOTLY CHARTS (Styled with ui.theme.PLOTLY_THEME)
# ==============================================================================
def incongruence_gauge_chart(score: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(float(score) * 100.0, 1),
            number=dict(
                suffix="%",
                font=dict(
                    family="Plus Jakarta Sans, Inter, sans-serif",
                    color=COLORS["cream"],
                    size=24,
                ),
            ),
            gauge=dict(
                axis=dict(
                    range=[0, 100],
                    tickfont=dict(color=COLORS["cream_subtle"], size=10),
                ),
                bar=dict(color=PLOTLY_THEME["primary_series"]),
                bgcolor="rgba(14, 24, 46, 0.45)",
                borderwidth=1,
                bordercolor=COLORS["cream_border"],
                steps=[
                    dict(range=[0, 40], color="rgba(94, 234, 212, 0.12)"),
                    dict(range=[40, 65], color="rgba(246, 189, 96, 0.15)"),
                    dict(range=[65, 100], color="rgba(255, 107, 91, 0.22)"),
                ],
                threshold=dict(
                    line=dict(color=COLORS["coral"], width=2.5), value=45
                ),
            ),
            title=dict(
                text="Incongruence / Bluff Index",
                font=dict(
                    family="Plus Jakarta Sans, Inter, sans-serif",
                    color=COLORS["cream_muted"],
                    size=11,
                ),
            ),
        )
    )
    return apply_plotly_theme(
        fig, height=175, margin={"l": 16, "r": 16, "t": 34, "b": 8}
    )


def emotion_radar_chart(
    face_vec, fused_vec, privacy_mode: bool = False
) -> go.Figure:
    theta = EMOTION_NAMES + [EMOTION_NAMES[0]]
    fused_vals = _safe_vec(fused_vec).tolist()
    fused_closed = fused_vals + [fused_vals[0]]

    fig = go.Figure()
    if not privacy_mode:
        face_vals = _safe_vec(face_vec).tolist()
        face_closed = face_vals + [face_vals[0]]
        fig.add_trace(
            go.Scatterpolar(
                r=face_closed,
                theta=theta,
                name="Face (ViT)",
                fill="toself",
                fillcolor=COLORS["sky_fill"],
                line=dict(color=PLOTLY_THEME["secondary_series"], width=2),
            )
        )

    fig.add_trace(
        go.Scatterpolar(
            r=fused_closed,
            theta=theta,
            name="Text-Only" if privacy_mode else "Fused",
            fill="toself",
            fillcolor=COLORS["coral_fill"],
            line=dict(color=PLOTLY_THEME["primary_series"], width=2.5),
        )
    )
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(14, 24, 46, 0.45)",
            radialaxis=dict(
                visible=True,
                range=[0, 1],
                tickvals=[0.25, 0.5, 0.75],
                ticktext=["25%", "50%", "75%"],
                gridcolor= PLOTLY_THEME["gridcolor"],
                linecolor=COLORS["cream_border"],
                tickfont=dict(color=COLORS["cream_subtle"], size=8),
            ),
            angularaxis=dict(
                gridcolor=PLOTLY_THEME["gridcolor"],
                linecolor=COLORS["cream_border"],
                tickfont=dict(color=COLORS["cream"], size=10),
            ),
        )
    )
    return apply_plotly_theme(
        fig, height=205, margin={"l": 28, "r": 28, "t": 26, "b": 14}
    )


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
                marker_color=PLOTLY_THEME["secondary_series"],
                marker_line=dict(color=COLORS["cream_border"], width=1),
                text=[f"{p:.0f}%" for p in fp],
                textposition="outside",
                textfont=dict(color=COLORS["cream_muted"], size=10),
            )
        )
    fig.add_trace(
        go.Bar(
            name="Text-Only Fused" if privacy_mode else "Fused Affect",
            x=EMOTION_NAMES,
            y=mp,
            marker_color=PLOTLY_THEME["primary_series"],
            marker_line=dict(color="rgba(255,255,255,0.22)", width=1),
            text=[f"{p:.0f}%" for p in mp],
            textposition="outside",
            textfont=dict(color=COLORS["cream"], size=10),
        )
    )
    fig.update_layout(
        barmode="group",
        xaxis=dict(
            showgrid=False,
            tickfont=dict(color=COLORS["cream"], size=11),
        ),
        yaxis=dict(
            range=[0, 118],
            showticklabels=False,
            showgrid=True,
            gridcolor=PLOTLY_THEME["gridcolor"],
        ),
    )
    return apply_plotly_theme(
        fig, height=215, margin={"l": 8, "r": 8, "t": 26, "b": 6}
    )


def coaching_timeline_chart(state: dict) -> go.Figure:
    """
    Dual-axis Plotly timeline styled with `ui.theme.PLOTLY_THEME`:
    - Left Y-axis ($): Assistant Target (Coral), Counterpart Offers (Sky), BATNA Floor (Cream).
    - Right Y-axis (%): Negative Affect (Coral fill) & Positive Affect (Teal).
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
            line=dict(color=PLOTLY_THEME["primary_series"], width=3),
            marker=dict(size=8, color=PLOTLY_THEME["primary_series"]),
        ),
        secondary_y=False,
    )

    max_x = max(turns, 1)
    fig.add_trace(
        go.Scatter(
            x=[0, max_x],
            y=[ma, ma],
            mode="lines",
            name=f"BATNA Floor (${ma:.0f})",
            line=dict(
                color=PLOTLY_THEME["baseline_series"], width=2, dash="dash"
            ),
        ),
        secondary_y=False,
    )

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
                line=dict(
                    color=PLOTLY_THEME["secondary_series"], width=2.5, dash="dot"
                ),
                marker=dict(
                    size=8,
                    symbol="diamond",
                    color=PLOTLY_THEME["secondary_series"],
                ),
            ),
            secondary_y=False,
        )

    fused_hist = state.get("fused_emotion_history") or []
    if fused_hist:
        t_axis = list(range(1, len(fused_hist) + 1))
        neg_series = [
            round(
                (float(v[IDX_ANG]) + float(v[IDX_DIS]) + float(v[IDX_FEA])) * 100.0,
                1,
            )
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
                line=dict(color=COLORS["coral_bright"], width=2),
                fill="tozeroy",
                fillcolor="rgba(255, 107, 91, 0.12)",
            ),
            secondary_y=True,
        )
        fig.add_trace(
            go.Scatter(
                x=t_axis,
                y=pos_series,
                mode="lines+markers",
                name="Positive Affect (%)",
                line=dict(color=PLOTLY_THEME["positive_series"], width=2),
            ),
            secondary_y=True,
        )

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
                bluff_texts.append(
                    f"Turn {t_idx}: Incongruence/Bluff ({float(b_val):.0%})"
                )

        if spike_x:
            fig.add_trace(
                go.Scatter(
                    x=spike_x,
                    y=spike_y,
                    mode="markers+text",
                    name="Frustration Spike",
                    text=["Spike"] * len(spike_x),
                    textposition="top center",
                    textfont=dict(color=COLORS["cream"], size=10),
                    hovertext=spike_texts,
                    marker=dict(
                        size=14,
                        symbol="star",
                        color=COLORS["coral"],
                        line=dict(width=1.5, color=COLORS["cream"]),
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
                    name="Bluff Alert",
                    text=["Bluff"] * len(bluff_x),
                    textposition="bottom center",
                    textfont=dict(color=COLORS["cream"], size=10),
                    hovertext=bluff_texts,
                    marker=dict(
                        size=13,
                        symbol="triangle-up",
                        color=PLOTLY_THEME["warning_series"],
                        line=dict(width=1.5, color=COLORS["navy_deep"]),
                    ),
                ),
                secondary_y=True,
            )

    apply_plotly_theme(fig, height=370, margin={"l": 16, "r": 16, "t": 42, "b": 16})
    fig.update_layout(
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            font=dict(color=COLORS["cream_muted"], size=11),
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    fig.update_xaxes(
        title_text="Negotiation Turn / Event",
        dtick=1,
        gridcolor=PLOTLY_THEME["gridcolor"],
        tickfont=dict(color=COLORS["cream_muted"]),
        title_font=dict(color=COLORS["cream_muted"]),
    )
    fig.update_yaxes(
        title_text="Price ($)",
        gridcolor=PLOTLY_THEME["gridcolor"],
        tickprefix="$",
        tickfont=dict(color=COLORS["cream"]),
        title_font=dict(color=COLORS["cream"]),
        secondary_y=False,
    )
    fig.update_yaxes(
        title_text="Affect Intensity (%)",
        range=[0, 105],
        showgrid=False,
        ticksuffix="%",
        tickfont=dict(color=COLORS["cream_muted"]),
        title_font=dict(color=COLORS["cream_muted"]),
        secondary_y=True,
    )
    return fig


# ==============================================================================
# SESSION STATE & FRAGMENT TELEMETRY PANELS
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
    desc_snippet = (
        f" ({info.get('description', '')[:70]}…)" if info.get("description") else ""
    )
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


def _sync_webrtc_run_count(key: str = "adapt_webrtc_cam") -> None:
    """
    Keeps `streamlit-webrtc`'s `_last_rendered_run_count` synchronized across `@st.fragment`
    ticks so fragment refreshes do not cause `webrtc_streamer` to reset `RTCPeerConnection`
    on the next full-script chat turn.
    """
    ctx = st.session_state.get(key)
    if ctx is not None and hasattr(ctx, "_last_rendered_run_count"):
        try:
            from streamlit_webrtc.session_info import (
                get_script_run_count,
                get_this_session_info,
            )

            sinfo = get_this_session_info()
            if sinfo is not None:
                ctx._last_rendered_run_count = get_script_run_count(sinfo)
        except Exception as exc:
            logger.debug("WebRTC run-count sync skipped: %s", exc)


@st.fragment(run_every=0.125)
def render_local_capture_preview_fragment() -> None:
    """~8 Hz lightweight direct-OpenCV preview fragment used only when `LOCAL_CAPTURE=1`."""
    _sync_webrtc_run_count()
    local_runner: Optional[LocalCameraStreamRunner] = st.session_state.get(
        "local_cam_runner"
    )
    if local_runner is None or not local_runner.is_running:
        st.info("Click **Start Local Camera** above to begin direct OpenCV capture.")
        return
    rgb_preview, tel, disp_fps = local_runner.consume_preview()
    if rgb_preview is not None:
        st.image(rgb_preview, width="stretch")
        st.caption(
            f"Direct OpenCV (`CAP_DSHOW`) · Capture **{tel.capture_fps:.1f} FPS** · "
            f"Preview **{disp_fps:.1f} FPS** · Pipeline **{tel.pipeline_fps:.1f} FPS**"
        )
    else:
        st.caption("Warming up local OpenCV camera stream…")


@st.fragment(run_every=1.0)
def render_live_telemetry_panel() -> None:
    """
    Auto-refreshing 1 Hz telemetry panel isolated in a Streamlit fragment
    so live camera metrics, bars, and charts update smoothly without resetting chat input.
    """
    _sync_webrtc_run_count()
    bridge: VisionBridge = st.session_state.vision_bridge
    bridge.record_ui_refresh()
    priv: bool = bool(st.session_state.privacy_mode)
    tel: VisionTelemetry = bridge.snapshot()
    agent: RLNegotiationAgent = st.session_state.agent
    s = agent.state

    cap_fps = tel.capture_fps if tel.capture_fps > 0.0 else tel.fps
    pipe_fps = tel.pipeline_fps
    vit_hz = tel.vit_hz

    live_face = _safe_vec(_NEUTRAL_VEC) if priv else _safe_vec(tel.emotion_vec)
    live_conf = 0.0 if priv else float(tel.confidence)
    live_attn = 0.0 if priv else float(tel.attention_score)
    last_text = _safe_vec(st.session_state.get("last_text_vec", _NEUTRAL_VEC))

    st.session_state.face_vec = live_face.tolist()
    st.session_state.vision_confidence = live_conf

    fusion_live = fuse_affect(
        live_face, last_text, vision_confidence=live_conf, privacy_mode=priv
    )
    w_vis_pct = int(round(fusion_live["w_vis"] * 100))
    w_txt_pct = 100 - w_vis_pct

    shown_fused = (
        fusion_live["fused_vec"]
        if s["turn"] == 0
        else _safe_vec(st.session_state.get("fused_vec", fusion_live["fused_vec"]))
    )
    shown_bluff = (
        0.0 if priv else float(st.session_state.get("bluff_score", 0.0))
    )

    with st.container(border=True):
        hdr_l, hdr_r = st.columns([3, 2])
        with hdr_l:
            st.markdown("#### Live Multimodal Telemetry")
            if not priv:
                st.caption(
                    f"Capture: **{cap_fps:.1f} FPS** · "
                    f"Pipeline: **{pipe_fps:.1f} FPS** · "
                    f"ViT: **{vit_hz:.2f} Hz**"
                )
        with hdr_r:
            if priv:
                st.badge("🔒 Privacy Mode (Text-Only)", color="orange")
            elif tel.face_detected and live_conf >= 0.25:
                st.badge(f"Multimodal · {cap_fps:.1f} FPS", color="green")
            else:
                st.badge(f"Text Fallback · {cap_fps:.1f} FPS", color="yellow")

            if tel.remote_mode and tel.remote_online:
                st.badge("⚡ ViT: Colab T4 GPU", color="green")
            elif tel.remote_mode and not tel.remote_online:
                st.badge("⚠️ Vision Remote Offline (Text-Only Fallback)", color="red")
            else:
                st.badge("💻 ViT: Local CPU", color="blue")

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Turn", f"{s['turn']}/{agent.MAX_TURNS}", border=True)
        k2.metric("Target ($)", f"${s['seller_price']:.0f}", border=True)
        k3.metric("BATNA ($)", f"${s['min_acceptable']:.0f}", border=True)
        k4.metric(
            "Capture FPS",
            "OFF" if priv else f"{cap_fps:.1f}",
            None if priv else f"MP {pipe_fps:.1f} · ViT {vit_hz:.1f}Hz",
            border=True,
        )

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

        g_col, r_col = st.columns([1.0, 1.0])
        with g_col:
            st.plotly_chart(
                incongruence_gauge_chart(shown_bluff),
                width="stretch",
                theme=None,
                config={"displayModeBar": False},
                key="frag_incongruence_gauge",
            )
        with r_col:
            st.plotly_chart(
                emotion_radar_chart(live_face, shown_fused, privacy_mode=priv),
                width="stretch",
                theme=None,
                config={"displayModeBar": False},
                key="frag_emotion_radar",
            )

        st.plotly_chart(
            emotion_distribution_chart(live_face, shown_fused, privacy_mode=priv),
            width="stretch",
            theme=None,
            config={"displayModeBar": False},
            key="frag_emotion_bars",
        )

        c_neg, c_stl = st.columns(2)
        c_neg.metric(
            "Negative Affect Streak",
            f"{s['negative_streak']} / {WA_NEGATIVE_N}",
            border=True,
        )
        c_stl.metric(
            "Stall · Nonsense Guardrails",
            f"{s['stall_turns']}/{WA_STALL_N} · {s['nonsense_streak']}/{WA_NONSENSE_N}",
            border=True,
        )


def _render_copilot_body() -> None:
    """Shared body for Tab 2 Co-Pilot; auto-polls at 2 Hz ONLY while capture is actively running."""
    runner: CoPilotCaptureRunner = st.session_state.copilot_runner
    copilot: MeetingCoPilot = st.session_state.copilot
    priv: bool = bool(st.session_state.privacy_mode)
    active_profile = st.session_state.agent.profile

    rgb_frame, tel = runner.latest_snapshot()
    summary = copilot.rolling_affect_summary()
    nudge = copilot.active_nudge()

    vid_col, feed_col = st.columns([1.05, 0.95])

    with vid_col:
        with st.container(border=True):
            vh_l, vh_r = st.columns([3, 2])
            with vh_l:
                st.markdown("#### Counterparty Call Preview")
            with vh_r:
                if priv:
                    st.badge("🔒 Privacy Mode (Capture Disabled)", color="orange")
                elif runner.is_running:
                    b_col = "green" if tel.confidence >= 0.25 else "yellow"
                    st.badge(
                        f"LIVE · {tel.fps:.1f} FPS · Conf {tel.confidence:.0%}",
                        color=b_col,
                    )
                else:
                    st.badge("Capture Standby", color="gray")

            if priv:
                render_status_banner(
                    "walk",
                    "🔒 Privacy Mode is active. Toggle Privacy Mode off in the top bar to enable counterparty video capture.",
                )
            elif rgb_frame is not None:
                st.image(rgb_frame, width="stretch")
            else:
                st.info(
                    "Position your **Zoom / Google Meet / Teams** window in the selected screen region "
                    "(or choose **Live Webcam (Self-Test)**) and click **Start Capture** above."
                )

            st.caption(
                f"**Active Call Stage:** `{copilot.current_topic}`"
                + (
                    f" — *\"{copilot.last_topic_note}\"*"
                    if copilot.last_topic_note
                    else ""
                )
            )

    with feed_col:
        with st.container(border=True):
            st.markdown("#### Live Tactical Co-Pilot Feed")

            n_type = str(nudge.get("nudge_type", "low_confidence"))
            n_title = str(nudge.get("title", "Standby"))
            n_advice = str(nudge.get("advice", ""))
            att_val = float(np.clip(summary.get("attention_score", 0.0), 0.0, 1.0))
            vc_val = float(np.clip(summary.get("visual_confidence", 0.0), 0.0, 1.0))
            meta_line = (
                f"Stage: {copilot.current_topic} · Dominant Mood: {summary.get('dominant_emotion', 'Neutral')} "
                f"· Focus: {att_val:.0%} · Confidence: {vc_val:.0%}"
            )
            render_nudge_card(
                level=n_type,
                title=n_title,
                advice=n_advice,
                meta=meta_line,
            )

            st.progress(
                att_val,
                text=f"Counterparty Focus / Gaze Attention: {att_val:.0%}",
            )
            st.progress(
                vc_val,
                text=f"Visual Signal Confidence: {vc_val:.0%}",
            )

            st.caption("**Rolling Affect Trends (12s Window)**")
            t_val = float(summary.get("tension", 0.0))
            h_val = float(summary.get("hesitation", 0.0))
            r_val = float(summary.get("receptivity", 0.0))
            st.progress(t_val, text=f"Tension / Frustration: {t_val:.0%}")
            st.progress(h_val, text=f"Hesitation / Skepticism: {h_val:.0%}")
            st.progress(r_val, text=f"Receptivity / Buy Signal: {r_val:.0%}")

            if st.button(
                "💬 Suggest What to Say Next",
                type="primary",
                width="stretch",
                key="copilot_suggest_btn",
            ):
                st.session_state.copilot_suggestion = (
                    st.session_state.agent.nlp.generate_live_suggestion(
                        topic=str(summary.get("topic", "General")),
                        affect_summary=summary,
                        profile=active_profile,
                        product_name=st.session_state.agent.product_name,
                    )
                )

            if st.session_state.get("copilot_suggestion"):
                render_nudge_card(
                    level="receptive_window",
                    title=f"Suggested Spoken Line ({copilot.current_topic})",
                    advice=f"“{st.session_state.copilot_suggestion}”",
                )

            if copilot.meeting_events:
                with st.expander(
                    f"Recent Meeting Moments ({len(copilot.meeting_events)})",
                    expanded=False,
                ):
                    for ev in reversed(copilot.meeting_events[-5:]):
                        st.caption(f"• **#{ev['turn']}** — {ev['event_note']}")


@st.fragment(run_every=0.5)
def render_copilot_live_fragment() -> None:
    _sync_webrtc_run_count()
    _render_copilot_body()


@st.fragment
def render_copilot_idle_fragment() -> None:
    _render_copilot_body()


# ==============================================================================
# MAIN STREAMLIT APPLICATION
# ==============================================================================
def render_app():
    st.set_page_config(
        page_title="ADAPT — Multimodal Negotiation Assistant",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_theme()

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
    _ss("copilot_coaching_recap", "")
    _ss("vision_bridge", None)
    _ss("local_cam_runner", None)
    _ss("copilot", None)
    _ss("copilot_runner", None)
    _ss("copilot_suggestion", "")
    _ss("copilot_source_mode", "Screen Region (Zoom / Meet / Teams)")
    _ss("copilot_region_preset", "Right Half of Screen")

    _, text_pipe = load_models()
    rl_model = load_rl_model()
    profiles = load_profiles()

    if st.session_state.vision_bridge is None:
        st.session_state.vision_bridge = VisionBridge(get_shared_vision_pipeline())

    if _is_local_capture_enabled() and st.session_state.local_cam_runner is None:
        st.session_state.local_cam_runner = LocalCameraStreamRunner(
            get_shared_vision_pipeline(),
            source=0,
            target_fps=24.0,
            preview_width=384,
            on_telemetry=st.session_state.vision_bridge.ingest_telemetry,
        )

    if st.session_state.copilot is None:
        st.session_state.copilot = MeetingCoPilot()

    if st.session_state.copilot_runner is None:
        st.session_state.copilot_runner = CoPilotCaptureRunner(
            get_copilot_vision_pipeline()
        )

    if st.session_state.agent is None:
        st.session_state.agent = RLNegotiationAgent(
            rl_model=rl_model,
            profile_id=st.session_state.profile_id,
        )

    # Reserve top slot so `render_header` always displays the freshest post-action state
    header_slot = st.container()

    # ------------------------------------------------------------------
    # TOP GLASS ACTION BAR: Popover Session Setup & Quick Privacy Toggle
    # ------------------------------------------------------------------
    ctrl_l, ctrl_m, ctrl_r = st.columns([1.35, 1.55, 2.1])
    with ctrl_l:
        with st.popover("⚙️ Session Setup", width="stretch"):
            st.markdown("##### Domain Profile & Deal Parameters")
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
                1,
                int(
                    round(
                        def_lp * float(active_prof.get("batna_floor_ratio", 0.60))
                    )
                ),
            )
            def_pn = active_prof.get("default_product", "Wireless Headphones")

            setup_tab_m, setup_tab_u = st.tabs(["Manual Setup", "Product URL"])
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
                    "Start / Reset Session",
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
                if st.button("Fetch URL & Start", width="stretch"):
                    with st.spinner("Scraping product metadata…"):
                        info = scrape_product_url(url_in)
                    if info.get("error"):
                        st.warning(f"Scrape fallback: {info['error']}")
                    pname = info.get("title") or def_pn
                    ulp = (
                        float(lp_ov)
                        if lp_ov > 0
                        else (
                            float(info["price"])
                            if info.get("price")
                            else float(def_lp)
                        )
                    )
                    uma = round(
                        ulp * float(active_prof.get("batna_floor_ratio", 0.68)), 2
                    )
                    _start_session(ulp, uma, pname, selected_pid, product_info=info)
                    st.rerun()

    with ctrl_m:
        privacy_toggled = st.toggle(
            "🔒 Privacy Mode (Text-Only)",
            value=bool(st.session_state.privacy_mode),
            key="privacy_toggle",
            help="Immediately disables camera perception and switches affect fusion to 100% text-only.",
        )
        st.session_state.privacy_mode = privacy_toggled
        st.session_state.vision_bridge.set_privacy_mode(privacy_toggled)
        st.session_state.copilot_runner.set_privacy_mode(privacy_toggled)
        if st.session_state.local_cam_runner is not None:
            st.session_state.local_cam_runner.set_privacy_mode(privacy_toggled)

    # Auto-initialize default session on first load or unstarted profile switch
    if not st.session_state.started or (
        profile_changed and st.session_state.agent.state.get("turn", 0) == 0
    ):
        _start_session(lp, ma, pn, selected_pid)

    with ctrl_r:
        cur_state = st.session_state.agent.state
        st.caption(
            f"**Target:** `${cur_state['seller_price']:,.0f}` · "
            f"**BATNA Floor:** `${cur_state['min_acceptable']:,.0f}` · "
            f"**Concessions:** `{cur_state['total_concessions_made']}`"
        )

    # ------------------------------------------------------------------
    # PROCESS PENDING CHAT TURN
    # ------------------------------------------------------------------
    _pending = st.session_state.get("pending_input")
    if _pending and st.session_state.get("started"):
        with st.spinner("Evaluating affect fusion & PPO strategy…"):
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
        st.session_state.coaching_recap = ""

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

    s = st.session_state.agent.state
    active_profile = st.session_state.agent.profile

    with header_slot:
        render_header(
            active_mode=active_profile.get("label", "Marketplace Bargaining"),
            privacy_mode=bool(st.session_state.privacy_mode),
            deal_name=st.session_state.agent.product_name,
            target_price=s["seller_price"],
        )

    # ------------------------------------------------------------------
    # FLOATING PILL THREE-TAB WORKSPACE
    # ------------------------------------------------------------------
    tab_live, tab_copilot, tab_coach = st.tabs(
        [
            "Live Negotiation Assistant",
            "Live Call Co-Pilot",
            "Post-Session Coaching & Timeline",
        ]
    )

    # ==================================================================
    # TAB 1: LIVE NEGOTIATION ASSISTANT
    # ==================================================================
    with tab_live:
        col_left, col_right = st.columns([1.05, 0.95])

        with col_left:
            # 1) Webcam Perception Card
            with st.container(border=True):
                cam_h1, cam_h2 = st.columns([3, 2])
                with cam_h1:
                    st.markdown("#### Perception Feed")
                with cam_h2:
                    if st.session_state.privacy_mode:
                        st.badge("🔒 Privacy Mode (Text-Only)", color="orange")
                    elif _is_local_capture_enabled():
                        st.badge("Direct OpenCV (LOCAL_CAPTURE=1)", color="green")
                    else:
                        st.badge("FaceLandmarker + ViT", color="blue")

                if st.session_state.privacy_mode:
                    st.caption(
                        "Camera perception is disabled. Affect fusion is running strictly on "
                        "**100% Text Semantics** (`w_vis = 0%`, `incongruence = 0%`)."
                    )
                elif _is_local_capture_enabled() and _is_live_webrtc_runtime():
                    local_runner: LocalCameraStreamRunner = (
                        st.session_state.local_cam_runner
                    )
                    lc_c1, lc_c2 = st.columns([1, 1])
                    if not local_runner.is_running:
                        if lc_c1.button(
                            "Start Local Camera",
                            type="primary",
                            width="stretch",
                            key="local_cam_start_btn",
                        ):
                            local_runner.start()
                            st.rerun()
                    else:
                        if lc_c1.button(
                            "Stop Local Camera",
                            width="stretch",
                            key="local_cam_stop_btn",
                        ):
                            local_runner.stop()
                            st.rerun()
                    render_local_capture_preview_fragment()
                elif _is_live_webrtc_runtime():
                    webrtc_streamer(
                        key="adapt_webrtc_cam",
                        queued_video_frames_callback=make_queued_video_frames_callback(
                            st.session_state.vision_bridge
                        ),
                        rtc_configuration=RTC_CONFIGURATION,
                        media_stream_constraints={
                            "video": {
                                "width": {"ideal": 480},
                                "height": {"ideal": 360},
                                "frameRate": {"ideal": 24},
                            },
                            "audio": False,
                        },
                        async_processing=True,
                    )
                else:
                    st.caption("Camera stream inactive in headless test runner.")

            # 2) Live Negotiation Chat Card
            with st.container(border=True):
                st.markdown("#### Negotiation Dialogue")
                chat_box = st.container(height=360)
                with chat_box:
                    for msg in st.session_state.messages:
                        with st.chat_message(msg["role"]):
                            st.markdown(msg["content"])

                            if msg["role"] == "assistant":
                                mod_label = (
                                    "Text-Only"
                                    if msg.get("modality") == "text_only_fallback"
                                    else "Multimodal"
                                )
                                action_tag = msg.get("action", "stay_firm")
                                spike_tag = (
                                    " · Frustration De-escalation"
                                    if msg.get("frustration_spike")
                                    else ""
                                )
                                bluff_tag = (
                                    " · Bluff Call"
                                    if msg.get("is_bluff")
                                    else ""
                                )

                                with st.expander(
                                    f"Why this move? — `{action_tag}` ({mod_label}{spike_tag}{bluff_tag})",
                                    expanded=False,
                                ):
                                    if msg.get("rationale"):
                                        st.caption(
                                            f"**Decision Rationale:** {msg['rationale']}"
                                        )
                                    if msg.get("event_note"):
                                        st.caption(
                                            f"**Event Alignment:** {msg['event_note']}"
                                        )
                                    if msg.get("coaching_hint"):
                                        st.caption(
                                            f"**Tactical Hint:** {msg['coaching_hint']}"
                                        )

                                if msg.get("deal_made"):
                                    agreed_val = (
                                        msg["agreed_price"]
                                        if msg.get("agreed_price") is not None
                                        else s["seller_price"]
                                    )
                                    render_status_banner(
                                        "deal",
                                        f"Deal Agreed at ${agreed_val:,.2f}",
                                    )
                                if msg.get("walkaway") and msg.get("reason"):
                                    render_status_banner(
                                        "walk",
                                        f"Walk-away triggered: {msg['reason']}",
                                    )

                if s.get("negotiation_over"):
                    if s.get("deal_made"):
                        render_status_banner(
                            "deal",
                            "Session complete — Deal closed! Open Post-Session Coaching & Timeline for your Scorecard & Recap.",
                        )
                    else:
                        render_status_banner(
                            "walk",
                            "Session concluded — Assistant walked away to protect BATNA. Open Post-Session Coaching & Timeline for your Recap.",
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
    # TAB 2: LIVE CALL & MEETING CO-PILOT
    # ==================================================================
    with tab_copilot:
        copilot: MeetingCoPilot = st.session_state.copilot
        runner: CoPilotCaptureRunner = st.session_state.copilot_runner

        with st.container(border=True):
            c_src, c_reg, c_btn, c_rst = st.columns([1.4, 1.3, 0.9, 0.7])
            with c_src:
                src_mode = st.selectbox(
                    "Capture Source",
                    options=[
                        "Screen Region (Zoom / Meet / Teams)",
                        "Live Webcam (Self-Test)",
                    ],
                    key="copilot_source_select",
                )
            with c_reg:
                region_preset = st.selectbox(
                    "Screen Region Preset",
                    options=list(SCREEN_REGION_PRESETS),
                    index=list(SCREEN_REGION_PRESETS).index(
                        st.session_state.copilot_region_preset
                    ),
                    disabled=(src_mode != "Screen Region (Zoom / Meet / Teams)"),
                    key="copilot_preset_select",
                )
                st.session_state.copilot_region_preset = region_preset

            custom_coords = None
            if (
                src_mode == "Screen Region (Zoom / Meet / Teams)"
                and region_preset == "Custom Coordinates"
            ):
                cc1, cc2, cc3, cc4 = st.columns(4)
                custom_coords = {
                    "left": int(
                        cc1.number_input("Left (px)", value=0, min_value=0, key="cp_left")
                    ),
                    "top": int(
                        cc2.number_input("Top (px)", value=0, min_value=0, key="cp_top")
                    ),
                    "width": int(
                        cc3.number_input("Width (px)", value=640, min_value=64, key="cp_w")
                    ),
                    "height": int(
                        cc4.number_input("Height (px)", value=480, min_value=64, key="cp_h")
                    ),
                }

            with c_btn:
                st.write("")
                if runner.is_running:
                    if st.button(
                        "Stop Capture",
                        width="stretch",
                        key="copilot_stop_btn",
                    ):
                        runner.stop()
                        st.rerun()
                else:
                    if st.button(
                        "Start Capture",
                        type="primary",
                        width="stretch",
                        disabled=bool(st.session_state.privacy_mode),
                        key="copilot_start_btn",
                    ):
                        if src_mode == "Screen Region (Zoom / Meet / Teams)":
                            cap_src = ScreenCaptureSource(
                                preset=region_preset,
                                custom_region=custom_coords,
                            )
                        else:
                            cap_src = VideoFileOrCamSource(source=0)

                        def _ingest_telemetry(t: VisionTelemetry, cp=copilot):
                            cp.update(
                                affect_vec=t.emotion_vec,
                                attention_score=t.attention_score,
                                visual_confidence=t.confidence,
                            )

                        runner.start(source=cap_src, on_telemetry=_ingest_telemetry)
                        st.rerun()

            with c_rst:
                st.write("")
                if st.button("Reset Log", width="stretch", key="copilot_reset_btn"):
                    copilot.reset()
                    st.session_state.copilot_suggestion = ""
                    st.rerun()

        with st.container(border=True):
            st.markdown("#### Anchor Meeting Moments")
            moment_note = st.text_input(
                "Optional context note or price figure",
                value="",
                placeholder="e.g., Quoted $1,200 annual tier / Buyer asked about Q3 rollout…",
                key="copilot_moment_note",
            )
            mb1, mb2, mb3, mb4 = st.columns(4)
            if mb1.button("💰 Pitched Price", width="stretch", key="moment_price_btn"):
                copilot.log_topic_marker("Price Pitched", note=moment_note)
                st.session_state.copilot_suggestion = ""
            if mb2.button("📋 Explained Terms", width="stretch", key="moment_terms_btn"):
                copilot.log_topic_marker("Terms/Timeline", note=moment_note)
                st.session_state.copilot_suggestion = ""
            if mb3.button("🚧 Objection Raised", width="stretch", key="moment_obj_btn"):
                copilot.log_topic_marker("Objection", note=moment_note)
                st.session_state.copilot_suggestion = ""
            if mb4.button("🤝 Asking to Close", width="stretch", key="moment_close_btn"):
                copilot.log_topic_marker("Closing", note=moment_note)
                st.session_state.copilot_suggestion = ""

        if runner.is_running:
            render_copilot_live_fragment()
        else:
            render_copilot_idle_fragment()

    # ==================================================================
    # TAB 3: POST-SESSION COACHING & TIMELINE
    # ==================================================================
    with tab_coach:
        with st.container(border=True):
            top_sel_l, top_sel_r = st.columns([2, 2])
            with top_sel_l:
                st.markdown("#### Session Scorecard & Performance")
            with top_sel_r:
                session_view = st.segmented_control(
                    "Select Session to Review",
                    options=[
                        "Practice Session (Tab 1)",
                        "Live Call Co-Pilot (Tab 2)",
                    ],
                    default="Practice Session (Tab 1)",
                    key="coaching_session_selector",
                )

            is_copilot_view = session_view == "Live Call Co-Pilot (Tab 2)"
            target_state = (
                st.session_state.copilot.to_coaching_state(
                    listing_price=s["listing_price"],
                    min_acceptable=s["min_acceptable"],
                )
                if is_copilot_view
                else s
            )
            recap_state_key = (
                "copilot_coaching_recap" if is_copilot_view else "coaching_recap"
            )
            scorecard = compute_session_scorecard(target_state)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric(
                "Session Status",
                scorecard["deal_status"],
                f"{scorecard['turns']} event/turn(s)",
                border=True,
            )
            m2.metric(
                "Final / Latest vs Target",
                f"${scorecard['final_price']:.2f}",
                (
                    f"Target ${scorecard['listing_price']:.0f} · "
                    f"BATNA ${scorecard['min_acceptable']:.0f}"
                ),
                border=True,
            )
            m3.metric(
                "Price / Term Moves",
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
                    else f"{scorecard['frustration_spikes']} spike(s) · {scorecard['bluff_alerts']} bluff(s)"
                ),
                border=True,
            )

        with st.container(border=True):
            st.markdown("#### Offer Trajectory & Affect Event Timeline")
            st.caption(
                "Tracks Target & Mentioned Prices ($) against Negative & Positive Affect (%), "
                "highlighting frustration spikes and incongruence/bluff alerts."
            )
            st.plotly_chart(
                coaching_timeline_chart(target_state),
                width="stretch",
                theme=None,
                config={"displayModeBar": False},
                key="coaching_dual_axis_timeline",
            )

            events = target_state.get("timeline_events") or []
            if events:
                with st.expander(
                    f"Event & Affect Log ({len(events)} entries)",
                    expanded=False,
                ):
                    for ev in events:
                        icon = "⚡" if ev.get("frustration_spike") else "•"
                        st.markdown(
                            f"{icon} **#{ev.get('turn')}** "
                            f"(`{ev.get('trigger_action') or 'opening'}`) — "
                            f"{ev.get('event_note')}"
                        )

        with st.container(border=True):
            recap_hdr_l, recap_hdr_r = st.columns([3, 1])
            with recap_hdr_l:
                st.markdown("#### AI Negotiation Coaching Recap")
                st.caption(
                    "Synthesizes 3 actionable takeaways from your price discipline, emotional pacing, and BATNA retention."
                )
            with recap_hdr_r:
                gen_clicked = st.button(
                    "Generate AI Coaching Recap",
                    type="primary",
                    width="stretch",
                    key="generate_recap_btn",
                )

            if gen_clicked:
                with st.spinner("Synthesizing 3 actionable coaching takeaways…"):
                    st.session_state[recap_state_key] = (
                        st.session_state.agent.nlp.generate_coaching_recap(
                            state=target_state,
                            profile=active_profile,
                            product_name=st.session_state.agent.product_name,
                        )
                    )

            if st.session_state.get(recap_state_key):
                st.markdown(st.session_state[recap_state_key])
            else:
                st.caption(
                    "Click **Generate AI Coaching Recap** above after one or more turns or meeting moments "
                    "to receive 3 tailored takeaways."
                )

    # ------------------------------------------------------------------
    # BOTTOM GLASS FEATURE STRIP
    # ------------------------------------------------------------------
    snap_footer = st.session_state.vision_bridge.snapshot()
    cp_rgb, cp_tel = st.session_state.copilot_runner.latest_snapshot()
    active_fps = (
        cp_tel.fps
        if st.session_state.copilot_runner.is_running
        else snap_footer.fps
    )
    active_conf = (
        cp_tel.confidence
        if st.session_state.copilot_runner.is_running
        else snap_footer.confidence
    )
    footer_mod = (
        "text_only_fallback"
        if st.session_state.privacy_mode
        else "multimodal"
    )
    render_feature_strip(
        fps=active_fps,
        confidence=active_conf,
        modality=footer_mod,
        profile=active_profile.get("label", "Marketplace Bargaining"),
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
