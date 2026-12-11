"""
app.py
------
ADAPT Dashboard — Thin Streamlit UI
Business logic, NLG, scraper, and RL strategy live in `core/`.
"""

import logging
import os
import queue
import threading
import time
import warnings

import av
import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from PIL import Image
from stable_baselines3 import PPO
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, webrtc_streamer
from transformers import pipeline as hf_pipeline

from core import (
    ACTION_NAMES,
    ANALYSIS_H,
    ANALYSIS_W,
    DEFAULT_PROFILE_ID,
    EMOTION_COLORS,
    EMOTION_EPS,
    EMOTION_NAMES,
    IDX_ANG,
    IDX_DIS,
    IDX_HAP,
    IDX_NEU,
    RLNegotiationAgent,
    SKIP_FRAMES,
    WA_NEGATIVE_N,
    WA_NONSENSE_N,
    WA_PATIENCE_START,
    WA_STALL_N,
    _NEUTRAL_VEC,
    classify_intent,
    extract_price,
    get_profile,
    load_profiles,
    scrape_product_url,
)

warnings.filterwarnings("ignore")
load_dotenv()
logger = logging.getLogger(__name__)


# ==============================================================================
# PRETRAINED MODEL LOADING
# ==============================================================================
@st.cache_resource
def load_models():
    logger.info("[ADAPT] Loading Pretrained Vision Model...")
    try:
        vision_pipe = hf_pipeline(
            "image-classification",
            model="trpakov/vit-face-expression",
            top_k=7,
            device=-1,
            local_files_only=True,
        )
    except Exception as exc:
        logger.info("Local vision cache miss (%s); loading from hub...", exc)
        vision_pipe = hf_pipeline(
            "image-classification",
            model="trpakov/vit-face-expression",
            top_k=7,
            device=-1,
        )

    logger.info("[ADAPT] Loading Pretrained Text Model...")
    try:
        text_pipe = hf_pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=7,
            device=-1,
            local_files_only=True,
        )
    except Exception as exc:
        logger.info("Local text cache miss (%s); loading from hub...", exc)
        text_pipe = hf_pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=7,
            device=-1,
        )

    return vision_pipe, text_pipe


@st.cache_resource
def load_rl_model():
    if os.path.exists("phase2_brain.zip"):
        return PPO.load("phase2_brain.zip")
    return None


# ==============================================================================
# PERCEPTION HELPERS (Stage 1 inline; moves to perception/ in Stage 2)
# ==============================================================================
def _safe_vec(v) -> np.ndarray:
    arr = np.nan_to_num(np.array(v, dtype="float32"), nan=EMOTION_EPS)
    arr = np.maximum(arr, EMOTION_EPS)
    total = arr.sum()
    return arr / total if total > 0 else np.array(_NEUTRAL_VEC, dtype="float32")


def face_emotion_from_frame(bgr: np.ndarray, vision_pipe) -> np.ndarray:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    results = vision_pipe(pil_img)
    vec = np.full(7, EMOTION_EPS, dtype="float32")
    mapping = {
        "anger": 0,
        "angry": 0,
        "disgust": 1,
        "fear": 2,
        "joy": 3,
        "happy": 3,
        "neutral": 4,
        "sadness": 5,
        "sad": 5,
        "surprise": 6,
    }
    for r in results:
        label = r["label"].lower()
        if label in mapping:
            vec[mapping[label]] = float(r["score"])
    return _safe_vec(vec)


def text_emotion_from_message(text: str, text_pipe) -> np.ndarray:
    if not text:
        return _safe_vec(_NEUTRAL_VEC)
    results = text_pipe(text[:512])[0]
    vec = np.full(7, EMOTION_EPS, dtype="float32")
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


def compute_bluff_score(face_vec: np.ndarray, text_vec: np.ndarray) -> float:
    face_calm = float(face_vec[IDX_HAP] + face_vec[IDX_NEU])
    text_hostile = float(text_vec[IDX_ANG] + text_vec[IDX_DIS])
    score = max(0.0, (text_hostile * 1.4) - float(face_vec[IDX_ANG]) + (face_calm * 0.4))
    return float(np.clip(score, 0.0, 1.0))


# ==============================================================================
# WEBRTC CAMERA
# ==============================================================================
RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)


class EmotionAnalyzer(VideoProcessorBase):
    def __init__(self):
        super().__init__()
        self.lock = threading.Lock()
        self.latest_emotions = _safe_vec(_NEUTRAL_VEC)
        self.dominant_emotion = "Neutral"
        self.raw_frame = None
        self._frame_q = queue.Queue(maxsize=1)
        self._frame_count = 0
        self._stop = threading.Event()
        self._vm, _ = load_models()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self):
        while not self._stop.is_set():
            try:
                bgr = self._frame_q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                vec = face_emotion_from_frame(bgr, self._vm)
                dom = EMOTION_NAMES[int(np.argmax(vec))]
                with self.lock:
                    self.latest_emotions = vec
                    self.dominant_emotion = dom
                    self.raw_frame = bgr.copy()
            except Exception as exc:
                logger.debug("Vision inference skipped frame: %s", exc)

            time.sleep(0.25)

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)

        self._frame_count += 1
        if self._frame_count % SKIP_FRAMES == 0:
            small = cv2.resize(img, (ANALYSIS_W, ANALYSIS_H), interpolation=cv2.INTER_AREA)
            if not self._frame_q.empty():
                try:
                    self._frame_q.get_nowait()
                except queue.Empty:
                    logger.debug("Frame queue already drained.")
            try:
                self._frame_q.put_nowait(small)
            except queue.Full:
                logger.debug("Frame queue full; dropping frame.")

        with self.lock:
            dom = self.dominant_emotion

        c_map = {
            "Happy": (0, 200, 0),
            "Angry": (0, 0, 220),
            "Disgust": (128, 0, 128),
            "Fear": (0, 128, 220),
            "Sad": (200, 100, 0),
            "Surprise": (0, 180, 220),
            "Neutral": (180, 180, 180),
        }
        cv2.putText(
            img,
            f"LIVE: {dom.upper()}",
            (18, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            c_map.get(dom, (255, 255, 255)),
            2,
        )
        return av.VideoFrame.from_ndarray(img, format="bgr24")

    def stop(self):
        self._stop.set()


# ==============================================================================
# UI CHARTS
# ==============================================================================
def radar_chart(vec, title="", color="#c9a05c"):
    v = _safe_vec(vec).tolist()
    vals = v + [v[0]]
    names = EMOTION_NAMES + [EMOTION_NAMES[0]]
    fig = go.Figure(
        go.Scatterpolar(
            r=vals,
            theta=names,
            fill="toself",
            fillcolor="rgba(201,160,92,0.10)",
            line=dict(color=color, width=2.5),
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(color="#a89880", size=10)),
        polar=dict(
            bgcolor="rgba(20,17,14,0.7)",
            radialaxis=dict(
                visible=True,
                range=[0, 1],
                tickvals=[0.25, 0.5, 0.75],
                ticktext=["25", "50", "75"],
                tickfont=dict(color="#555", size=7),
            ),
            angularaxis=dict(tickfont=dict(color="#c9a05c", size=10)),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        margin=dict(l=45, r=45, t=30, b=25),
        height=255,
    )
    return fig


def bar_chart_7(face_vec, fused_vec):
    fp = [round(v * 100, 1) for v in _safe_vec(face_vec)]
    mp = [round(v * 100, 1) for v in _safe_vec(fused_vec)]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Face",
            x=EMOTION_NAMES,
            y=fp,
            marker_color=EMOTION_COLORS,
            text=[f"{p:.1f}%" for p in fp],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Fused",
            x=EMOTION_NAMES,
            y=mp,
            marker_color=["rgba(255,255,255,0.2)"] * 7,
            marker_line=dict(color=EMOTION_COLORS, width=2),
            text=[f"{p:.1f}%" for p in mp],
            textposition="outside",
        )
    )
    fig.update_layout(
        barmode="group",
        xaxis=dict(showgrid=False),
        yaxis=dict(range=[0, 115], showticklabels=False, showgrid=False),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(font=dict(color="#a89880", size=9), bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=5, r=5, t=5, b=5),
        height=220,
    )
    return fig


def bluff_gauge(score):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(score * 100, 1),
            number=dict(suffix="%", font=dict(color="#c9a05c", size=22)),
            gauge=dict(
                axis=dict(range=[0, 100]),
                bar=dict(color="#c9a05c"),
                steps=[
                    dict(range=[0, 40], color="rgba(60,200,60,0.12)"),
                    dict(range=[40, 65], color="rgba(255,165,0,0.12)"),
                    dict(range=[65, 100], color="rgba(200,50,50,0.18)"),
                ],
                threshold=dict(line=dict(color="#d4574a", width=2), value=65),
            ),
            title=dict(text="🎭 Bluff Score", font=dict(color="#a89880", size=10)),
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=30, b=10),
        height=175,
    )
    return fig


# ==============================================================================
# MAIN STREAMLIT APP
# ==============================================================================
def _ss(k, v):
    if k not in st.session_state:
        st.session_state[k] = v


def render_app():
    st.set_page_config(
        page_title="ADAPT Pretrained",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(
        """<style>
        .stApp{background:#0f0c0a!important;color:#e8dcc8;font-family:monospace}
        .wa-box{background:#1e0808;border:1px solid #d4574a;border-radius:6px;padding:8px 12px;margin-top:5px;font-size:13px;color:#d4574a}
        .bluff-box{background:#1a1400;border:1px solid #c9a05c;border-radius:6px;padding:6px 11px;margin-top:3px;font-size:12px;color:#c9a05c}
        .pat-bar{height:5px;border-radius:3px;background:#222;margin:3px 0 10px}
        .pat-fill{height:100%;transition:width .4s}
        </style>""",
        unsafe_allow_html=True,
    )

    _ss("agent", None)
    _ss("messages", [])
    _ss("started", False)
    _ss("face_vec", _NEUTRAL_VEC)
    _ss("fused_vec", _NEUTRAL_VEC)
    _ss("bluff_score", 0.0)
    _ss("last_debug", {})
    _ss("product_info", {})
    _ss("pending_input", None)
    _ss("profile_id", DEFAULT_PROFILE_ID)

    _, text_pipe = load_models()
    rl_model = load_rl_model()
    profiles = load_profiles()

    if st.session_state.agent is None:
        st.session_state.agent = RLNegotiationAgent(
            rl_model=rl_model,
            profile_id=st.session_state.profile_id,
        )

    _pending = st.session_state.get("pending_input")
    if _pending and st.session_state.get("started"):
        with st.spinner("🧠 ADAPT evaluating multimodal signals & RL policy..."):
            _text = _pending["text"]
            _face = np.array(_pending["face_vec"], dtype="float32")
            _text_vec = text_emotion_from_message(_text, text_pipe)
            _fused = _safe_vec((_face * 0.6) + (_text_vec * 0.4))
            _bluff = compute_bluff_score(_face, _text_vec)
            _result = st.session_state.agent.process_message(_text, _face, _fused, _bluff)

        st.session_state.fused_vec = _fused.tolist()
        st.session_state.bluff_score = _bluff
        st.session_state.last_debug = _result
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": _result["response"],
                "action": _result["action_name"],
                "walkaway": _result.get("walkaway", False),
                "deal_made": _result.get("deal_made", False),
                "agreed_price": _result.get("agreed_price"),
                "reason": _result.get("reason"),
                "is_bluff": _result.get("is_bluff", False),
            }
        )
        st.session_state.pending_input = None

    st.title("🧠 ADAPT — Multimodal Negotiation Assistant")
    st.markdown(
        "**Active Stack:** `trpakov/vit-face-expression` (Vision) • "
        "`distilroberta-base` (Text) • `google-genai / Gemini 2.5 Flash` (NLG) • "
        "`phase2_brain.zip` (PPO RL)"
    )

    with st.expander("⚙️ Setup & Domain Profile", expanded=not st.session_state.started):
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
            format_func=lambda pid: profiles[pid].get("label", pid),
        )
        st.session_state.profile_id = selected_pid
        active_prof = get_profile(selected_pid)
        st.caption(
            f"**Role:** {active_prof.get('role_framing', '')}  \n"
            f"**Tone Policy:** {active_prof.get('tone_policy', '')}"
        )

        def_lp = int(active_prof.get("default_listing_price", 200))
        def_ma = max(1, int(round(def_lp * float(active_prof.get("batna_floor_ratio", 0.60)))))
        def_pn = active_prof.get("default_product", "Wireless Headphones")

        tab_m, tab_u = st.tabs(["📝 Manual", "🔗 Product URL"])
        with tab_m:
            c1, c2, c3 = st.columns(3)
            lp = c1.number_input(
                "Listing Price ($)",
                value=def_lp,
                min_value=1,
                key=f"lp_{selected_pid}",
            )
            ma = c2.number_input(
                "Min Acceptable / BATNA ($)",
                value=def_ma,
                min_value=1,
                key=f"ma_{selected_pid}",
            )
            pn = c3.text_input(
                "Product / Deal Name",
                value=def_pn,
                key=f"pn_{selected_pid}",
            )
            if st.button("🚀 Start Negotiation"):
                st.session_state.agent.reset(lp, ma, pn, profile_id=selected_pid)
                st.session_state.messages = [
                    {
                        "role": "assistant",
                        "content": f"Welcome! {pn} is listed at ${lp:.0f}. What's your offer?",
                        "action": "neutral",
                        "walkaway": False,
                        "deal_made": False,
                        "agreed_price": None,
                        "reason": None,
                        "is_bluff": False,
                    }
                ]
                for k, v in [
                    ("started", True),
                    ("face_vec", _NEUTRAL_VEC),
                    ("fused_vec", _NEUTRAL_VEC),
                    ("bluff_score", 0.0),
                    ("last_debug", {}),
                    ("product_info", {}),
                ]:
                    st.session_state[k] = v
                st.rerun()

        with tab_u:
            url_in = st.text_input("Product URL", "", placeholder="https://…")
            lp_ov = st.number_input("Override Price ($, 0=auto)", value=0, min_value=0)
            if st.button("🌐 Fetch & Start"):
                with st.spinner("Scraping…"):
                    info = scrape_product_url(url_in)
                pname = info.get("title") or def_pn
                ulp = (
                    float(lp_ov)
                    if lp_ov > 0
                    else (float(info["price"]) if info.get("price") else float(def_lp))
                )
                uma = round(ulp * float(active_prof.get("batna_floor_ratio", 0.68)), 2)
                st.session_state.product_info = info
                st.session_state.agent.reset(
                    ulp,
                    uma,
                    pname,
                    product_info=info,
                    profile_id=selected_pid,
                )
                st.session_state.messages = [
                    {
                        "role": "assistant",
                        "content": (
                            f"Welcome! {pname} at ${ulp:.0f}. "
                            f"{info.get('description', '')[:60]} What's your offer?"
                        ),
                        "action": "neutral",
                        "walkaway": False,
                        "deal_made": False,
                        "agreed_price": None,
                        "reason": None,
                        "is_bluff": False,
                    }
                ]
                for k, v in [
                    ("started", True),
                    ("face_vec", _NEUTRAL_VEC),
                    ("fused_vec", _NEUTRAL_VEC),
                    ("bluff_score", 0.0),
                    ("last_debug", {}),
                    ("pending_input", None),
                ]:
                    st.session_state[k] = v
                st.rerun()

    # Bind agent state BEFORE rendering col_chat and col_brain (fixes NameError on s["seller_price"])
    s = st.session_state.agent.state
    col_chat, col_brain = st.columns([1, 1])

    with col_chat:
        st.subheader("💬 Chat")
        ctx_cam = webrtc_streamer(
            key="cam",
            video_processor_factory=EmotionAnalyzer,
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
        live_face = _NEUTRAL_VEC
        if ctx_cam and ctx_cam.video_processor:
            with ctx_cam.video_processor.lock:
                live_face = list(ctx_cam.video_processor.latest_emotions)
            st.session_state.face_vec = live_face

        for msg in st.session_state.messages:
            pref = "**You:**" if msg["role"] == "user" else "**ADAPT:**"
            atag = (
                f" `{msg.get('action', '')}`"
                if msg["role"] == "assistant" and msg.get("action")
                else ""
            )
            st.markdown(f"{pref} {msg['content']}{atag}")
            if msg.get("deal_made"):
                agreed_val = (
                    msg["agreed_price"]
                    if msg.get("agreed_price") is not None
                    else s["seller_price"]
                )
                st.markdown(
                    '<div style="background:#081e08;border:1px solid #2ecc71;border-radius:6px;'
                    f'padding:8px 12px;margin-top:5px;font-size:13px;color:#2ecc71;">'
                    f"🎉 Deal Agreed! Price: ${agreed_val:.2f}</div>",
                    unsafe_allow_html=True,
                )
            if msg.get("walkaway") and msg.get("reason"):
                st.markdown(
                    f'<div class="wa-box">⚠️ Walk-away: {msg["reason"]}</div>',
                    unsafe_allow_html=True,
                )
            if msg.get("is_bluff"):
                st.markdown(
                    '<div class="bluff-box">🎭 Bluff detected</div>',
                    unsafe_allow_html=True,
                )

        if s.get("negotiation_over"):
            if s.get("deal_made"):
                st.success("🎉 Negotiation successfully completed — Deal Closed!")
            else:
                st.error("⚠️ Negotiation concluded — Seller has walked away.")
        else:
            user_input = st.chat_input("Make your offer or ask a question…")
            if user_input and st.session_state.started:
                st.session_state.messages.append(
                    {
                        "role": "user",
                        "content": user_input,
                        "action": None,
                        "walkaway": False,
                        "deal_made": False,
                        "agreed_price": None,
                        "reason": None,
                        "is_bluff": False,
                    }
                )
                st.session_state.pending_input = {
                    "text": user_input,
                    "face_vec": list(live_face),
                }
                st.rerun()
            elif user_input:
                st.warning("Start a negotiation first.")

    with col_brain:
        st.subheader("🧠 XAI Brain")
        active_profile = st.session_state.agent.profile
        pat = s["patience"]
        pct = max(0, int(s["patience"] / WA_PATIENCE_START * 100))
        bc = "#c9a05c" if pct > 50 else "#e67e22" if pct > 25 else "#d4574a"
        st.caption(f"**Profile:** `{active_profile.get('label', s.get('profile_id'))}`")
        st.markdown(
            f"**Turn:** {s['turn']} | **Target:** ${s['seller_price']:.2f} | "
            f"**BATNA:** ${s['min_acceptable']:.2f} | **Patience:** {pat}/{WA_PATIENCE_START}"
        )
        st.markdown(
            f'<div class="pat-bar"><div class="pat-fill" style="width:{pct}%;background:{bc}"></div></div>',
            unsafe_allow_html=True,
        )
        ca, cb, cc = st.columns(3)
        ca.metric("Nonsense", s["nonsense_streak"], f"/{WA_NONSENSE_N}", delta_color="inverse")
        cb.metric("Negative", s["negative_streak"], f"/{WA_NEGATIVE_N}", delta_color="inverse")
        cc.metric("Stall", s["stall_turns"], f"/{WA_STALL_N}", delta_color="inverse")
        st.plotly_chart(
            bluff_gauge(st.session_state.bluff_score),
            use_container_width=True,
            config={"displayModeBar": False},
        )
        r1, r2 = st.columns(2)
        with r1:
            st.plotly_chart(
                radar_chart(st.session_state.face_vec, "📸 Face", "#5bc0de"),
                use_container_width=True,
                config={"displayModeBar": False},
            )
        with r2:
            st.plotly_chart(
                radar_chart(st.session_state.fused_vec, "🔀 Fused", "#c9a05c"),
                use_container_width=True,
                config={"displayModeBar": False},
            )
        st.markdown("#### 📊 7 Emotions")
        st.plotly_chart(
            bar_chart_7(st.session_state.face_vec, st.session_state.fused_vec),
            use_container_width=True,
            config={"displayModeBar": False},
        )
        if dbg := st.session_state.last_debug:
            st.divider()
            st.markdown("#### 🔍 Last Decision")
            st.markdown(
                f"Action: `{dbg.get('action_name', '—')}` | "
                f"Bluff: `{dbg.get('is_bluff', False)}` | "
                f"Walk: `{dbg.get('walkaway', False)}`"
            )
            if dbg.get("decision_rationale"):
                st.info(f"**Why:** {dbg['decision_rationale']}")
            if dbg.get("coaching_hint"):
                st.caption(f"💡 **Coaching Hint:** {dbg['coaching_hint']}")
            if dbg.get("reason"):
                st.error(dbg["reason"])


def _is_streamlit_runtime() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


if __name__ == "__main__" or _is_streamlit_runtime():
    render_app()
