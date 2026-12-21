"""
ui/theme.py
-----------
Frosted-Glass Navy (#14213D) / Cream (#F4EDE0) / Coral (#FF6B5B) design system
for the ADAPT Multimodal Negotiation & Coaching Assistant.
Keeps all CSS, reusable glassmorphic HTML components, and Plotly theme tokens
cleanly separated from `app.py`.
"""

import functools
import html
import os
import re
from typing import Any, Dict, Optional

import plotly.graph_objects as go
import streamlit as st

from core.constants import LITE_UI

# ==============================================================================
# COLOR & DESIGN TOKENS
# ==============================================================================
COLORS: Dict[str, str] = {
    "navy_deep": "#0E182E",
    "navy": "#14213D",
    "navy_elevated": "#1B2B4B",
    "navy_glass": "rgba(20, 33, 61, 0.62)",
    "cream": "#F4EDE0",
    "cream_muted": "rgba(244, 237, 224, 0.72)",
    "cream_subtle": "rgba(244, 237, 224, 0.48)",
    "cream_border": "rgba(244, 237, 224, 0.14)",
    "cream_grid": "rgba(244, 237, 224, 0.08)",
    "coral": "#FF6B5B",
    "coral_bright": "#FF8274",
    "coral_fill": "rgba(255, 107, 91, 0.20)",
    "sky": "#8ECAE6",
    "sky_fill": "rgba(142, 202, 230, 0.18)",
    "teal": "#5EEAD4",
    "teal_fill": "rgba(94, 234, 212, 0.16)",
    "amber": "#F6BD60",
}

PLOTLY_THEME: Dict[str, Any] = {
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(0,0,0,0)",
    "font": {
        "family": "Inter, Plus Jakarta Sans, -apple-system, sans-serif",
        "color": COLORS["cream"],
        "size": 12,
    },
    "gridcolor": COLORS["cream_grid"],
    "primary_series": COLORS["coral"],
    "secondary_series": COLORS["sky"],
    "baseline_series": COLORS["cream"],
    "positive_series": COLORS["teal"],
    "warning_series": COLORS["amber"],
}


def apply_plotly_theme(
    fig: go.Figure,
    height: Optional[int] = None,
    margin: Optional[Dict[str, int]] = None,
) -> go.Figure:
    """Applies the shared Navy/Cream/Coral transparent Plotly styling to `fig`."""
    layout_kwargs: Dict[str, Any] = {
        "paper_bgcolor": PLOTLY_THEME["paper_bgcolor"],
        "plot_bgcolor": PLOTLY_THEME["plot_bgcolor"],
        "font": PLOTLY_THEME["font"],
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "font": {
                "family": "Plus Jakarta Sans, Inter, sans-serif",
                "color": COLORS["cream_muted"],
                "size": 11,
            },
            "bgcolor": "rgba(0,0,0,0)",
        },
    }
    if height is not None:
        layout_kwargs["height"] = int(height)
    if margin is not None:
        layout_kwargs["margin"] = margin

    fig.update_layout(**layout_kwargs)
    return fig


# ==============================================================================
# FROSTED GLASS CSS INJECTION
# ==============================================================================
_FROSTED_CSS = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Plus+Jakarta+Sans:wght@500;600;700&display=swap" rel="stylesheet">
<style>
:root {
    --adapt-navy-deep: #0E182E;
    --adapt-navy: #14213D;
    --adapt-navy-elev: #1B2B4B;
    --adapt-cream: #F4EDE0;
    --adapt-cream-muted: rgba(244, 237, 224, 0.72);
    --adapt-cream-border: rgba(244, 237, 224, 0.14);
    --adapt-coral: #FF6B5B;
    --adapt-sky: #8ECAE6;
    --adapt-teal: #5EEAD4;
}

/* Hide Streamlit default chrome clutter */
#MainMenu,
footer,
[data-testid="stDecoration"] {
    display: none !important;
    visibility: hidden !important;
}

header[data-testid="stHeader"] {
    background: transparent !important;
    backdrop-filter: none !important;
    height: 2.2rem !important;
}

/* Spacious, tight top-level container padding */
.block-container {
    padding-top: 1.35rem !important;
    padding-bottom: 2.2rem !important;
    padding-left: 2.4rem !important;
    padding-right: 2.4rem !important;
    max-width: 1440px !important;
}

/* Layered Deep Navy + Ambient Coral Glow + Subtle Fluted Glass Ribbing */
.stApp {
    background-color: #14213D !important;
    background-image:
        repeating-linear-gradient(
            90deg,
            rgba(244, 237, 224, 0.025) 0px,
            rgba(244, 237, 224, 0.025) 2px,
            transparent 2px,
            transparent 9px
        ),
        radial-gradient(
            ellipse 64% 40% at 50% 6%,
            rgba(255, 107, 91, 0.24) 0%,
            rgba(255, 107, 91, 0.07) 48%,
            transparent 78%
        ),
        linear-gradient(180deg, #0E182E 0%, #14213D 52%, #101B34 100%) !important;
    background-attachment: scroll !important;
    color: #F4EDE0 !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

/* Typography (preserving Material Symbols icon font) */
.stApp p,
.stApp li,
.stApp label,
.stApp input,
.stApp textarea,
[data-testid="stMarkdownContainer"],
[data-testid="stCaptionContainer"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #F4EDE0;
}

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {
    color: rgba(244, 237, 224, 0.70) !important;
}

.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp h5,
.stApp h6,
[data-testid="stMetricValue"] {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
    color: #F4EDE0 !important;
    letter-spacing: -0.015em;
}

/* Centered Floating Frosted-Glass Pill Navigation Tabs */
[data-baseweb="tab-list"] {
    display: flex !important;
    justify-content: center !important;
    align-items: center !important;
    gap: 6px !important;
    width: fit-content !important;
    max-width: 100% !important;
    margin: 0.25rem auto 1.35rem auto !important;
    padding: 6px 8px !important;
    background: rgba(20, 33, 61, 0.68) !important;
    backdrop-filter: blur(14px) !important;
    -webkit-backdrop-filter: blur(14px) !important;
    border: 1px solid rgba(244, 237, 224, 0.16) !important;
    border-radius: 999px !important;
    box-shadow: 0 12px 32px rgba(6, 11, 24, 0.38), inset 0 1px 0 rgba(244, 237, 224, 0.08) !important;
}

[data-baseweb="tab-highlight"],
[data-baseweb="tab-border"] {
    display: none !important;
    background: transparent !important;
}

[data-baseweb="tab"] {
    border-radius: 999px !important;
    padding: 8px 20px !important;
    height: auto !important;
    background: transparent !important;
    border: 1px solid transparent !important;
    color: rgba(244, 237, 224, 0.72) !important;
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.90rem !important;
    transition: all 0.18s ease !important;
}

[data-baseweb="tab"] p {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.90rem !important;
    color: inherit !important;
}

[data-baseweb="tab"]:hover {
    color: #F4EDE0 !important;
    background: rgba(244, 237, 224, 0.06) !important;
}

[data-baseweb="tab"][aria-selected="true"] {
    background: rgba(244, 237, 224, 0.13) !important;
    border: 1px solid rgba(244, 237, 224, 0.22) !important;
    color: #F4EDE0 !important;
    box-shadow: 0 4px 16px rgba(7, 13, 27, 0.34), inset 0 1px 0 rgba(244, 237, 224, 0.16) !important;
}

[data-baseweb="tab"][aria-selected="true"]::before {
    content: "";
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #FF6B5B;
    box-shadow: 0 0 9px rgba(255, 107, 91, 0.90);
    margin-right: 8px;
    flex-shrink: 0;
}

/* Frosted Glass Cards for all st.container(border=True) blocks */
[data-testid="stVerticalBlockBorderWrapper"],
div[data-testid="stLayoutWrapper"] > div[style*="border"] {
    background: rgba(20, 33, 61, 0.62) !important;
    backdrop-filter: blur(16px) !important;
    -webkit-backdrop-filter: blur(16px) !important;
    border: 1px solid rgba(244, 237, 224, 0.14) !important;
    border-radius: 18px !important;
    box-shadow: 0 14px 36px rgba(6, 11, 24, 0.32), inset 0 1px 0 rgba(244, 237, 224, 0.08) !important;
}

/* Remove backdrop-filter from bordered containers hosting an iframe (e.g. WebRTC video) */
/* [data-testid="stVerticalBlockBorderWrapper"]:has(iframe),
div[data-testid="stLayoutWrapper"] > div[style*="border"]:has(iframe) {
    background: rgba(20, 33, 61, 0.88) !important;
    backdrop-filter: none !important;
    -webkit-backdrop-filter: none !important;
} */

/* Metric Cards */
[data-testid="stMetric"] {
    background: rgba(27, 43, 75, 0.56) !important;
    backdrop-filter: blur(12px) !important;
    border: 1px solid rgba(244, 237, 224, 0.13) !important;
    border-radius: 14px !important;
    padding: 0.75rem 0.95rem !important;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p {
    color: rgba(244, 237, 224, 0.72) !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}

[data-testid="stMetricValue"] {
    color: #F4EDE0 !important;
    font-weight: 700 !important;
}

/* Buttons: Rounded Coral Primary Pills & Translucent Navy Ghost Pills */
button[kind="primary"],
[data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, #FF6B5B 0%, #F05646 100%) !important;
    color: #FFFDF9 !important;
    border: 1px solid rgba(255, 255, 255, 0.22) !important;
    border-radius: 999px !important;
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
    font-weight: 600 !important;
    padding: 0.45rem 1.15rem !important;
    box-shadow: 0 6px 18px rgba(255, 107, 91, 0.30) !important;
    transition: transform 0.16s ease, filter 0.16s ease, box-shadow 0.16s ease !important;
}

button[kind="primary"] p,
[data-testid="stBaseButton-primary"] p {
    color: #FFFDF9 !important;
    font-weight: 600 !important;
}

button[kind="primary"]:hover:not(:disabled),
[data-testid="stBaseButton-primary"]:hover:not(:disabled) {
    transform: translateY(-1px) !important;
    filter: brightness(1.07) !important;
    box-shadow: 0 9px 22px rgba(255, 107, 91, 0.42) !important;
}

button[kind="secondary"],
[data-testid="stBaseButton-secondary"],
[data-testid="stPopoverButton"] {
    background: rgba(244, 237, 224, 0.08) !important;
    color: #F4EDE0 !important;
    border: 1px solid rgba(244, 237, 224, 0.18) !important;
    border-radius: 999px !important;
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
    font-weight: 500 !important;
    backdrop-filter: blur(10px) !important;
    transition: all 0.16s ease !important;
}

button[kind="secondary"] p,
[data-testid="stBaseButton-secondary"] p,
[data-testid="stPopoverButton"] p {
    color: #F4EDE0 !important;
}

button[kind="secondary"]:hover:not(:disabled),
[data-testid="stBaseButton-secondary"]:hover:not(:disabled),
[data-testid="stPopoverButton"]:hover:not(:disabled) {
    background: rgba(244, 237, 224, 0.15) !important;
    border-color: rgba(255, 107, 91, 0.55) !important;
}

/* Frosted Popover Panel */
[data-testid="stPopoverBody"] {
    background: rgba(16, 27, 52, 0.95) !important;
    backdrop-filter: blur(20px) !important;
    -webkit-backdrop-filter: blur(20px) !important;
    border: 1px solid rgba(244, 237, 224, 0.18) !important;
    border-radius: 18px !important;
    box-shadow: 0 20px 48px rgba(4, 9, 20, 0.55) !important;
    color: #F4EDE0 !important;
}

/* Inputs, Selectboxes, Number Inputs & Segmented Controls */
[data-baseweb="input"] > div,
[data-baseweb="select"] > div,
[data-baseweb="base-input"] {
    background-color: rgba(14, 24, 46, 0.72) !important;
    border-color: rgba(244, 237, 224, 0.18) !important;
    border-radius: 12px !important;
    color: #F4EDE0 !important;
}

[data-baseweb="input"] input,
[data-baseweb="select"] span,
[data-baseweb="select"] div {
    color: #F4EDE0 !important;
}

[data-baseweb="popover"] ul,
[data-baseweb="menu"] {
    background-color: #162444 !important;
    border: 1px solid rgba(244, 237, 224, 0.18) !important;
    color: #F4EDE0 !important;
}

[data-baseweb="menu"] li {
    color: #F4EDE0 !important;
}

/* Chat Bubbles & Chat Input Pill */
[data-testid="stChatMessage"] {
    background: rgba(27, 43, 75, 0.48) !important;
    border: 1px solid rgba(244, 237, 224, 0.11) !important;
    border-radius: 16px !important;
    padding: 0.75rem 1rem !important;
    margin-bottom: 0.55rem !important;
}

[data-testid="stChatInput"] {
    background: rgba(14, 24, 46, 0.78) !important;
    border: 1px solid rgba(244, 237, 224, 0.20) !important;
    border-radius: 999px !important;
}

[data-testid="stChatInput"] textarea {
    color: #F4EDE0 !important;
}

/* Progress Bars & Sliders */
[data-testid="stProgress"] > div > div > div > div {
    background: linear-gradient(90deg, #FF6B5B 0%, #FF8E7F 100%) !important;
    border-radius: 999px !important;
}

/* Expanders */
[data-testid="stExpander"] {
    background: rgba(14, 24, 46, 0.42) !important;
    border: 1px solid rgba(244, 237, 224, 0.12) !important;
    border-radius: 12px !important;
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {
    color: rgba(244, 237, 224, 0.88) !important;
    font-size: 0.84rem !important;
}

/* Custom Reusable ADAPT Glass Components */
.adapt-header-wrap {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    padding: 0.85rem 1.25rem;
    margin-bottom: 0.65rem;
    background: rgba(20, 33, 61, 0.58);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(244, 237, 224, 0.14);
    border-radius: 18px;
    box-shadow: 0 10px 28px rgba(6, 11, 24, 0.28);
}

.adapt-brand-left {
    display: flex;
    align-items: center;
    gap: 0.85rem;
}

.adapt-logo-badge {
    width: 40px;
    height: 40px;
    border-radius: 12px;
    background: linear-gradient(135deg, rgba(255, 107, 91, 0.22) 0%, rgba(255, 107, 91, 0.08) 100%);
    border: 1px solid rgba(255, 107, 91, 0.45);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.adapt-brand-title {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-weight: 700;
    font-size: 1.22rem;
    color: #F4EDE0;
    letter-spacing: -0.02em;
    line-height: 1.2;
    margin: 0;
}

.adapt-brand-sub {
    font-family: 'Inter', sans-serif;
    font-size: 0.81rem;
    color: rgba(244, 237, 224, 0.68);
    margin: 2px 0 0 0;
}

.adapt-pill-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem;
}

.adapt-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 13px;
    border-radius: 999px;
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 0.78rem;
    font-weight: 600;
    background: rgba(244, 237, 224, 0.09);
    border: 1px solid rgba(244, 237, 224, 0.16);
    color: #F4EDE0;
}

.adapt-pill-coral {
    background: rgba(255, 107, 91, 0.18);
    border-color: rgba(255, 107, 91, 0.48);
    color: #FFF5F3;
}

.adapt-pill-teal {
    background: rgba(94, 234, 212, 0.14);
    border-color: rgba(94, 234, 212, 0.40);
    color: #E6FFFA;
}

.adapt-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    display: inline-block;
}

/* Glassmorphic Co-Pilot Nudge Card */
.adapt-nudge-card {
    position: relative;
    padding: 1rem 1.15rem 1rem 1.25rem;
    border-radius: 15px;
    background: rgba(14, 24, 46, 0.62);
    backdrop-filter: blur(14px);
    border: 1px solid rgba(244, 237, 224, 0.14);
    border-left: 4px solid rgba(244, 237, 224, 0.35);
    margin-bottom: 0.85rem;
}

.adapt-nudge-urgent {
    border-left-color: #FF6B5B;
    background: linear-gradient(90deg, rgba(255, 107, 91, 0.16) 0%, rgba(14, 24, 46, 0.65) 100%);
}

.adapt-nudge-caution {
    border-left-color: #F6BD60;
    background: linear-gradient(90deg, rgba(246, 189, 96, 0.14) 0%, rgba(14, 24, 46, 0.65) 100%);
}

.adapt-nudge-positive {
    border-left-color: #5EEAD4;
    background: linear-gradient(90deg, rgba(94, 234, 212, 0.14) 0%, rgba(14, 24, 46, 0.65) 100%);
}

.adapt-nudge-steady {
    border-left-color: #8ECAE6;
    background: linear-gradient(90deg, rgba(142, 202, 230, 0.13) 0%, rgba(14, 24, 46, 0.65) 100%);
}

.adapt-nudge-title {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 0.96rem;
    font-weight: 700;
    color: #F4EDE0;
    margin: 0 0 4px 0;
}

.adapt-nudge-advice {
    font-family: 'Inter', sans-serif;
    font-size: 0.86rem;
    line-height: 1.48;
    color: rgba(244, 237, 224, 0.86);
    margin: 0;
}

.adapt-nudge-meta {
    font-family: 'Inter', sans-serif;
    font-size: 0.75rem;
    color: rgba(244, 237, 224, 0.58);
    margin-top: 7px;
}

/* Status Banner */
.adapt-banner {
    padding: 0.75rem 1rem;
    border-radius: 13px;
    border: 1px solid rgba(244, 237, 224, 0.15);
    margin: 0.45rem 0;
    font-size: 0.87rem;
    color: #F4EDE0;
}

.adapt-banner-deal {
    background: rgba(94, 234, 212, 0.14);
    border-color: rgba(94, 234, 212, 0.42);
}

.adapt-banner-walk {
    background: rgba(255, 107, 91, 0.16);
    border-color: rgba(255, 107, 91, 0.48);
}

/* Minimalist 4-Column Bottom Feature Strip */
.adapt-feature-strip {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 1rem;
    margin-top: 1.5rem;
    padding: 0.9rem 1.25rem;
    background: rgba(14, 24, 46, 0.54);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid rgba(244, 237, 224, 0.12);
    border-radius: 16px;
}

.adapt-strip-item {
    position: relative;
    padding-top: 0.5rem;
    border-top: 2px solid rgba(244, 237, 224, 0.12);
}

.adapt-strip-item.active {
    border-top-color: #FF6B5B;
}

.adapt-strip-label {
    font-family: 'Inter', sans-serif;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: rgba(244, 237, 224, 0.56);
    margin-bottom: 2px;
}

.adapt-strip-val {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 0.90rem;
    font-weight: 600;
    color: #F4EDE0;
}
</style>
"""


_LITE_UI_OVERRIDES = """
/* LITE_UI=1: Flat semi-opaque Navy/Cream/Coral surfaces (zero backdrop-filter blur or animation cost) */
*, *::before, *::after {
    backdrop-filter: none !important;
    -webkit-backdrop-filter: none !important;
    transition: none !important;
    animation: none !important;
}

.stApp {
    background-color: #14213D !important;
    background-image: linear-gradient(180deg, #0E182E 0%, #14213D 55%, #101B34 100%) !important;
    background-attachment: scroll !important;
}

[data-baseweb="tab-list"] {
    background: rgba(20, 33, 61, 0.92) !important;
    box-shadow: none !important;
}

[data-testid="stVerticalBlockBorderWrapper"],
div[data-testid="stLayoutWrapper"] > div[style*="border"],
.adapt-header-wrap {
    background: rgba(20, 33, 61, 0.90) !important;
    box-shadow: none !important;
}

[data-testid="stMetric"] {
    background: rgba(27, 43, 75, 0.88) !important;
    box-shadow: none !important;
}

button[kind="primary"],
[data-testid="stBaseButton-primary"] {
    box-shadow: none !important;
}

button[kind="primary"]:hover:not(:disabled),
[data-testid="stBaseButton-primary"]:hover:not(:disabled) {
    transform: none !important;
    box-shadow: none !important;
}

button[kind="secondary"],
[data-testid="stBaseButton-secondary"],
[data-testid="stPopoverButton"] {
    background: rgba(27, 43, 75, 0.85) !important;
}

[data-testid="stPopoverBody"] {
    background: rgba(16, 27, 52, 0.98) !important;
    box-shadow: 0 6px 16px rgba(4, 9, 20, 0.45) !important;
}

.adapt-nudge-card,
.adapt-feature-strip {
    background: rgba(14, 24, 46, 0.88) !important;
    box-shadow: none !important;
}
"""


def is_lite_ui_enabled(lite_ui: Optional[bool] = None) -> bool:
    """Returns True when `LITE_UI=1` is active via explicit argument or environment."""
    if lite_ui is not None:
        return bool(lite_ui)
    raw = os.getenv("LITE_UI")
    if raw is None:
        return bool(LITE_UI)
    return raw.strip().lower() in ("1", "true", "yes")


@functools.lru_cache(maxsize=2)
def _compile_theme_css(resolved_lite: bool) -> str:
    if not resolved_lite:
        return _FROSTED_CSS

    stripped = re.sub(
        r"^\s*(?:-webkit-)?backdrop-filter:\s*blur\([^)]*\)\s*!important;\s*$|^\s*(?:-webkit-)?backdrop-filter:\s*blur\([^)]*\);\s*$",
        "",
        _FROSTED_CSS,
        flags=re.MULTILINE,
    )
    return stripped.replace("</style>", f"{_LITE_UI_OVERRIDES}\n</style>")


def build_theme_css(lite_ui: Optional[bool] = None) -> str:
    """
    Returns the full ADAPT stylesheet, cached via `functools.lru_cache` keyed on the
    resolved boolean `lite` flag.
    """
    return _compile_theme_css(bool(is_lite_ui_enabled(lite_ui)))


build_theme_css.cache_info = _compile_theme_css.cache_info  # type: ignore[attr-defined]
build_theme_css.cache_clear = _compile_theme_css.cache_clear  # type: ignore[attr-defined]


def inject_theme(lite_ui: Optional[bool] = None) -> None:
    """Injects the ADAPT Navy/Cream/Coral stylesheet (Frosted-Glass default, or flat semi-opaque when `LITE_UI=1`)."""
    st.html(build_theme_css(lite_ui=lite_ui))


# ==============================================================================
# REUSABLE GLASSMORPHIC HTML COMPONENTS
# ==============================================================================
def render_header(
    active_mode: str,
    privacy_mode: bool,
    deal_name: str = "",
    target_price: Optional[float] = None,
) -> None:
    """
    Renders the top ADAPT brand row with a minimal pulse/wave SVG mark,
    subtitle, and right-aligned status pills.
    """
    safe_mode = html.escape(str(active_mode or "Marketplace Bargaining"))
    safe_deal = html.escape(str(deal_name)) if deal_name else ""
    price_part = f" · ${float(target_price):,.0f}" if target_price is not None else ""
    deal_sub = (
        f"Active Deal: {safe_deal}{price_part} — "
        if safe_deal
        else ""
    )

    if privacy_mode:
        mod_class = "adapt-pill adapt-pill-coral"
        dot_color = "#FF6B5B"
        mod_text = "🔒 Privacy Mode (Text-Only)"
    else:
        mod_class = "adapt-pill adapt-pill-teal"
        dot_color = "#5EEAD4"
        mod_text = "Multimodal Vision + Text"

    markup = f"""
    <div class="adapt-header-wrap">
        <div class="adapt-brand-left">
            <div class="adapt-logo-badge" aria-hidden="true">
                <svg width="22" height="22" viewBox="0 0 24 24" fill="none"
                     stroke="#FF6B5B" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M2 12h3l2.5-6 4 12 3.5-8 2 2h5"/>
                </svg>
            </div>
            <div>
                <div class="adapt-brand-title">ADAPT</div>
                <div class="adapt-brand-sub">{deal_sub}Multimodal Affect Fusion, PPO Strategy &amp; Live Call Co-Pilot</div>
            </div>
        </div>
        <div class="adapt-pill-row">
            <span class="adapt-pill">
                <span class="adapt-dot" style="background:#8ECAE6;"></span>
                {safe_mode}
            </span>
            <span class="{mod_class}">
                <span class="adapt-dot" style="background:{dot_color};"></span>
                {html.escape(mod_text)}
            </span>
        </div>
    </div>
    """
    st.html(markup)


def render_nudge_card(
    level: str,
    title: str,
    advice: str,
    meta: str = "",
) -> None:
    """
    Renders a glassmorphic Co-Pilot Tactical Nudge Card with semantic accent strips:
    - Coral strip for urgent warnings (`frustration_spike`, `critical`, `urgent`)
    - Soft Amber strip for caution (`attention_drop`, `hesitation`, `warning`, `caution`)
    - Soft Teal/Cream strip for receptive buy signals (`receptive_window`, `positive`)
    """
    lvl = (level or "neutral").lower()
    if lvl in ("frustration_spike", "critical", "urgent", "error"):
        variant = "adapt-nudge-urgent"
    elif lvl in ("attention_drop", "hesitation", "warning", "caution"):
        variant = "adapt-nudge-caution"
    elif lvl in ("receptive_window", "positive", "success"):
        variant = "adapt-nudge-positive"
    elif lvl in ("steady_engagement", "normal", "info"):
        variant = "adapt-nudge-steady"
    else:
        variant = ""

    safe_title = html.escape(str(title))
    safe_advice = html.escape(str(advice))
    meta_html = (
        f'<div class="adapt-nudge-meta">{html.escape(str(meta))}</div>'
        if meta
        else ""
    )
    st.html(
        f"""
        <div class="adapt-nudge-card {variant}">
            <div class="adapt-nudge-title">{safe_title}</div>
            <p class="adapt-nudge-advice">{safe_advice}</p>
            {meta_html}
        </div>
        """
    )


def render_status_banner(kind: str, text: str) -> None:
    """Renders a high-contrast Navy/Cream/Coral status banner for Deal Closed or Walk-Away."""
    cls = "adapt-banner-deal" if kind == "deal" else "adapt-banner-walk"
    st.html(
        f'<div class="adapt-banner {cls}">{html.escape(str(text))}</div>'
    )


def render_feature_strip(
    fps: float,
    confidence: float,
    modality: str,
    profile: str,
    capture_fps: Optional[float] = None,
    pipeline_fps: Optional[float] = None,
    vit_hz: Optional[float] = None,
) -> None:
    """Renders the minimalist 4-column bottom status strip with a thin Coral active indicator."""
    if modality == "text_only_fallback":
        fps_txt = "OFF (Text-Only)"
    elif (
        capture_fps is not None
        and pipeline_fps is not None
        and vit_hz is not None
    ):
        fps_txt = (
            f"{float(capture_fps):.1f} FPS video · "
            f"{float(pipeline_fps):.1f} Hz analysis · "
            f"{float(vit_hz):.1f} Hz emotion"
        )
    else:
        fps_txt = f"{float(fps):.1f} FPS"

    conf_txt = "0% (Suppressed)" if modality == "text_only_fallback" else f"{float(confidence):.0%}"
    mod_txt = "Text-Only Privacy" if modality == "text_only_fallback" else "Multimodal Active"
    prof_txt = html.escape(str(profile or "Marketplace Bargaining"))

    st.html(
        f"""
        <div class="adapt-feature-strip">
            <div class="adapt-strip-item active">
                <div class="adapt-strip-label">Active Domain Profile</div>
                <div class="adapt-strip-val">{prof_txt}</div>
            </div>
            <div class="adapt-strip-item {'active' if modality != 'text_only_fallback' else ''}">
                <div class="adapt-strip-label">Fusion Modality</div>
                <div class="adapt-strip-val">{html.escape(mod_txt)}</div>
            </div>
            <div class="adapt-strip-item">
                <div class="adapt-strip-label">Perception Confidence</div>
                <div class="adapt-strip-val">{html.escape(conf_txt)}</div>
            </div>
            <div class="adapt-strip-item">
                <div class="adapt-strip-label">Vision Pipeline Rate</div>
                <div class="adapt-strip-val">{html.escape(fps_txt)}</div>
            </div>
        </div>
        """
    )
