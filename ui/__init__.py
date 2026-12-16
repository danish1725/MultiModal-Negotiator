"""
ui package
----------
Frosted-glass theme tokens, CSS injector, and reusable visual components for ADAPT.
"""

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

__all__ = [
    "COLORS",
    "PLOTLY_THEME",
    "apply_plotly_theme",
    "inject_theme",
    "render_feature_strip",
    "render_header",
    "render_nudge_card",
    "render_status_banner",
]
