"""
core/fusion.py
--------------
Uncertainty-aware multimodal affect fusion, post-event affect delta tracking,
and confidence-calibrated incongruence (bluff) scoring for Project ADAPT.
"""

from typing import Optional, Sequence, Union

import numpy as np

from core.constants import (
    ACTION_NAMES,
    EMOTION_EPS,
    IDX_ANG,
    IDX_DIS,
    IDX_FEA,
    IDX_HAP,
    IDX_NEU,
    IDX_SUR,
    NUM_EMOTIONS,
    _NEUTRAL_VEC,
)

VISION_CONFIDENCE_FLOOR = 0.25
MAX_VISION_WEIGHT = 0.65
FRUSTRATION_SPIKE_THRESHOLD = 0.15
FIRM_ACTIONS = ("stay_firm", "call_bluff")


def _normalize_affect(vec: Union[Sequence[float], np.ndarray]) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(vec, dtype="float32"), nan=EMOTION_EPS)
    if arr.shape != (NUM_EMOTIONS,):
        return np.asarray(_NEUTRAL_VEC, dtype="float32")
    arr = np.maximum(arr, EMOTION_EPS)
    total = float(arr.sum())
    if total <= 0.0 or not np.isfinite(total):
        return np.asarray(_NEUTRAL_VEC, dtype="float32")
    return (arr / total).astype("float32")


def fuse_affect(
    face_vec: Union[Sequence[float], np.ndarray],
    text_vec: Union[Sequence[float], np.ndarray],
    vision_confidence: float,
    privacy_mode: bool = False,
) -> dict:
    """
    Dynamically fuses 7-class facial and textual affect vectors based on
    visual confidence and privacy settings.
    - Forces `w_vis = 0.0` ("text_only_fallback") if `privacy_mode=True`
      or `vision_confidence < 0.25`.
    - Otherwise scales `w_vis = 0.65 * clamp(vision_confidence, 0.0, 1.0)`.
    """
    face_arr = _normalize_affect(face_vec)
    text_arr = _normalize_affect(text_vec)
    vc = float(np.clip(vision_confidence, 0.0, 1.0))

    if privacy_mode or vc < VISION_CONFIDENCE_FLOOR:
        w_vis = 0.0
        w_text = 1.0
        active_modality = "text_only_fallback"
        fused = text_arr.copy()
    else:
        w_vis = float(MAX_VISION_WEIGHT * vc)
        w_text = float(1.0 - w_vis)
        active_modality = "multimodal"
        fused = _normalize_affect((w_vis * face_arr) + (w_text * text_arr))

    return {
        "fused_vec": fused,
        "w_vis": w_vis,
        "w_text": w_text,
        "active_modality": active_modality,
    }


def _resolve_action_name(last_action: Union[int, str, None]) -> Optional[str]:
    if last_action is None:
        return None
    if isinstance(last_action, (int, np.integer)):
        return ACTION_NAMES.get(int(last_action))
    if isinstance(last_action, str):
        cleaned = last_action.strip()
        return cleaned if cleaned else None
    return str(last_action)


def compute_event_delta(
    prev_affect_vec: Optional[Union[Sequence[float], np.ndarray]],
    curr_affect_vec: Union[Sequence[float], np.ndarray],
    last_offer: Optional[float],
    last_action: Union[int, str, None],
    turn: int = 0,
) -> dict:
    """
    Measures post-move shifts in negative affect (Angry + Disgust + Fear)
    and positive affect (Happy + Surprise), flagging `frustration_spike = True`
    when negative affect rises by >= 0.15 right after `stay_firm` or `call_bluff`.
    """
    curr = _normalize_affect(curr_affect_vec)
    prev = (
        _normalize_affect(prev_affect_vec)
        if prev_affect_vec is not None
        else curr.copy()
    )

    prev_neg = float(prev[IDX_ANG] + prev[IDX_DIS] + prev[IDX_FEA])
    curr_neg = float(curr[IDX_ANG] + curr[IDX_DIS] + curr[IDX_FEA])
    prev_pos = float(prev[IDX_HAP] + prev[IDX_SUR])
    curr_pos = float(curr[IDX_HAP] + curr[IDX_SUR])

    neg_delta = float(curr_neg - prev_neg)
    pos_delta = float(curr_pos - prev_pos)

    action_name = _resolve_action_name(last_action)
    frustration_spike = bool(
        action_name in FIRM_ACTIONS and neg_delta >= FRUSTRATION_SPIKE_THRESHOLD
    )

    offer_str = f"${float(last_offer):.0f}" if last_offer is not None else "no explicit offer"
    move_str = action_name or "opening"

    if frustration_spike:
        event_note = (
            f"Frustration spike ({neg_delta:+.2f} negative affect) following "
            f"{move_str} at {offer_str}."
        )
    elif pos_delta >= 0.15:
        event_note = (
            f"Positive rapport gain ({pos_delta:+.2f} positive affect) following "
            f"{move_str} at {offer_str}."
        )
    elif neg_delta <= -0.12:
        event_note = (
            f"De-escalation observed ({neg_delta:+.2f} negative affect) following "
            f"{move_str} at {offer_str}."
        )
    else:
        event_note = (
            f"Affect steady (neg {neg_delta:+.2f}, pos {pos_delta:+.2f}) following "
            f"{move_str} at {offer_str}."
        )

    return {
        "turn": int(turn),
        "trigger_offer": float(last_offer) if last_offer is not None else None,
        "trigger_action": action_name,
        "neg_delta": round(neg_delta, 4),
        "pos_delta": round(pos_delta, 4),
        "frustration_spike": frustration_spike,
        "event_note": event_note,
    }


def compute_incongruence_score(
    face_vec: Union[Sequence[float], np.ndarray],
    text_vec: Union[Sequence[float], np.ndarray],
    vision_confidence: float,
    privacy_mode: bool = False,
) -> float:
    """
    Confidence-calibrated facial-vs-textual incongruence (bluff) detector.
    Scales smoothly toward 0.0 when `vision_confidence` is low and returns
    strictly 0.0 when `privacy_mode=True` or `vision_confidence <= 0.0`.
    """
    if privacy_mode:
        return 0.0
    vc = float(np.clip(vision_confidence, 0.0, 1.0))
    if vc <= 0.0:
        return 0.0

    face_arr = np.nan_to_num(np.asarray(face_vec, dtype="float32"), nan=0.0)
    text_arr = np.nan_to_num(np.asarray(text_vec, dtype="float32"), nan=0.0)
    if face_arr.shape != (NUM_EMOTIONS,) or text_arr.shape != (NUM_EMOTIONS,):
        return 0.0

    face_calm = float(face_arr[IDX_HAP] + face_arr[IDX_NEU])
    text_hostile = float(text_arr[IDX_ANG] + text_arr[IDX_DIS])
    raw_score = max(
        0.0, (text_hostile * 1.4) - float(face_arr[IDX_ANG]) + (face_calm * 0.4)
    )
    raw_clamped = float(np.clip(raw_score, 0.0, 1.0))

    # Quadratic attenuation below VISION_CONFIDENCE_FLOOR prevents false bluff triggers
    if vc < VISION_CONFIDENCE_FLOOR:
        conf_scale = ((vc / VISION_CONFIDENCE_FLOOR) ** 2) * VISION_CONFIDENCE_FLOOR
    else:
        conf_scale = vc

    return float(np.clip(raw_clamped * conf_scale, 0.0, 1.0))
