"""
core/copilot.py
---------------
Real-time Meeting Co-Pilot state tracker for live human-to-human video calls
(Zoom, Google Meet, Microsoft Teams).
Consumes smoothed affect vectors, head-pose attention scores, visual confidence,
and user-logged meeting topic markers to produce non-spammy Tactical Nudge Cards
and a structured `meeting_events` log compatible with the Post-Session Timeline.
"""

import collections
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from core.constants import (
    EMOTION_NAMES,
    IDX_ANG,
    IDX_DIS,
    IDX_FEA,
    IDX_HAP,
    IDX_SAD,
    IDX_SUR,
    _NEUTRAL_VEC,
)
from core.fusion import VISION_CONFIDENCE_FLOOR, _normalize_affect
from core.nlg import extract_price

MEETING_TOPICS: Tuple[str, ...] = (
    "Intro",
    "Price Pitched",
    "Terms/Timeline",
    "Objection",
    "Closing",
)

NUDGE_PRIORITIES: Dict[str, int] = {
    "low_confidence": 0,
    "steady_engagement": 0,
    "receptive_window": 2,
    "hesitation": 2,
    "attention_drop": 3,
    "frustration_spike": 4,
}


class MeetingCoPilot:
    """
    Stateful real-time meeting co-pilot engine with anti-flicker cooldown,
    sustained gaze-drop timer (> 3.0s), topic-anchored delta tracking, and
    timeline export compatibility.
    """

    def __init__(
        self,
        cooldown_sec: float = 3.5,
        attention_drop_seconds: float = 3.0,
        rolling_window_sec: float = 12.0,
    ):
        self.cooldown_sec = float(cooldown_sec)
        self.attention_drop_seconds = float(attention_drop_seconds)
        self.rolling_window_sec = float(rolling_window_sec)
        self._lock = threading.RLock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.current_topic: str = "Intro"
            self.last_topic_note: str = ""
            self._window: collections.deque = collections.deque()
            self._topic_baseline_vec: np.ndarray = _normalize_affect(_NEUTRAL_VEC)
            self._prev_checkpoint_vec: np.ndarray = _normalize_affect(_NEUTRAL_VEC)
            self._latest_vec: np.ndarray = _normalize_affect(_NEUTRAL_VEC)
            self._latest_attention: float = 0.0
            self._latest_confidence: float = 0.0
            self._low_attention_since: Optional[float] = None

            self._active_nudge: Dict[str, Union[str, float]] = self._make_nudge(
                "low_confidence", "Intro", 0.0, 0.0
            )
            self._last_nudge_switch_ts: float = -1e9
            self._last_logged_nudge_type: Optional[str] = None

            # Structured histories for Post-Session Coaching & Timeline compatibility
            self.meeting_events: List[Dict] = []
            self._checkpoint_affects: List[List[float]] = []
            self._checkpoint_confidences: List[float] = []
            self._checkpoint_offers: List[Optional[float]] = []
            self._sample_confidences: List[float] = []

    @staticmethod
    def _make_nudge(
        nudge_type: str,
        topic: str,
        attention: float,
        confidence: float,
    ) -> Dict[str, Union[str, float]]:
        if nudge_type == "frustration_spike":
            return {
                "nudge_type": "frustration_spike",
                "severity": "critical",
                "badge_color": "red",
                "title": "🚨 Tension / Frustration Spike",
                "advice": (
                    f"Pause price pressure around '{topic}'. Validate their concern "
                    "explicitly and pivot to flexible terms, phasing, or non-price value."
                ),
                "topic": topic,
                "attention_score": attention,
                "visual_confidence": confidence,
            }
        if nudge_type == "attention_drop":
            return {
                "nudge_type": "attention_drop",
                "severity": "warning",
                "badge_color": "orange",
                "title": "👀 Focus / Attention Drop (>3s)",
                "advice": (
                    f"Counterparty gaze has drifted away during '{topic}'. "
                    "Summarize your core value in one sentence or ask an engaging open question."
                ),
                "topic": topic,
                "attention_score": attention,
                "visual_confidence": confidence,
            }
        if nudge_type == "hesitation":
            return {
                "nudge_type": "hesitation",
                "severity": "caution",
                "badge_color": "yellow",
                "title": "🤔 Hesitation / Skepticism",
                "advice": (
                    f"Uncertainty cues elevated on '{topic}'. Clarify proof points, "
                    "ROI benchmarks, warranty/SLA protection, or deliverables before asking to commit."
                ),
                "topic": topic,
                "attention_score": attention,
                "visual_confidence": confidence,
            }
        if nudge_type == "receptive_window":
            return {
                "nudge_type": "receptive_window",
                "severity": "positive",
                "badge_color": "green",
                "title": "🟢 Receptive Window / Buy Signal",
                "advice": (
                    f"Positive affect + strong focus ({attention:.0%}) on '{topic}'. "
                    "Advance confidently to your proposal or ask to lock in agreement."
                ),
                "topic": topic,
                "attention_score": attention,
                "visual_confidence": confidence,
            }
        if nudge_type == "steady_engagement":
            return {
                "nudge_type": "steady_engagement",
                "severity": "normal",
                "badge_color": "blue",
                "title": "🔵 Composed & Attentive",
                "advice": (
                    f"Counterparty is steady and engaged on '{topic}'. "
                    "Maintain consultative pacing and test value anchors."
                ),
                "topic": topic,
                "attention_score": attention,
                "visual_confidence": confidence,
            }

        # Default: low_confidence (< 0.25)
        return {
            "nudge_type": "low_confidence",
            "severity": "neutral",
            "badge_color": "gray",
            "title": "⚪ Low Visual Confidence — Neutral Standby",
            "advice": (
                "Counterparty face is missing or unclear (<25% confidence). "
                "Standing by without fabricating non-verbal advice."
            ),
            "topic": topic,
            "attention_score": attention,
            "visual_confidence": confidence,
        }

    def _record_checkpoint_event(
        self,
        event_kind: str,
        topic: str,
        curr_vec: np.ndarray,
        confidence: float,
        nudge_type: str,
        note: str = "",
        explicit_price: Optional[float] = None,
    ) -> Dict:
        prev = self._prev_checkpoint_vec
        prev_neg = float(prev[IDX_ANG] + prev[IDX_DIS] + prev[IDX_FEA])
        curr_neg = float(curr_vec[IDX_ANG] + curr_vec[IDX_DIS] + curr_vec[IDX_FEA])
        prev_pos = float(prev[IDX_HAP] + prev[IDX_SUR])
        curr_pos = float(curr_vec[IDX_HAP] + curr_vec[IDX_SUR])

        neg_delta = round(curr_neg - prev_neg, 4)
        pos_delta = round(curr_pos - prev_pos, 4)
        parsed_price = explicit_price if explicit_price is not None else extract_price(note)
        is_spike = nudge_type == "frustration_spike"

        self._checkpoint_affects.append(curr_vec.tolist())
        self._checkpoint_confidences.append(float(confidence))
        self._checkpoint_offers.append(parsed_price)
        self._prev_checkpoint_vec = curr_vec.copy()

        turn_idx = len(self.meeting_events) + 1
        note_suffix = f" — \"{note}\"" if note else ""
        if event_kind == "topic_marker":
            event_note = (
                f"Topic marker [{topic}]{note_suffix} "
                f"(neg {neg_delta:+.2f}, pos {pos_delta:+.2f})."
            )
        else:
            event_note = (
                f"Co-Pilot nudge [{nudge_type}] during {topic}{note_suffix} "
                f"(neg {neg_delta:+.2f}, pos {pos_delta:+.2f})."
            )

        record = {
            "turn": turn_idx,
            "event_kind": event_kind,
            "topic": topic,
            "note": note,
            "nudge_type": nudge_type,
            "trigger_offer": parsed_price,
            "trigger_action": topic,
            "neg_delta": neg_delta,
            "pos_delta": pos_delta,
            "frustration_spike": is_spike,
            "event_note": event_note,
        }
        self.meeting_events.append(record)
        return record

    def log_topic_marker(
        self,
        topic: str,
        note: str = "",
        price: Optional[float] = None,
        timestamp: Optional[float] = None,
    ) -> Dict:
        """Logs a user-triggered meeting moment (e.g., 'Price Pitched', 'Objection')."""
        with self._lock:
            clean_topic = (topic or "General").strip()
            clean_note = (note or "").strip()
            self.current_topic = clean_topic
            self.last_topic_note = clean_note
            self._topic_baseline_vec = self._latest_vec.copy()
            # Reset last logged nudge so a post-marker reaction logs cleanly
            self._last_logged_nudge_type = None

            return self._record_checkpoint_event(
                event_kind="topic_marker",
                topic=clean_topic,
                curr_vec=self._latest_vec,
                confidence=self._latest_confidence,
                nudge_type=str(self._active_nudge.get("nudge_type", "steady_engagement")),
                note=clean_note,
                explicit_price=price,
            )

    def update(
        self,
        affect_vec: Union[Sequence[float], np.ndarray],
        attention_score: float,
        visual_confidence: float,
        timestamp: Optional[float] = None,
    ) -> Dict:
        """
        Ingests a perception frame's smoothed affect vector, head-pose attention,
        and visual confidence, returning the active non-spammy Tactical Nudge Card.
        """
        now = time.monotonic() if timestamp is None else float(timestamp)
        vec = _normalize_affect(affect_vec)
        att = float(np.clip(attention_score, 0.0, 1.0))
        vc = float(np.clip(visual_confidence, 0.0, 1.0))

        with self._lock:
            self._latest_vec = vec
            self._latest_attention = att
            self._latest_confidence = vc
            self._sample_confidences.append(vc)
            if len(self._sample_confidences) > 600:
                self._sample_confidences = self._sample_confidences[-600:]

            # 1) Low Visual Confidence (< 0.25): suppress all tactical nudges
            if vc < VISION_CONFIDENCE_FLOOR:
                self._low_attention_since = None
                self._active_nudge = self._make_nudge(
                    "low_confidence", self.current_topic, att, vc
                )
                return dict(self._active_nudge)

            # Prune rolling window & append valid sample
            cutoff = now - self.rolling_window_sec
            while self._window and self._window[0][0] < cutoff:
                self._window.popleft()
            self._window.append((now, vec, att, vc))

            # Sustained attention-drop tracking (> 3.0s)
            if att < 0.55:
                if self._low_attention_since is None:
                    self._low_attention_since = now
                low_att_dur = now - self._low_attention_since
            else:
                self._low_attention_since = None
                low_att_dur = 0.0

            # Affect component scores
            hostility = float(vec[IDX_ANG] + vec[IDX_DIS])
            base_hostility = float(
                self._topic_baseline_vec[IDX_ANG] + self._topic_baseline_vec[IDX_DIS]
            )
            hostility_rise = hostility - base_hostility

            hesitation = float(vec[IDX_FEA] + vec[IDX_SUR] + vec[IDX_SAD])
            positive = float(vec[IDX_HAP])
            neg_total = float(vec[IDX_ANG] + vec[IDX_DIS] + vec[IDX_FEA])

            # 2) Evaluate prioritized tactical triggers
            if hostility >= 0.36 or (hostility_rise >= 0.15 and hostility >= 0.24):
                candidate_type = "frustration_spike"
            elif low_att_dur > self.attention_drop_seconds:
                candidate_type = "attention_drop"
            elif hesitation >= 0.42 and hostility < 0.36:
                candidate_type = "hesitation"
            elif positive >= 0.38 and att >= 0.70 and neg_total < 0.25:
                candidate_type = "receptive_window"
            else:
                candidate_type = "steady_engagement"

            curr_type = str(self._active_nudge.get("nudge_type", "low_confidence"))
            curr_prio = NUDGE_PRIORITIES.get(curr_type, 0)
            cand_prio = NUDGE_PRIORITIES.get(candidate_type, 0)
            elapsed_since_switch = now - self._last_nudge_switch_ts

            should_switch = False
            if candidate_type == curr_type:
                # Refresh telemetry numbers in-place on the active card
                self._active_nudge = self._make_nudge(
                    candidate_type, self.current_topic, att, vc
                )
            elif (
                curr_type == "low_confidence"
                or (curr_type == "steady_engagement" and cand_prio > 0)
                or (cand_prio > curr_prio)
                or (elapsed_since_switch >= self.cooldown_sec)
            ):
                should_switch = True

            if should_switch:
                self._active_nudge = self._make_nudge(
                    candidate_type, self.current_topic, att, vc
                )
                self._last_nudge_switch_ts = now
                if (
                    cand_prio > 0
                    and candidate_type != self._last_logged_nudge_type
                ):
                    self._last_logged_nudge_type = candidate_type
                    self._record_checkpoint_event(
                        event_kind="nudge_alert",
                        topic=self.current_topic,
                        curr_vec=vec,
                        confidence=vc,
                        nudge_type=candidate_type,
                        note=self.last_topic_note,
                    )

            return dict(self._active_nudge)

    def rolling_affect_summary(self) -> Dict[str, Union[float, str]]:
        """Computes rolling trend percentages for UI bars and NLG prompts."""
        with self._lock:
            if not self._window:
                vec = self._latest_vec
                att = self._latest_attention
                vc = self._latest_confidence
            else:
                vecs = np.stack([item[1] for item in self._window], axis=0)
                vec = np.mean(vecs, axis=0)
                att = float(np.mean([item[2] for item in self._window]))
                vc = float(np.mean([item[3] for item in self._window]))

            tension = float(np.clip(vec[IDX_ANG] + vec[IDX_DIS], 0.0, 1.0))
            hesitation = float(np.clip(vec[IDX_FEA] + vec[IDX_SUR] + vec[IDX_SAD], 0.0, 1.0))
            receptivity = float(np.clip(vec[IDX_HAP], 0.0, 1.0))
            dom_emotion = EMOTION_NAMES[int(np.argmax(vec))]
            return {
                "topic": self.current_topic,
                "note": self.last_topic_note,
                "nudge_type": str(self._active_nudge.get("nudge_type", "low_confidence")),
                "nudge_title": str(self._active_nudge.get("title", "")),
                "nudge_advice": str(self._active_nudge.get("advice", "")),
                "dominant_emotion": dom_emotion,
                "tension": tension,
                "hesitation": hesitation,
                "receptivity": receptivity,
                "attention_score": att,
                "visual_confidence": vc,
            }

    def active_nudge(self) -> Dict:
        with self._lock:
            return dict(self._active_nudge)

    def to_coaching_state(
        self, listing_price: float = 200.0, min_acceptable: float = 120.0
    ) -> Dict:
        """
        Exports Co-Pilot session data in the exact state schema consumed by
        `coaching_timeline_chart`, `compute_session_scorecard`, and `generate_coaching_recap`.
        """
        with self._lock:
            turns = len(self.meeting_events)
            lp = float(listing_price)
            ma = min(float(min_acceptable), lp)
            offers = list(self._checkpoint_offers)
            mentioned_prices = [p for p in offers if p is not None]
            latest_price = float(mentioned_prices[-1]) if mentioned_prices else lp

            price_hist = [lp]
            running_p = lp
            for off in offers:
                if off is not None:
                    running_p = float(off)
                price_hist.append(running_p)

            vc_list = (
                list(self._checkpoint_confidences)
                if self._checkpoint_confidences
                else list(self._sample_confidences)
            )
            return {
                "turn": turns,
                "listing_price": lp,
                "min_acceptable": ma,
                "seller_price": latest_price,
                "total_concessions_made": sum(
                    1
                    for ev in self.meeting_events
                    if ev.get("topic") in ("Price Pitched", "Terms/Timeline")
                ),
                "deal_made": any(
                    ev.get("topic") == "Closing"
                    and ev.get("nudge_type") == "receptive_window"
                    for ev in self.meeting_events
                ),
                "negotiation_over": False,
                "price_history": price_hist,
                "turn_buyer_offers": offers,
                "fused_emotion_history": list(self._checkpoint_affects),
                "bluff_history": [0.0] * turns,
                "vision_confidence_history": vc_list,
                "timeline_events": [dict(ev) for ev in self.meeting_events],
            }
