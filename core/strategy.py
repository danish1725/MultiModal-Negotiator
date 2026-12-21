"""
core/strategy.py
----------------
Domain-profile loader and RLNegotiationAgent backed by phase2_brain.zip.
Preserves the exact 24-dimensional observation vector expected by the trained PPO policy.
"""

import collections
import json
import logging
import os
from typing import Optional

import numpy as np

from core.constants import (
    ACTION_NAMES,
    EMOTION_NAMES,
    IDX_ANG,
    IDX_DIS,
    IDX_HAP,
    WA_INSULT_RATIO,
    WA_NEGATIVE_N,
    WA_NONSENSE_N,
    WA_PATIENCE_START,
    WA_REPEAT_N,
    WA_STALL_N,
)
from core.fusion import (
    VISION_CONFIDENCE_FLOOR,
    compute_event_delta,
    compute_incongruence_score,
    fuse_affect,
)
from core.nlg import NLPEngine, classify_intent, extract_price

logger = logging.getLogger(__name__)

PROFILES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "profiles.json")
DEFAULT_PROFILE_ID = "ecommerce_marketplace"


def load_profiles(path: str = PROFILES_PATH) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict) and data:
                return data
    except Exception as exc:
        logger.error("Failed to load profiles from %s: %s", path, exc)
    return {
        DEFAULT_PROFILE_ID: {
            "id": DEFAULT_PROFILE_ID,
            "label": "E-Commerce Marketplace",
            "role_framing": "You are a savvy online marketplace seller negotiating with a buyer.",
            "counterpart_label": "Buyer",
            "default_product": "Wireless Headphones",
            "default_listing_price": 200.0,
            "batna_floor_ratio": 0.60,
            "concession_scale": 1.0,
            "tone_policy": "Friendly, direct, and practical.",
            "coaching_hints": {},
        }
    }


def get_profile(profile_id: str) -> dict:
    profiles = load_profiles()
    if profile_id in profiles:
        return profiles[profile_id]
    logger.warning("Unknown profile %r; falling back to %r", profile_id, DEFAULT_PROFILE_ID)
    return profiles[next(iter(profiles))]


class RLNegotiationAgent:
    MAX_TURNS = 25

    def __init__(
        self,
        rl_model=None,
        profile_id: str = DEFAULT_PROFILE_ID,
        nlp_engine: Optional[NLPEngine] = None,
    ):
        self.rl_model = rl_model
        self.nlp = nlp_engine if nlp_engine is not None else NLPEngine()
        self.profile_id = profile_id
        self.profile = get_profile(profile_id)
        self.reset(
            listing_price=self.profile["default_listing_price"],
            min_acceptable=round(
                self.profile["default_listing_price"] * self.profile["batna_floor_ratio"], 2
            ),
            product_name=self.profile["default_product"],
            profile_id=profile_id,
        )

    def reset(
        self,
        listing_price: Optional[float] = None,
        min_acceptable: Optional[float] = None,
        product_name: Optional[str] = None,
        product_info: Optional[dict] = None,
        profile_id: Optional[str] = None,
    ):
        if profile_id is not None:
            self.profile_id = profile_id
            self.profile = get_profile(profile_id)

        lp = (
            float(listing_price)
            if listing_price is not None
            else float(self.profile["default_listing_price"])
        )
        ma = (
            float(min_acceptable)
            if min_acceptable is not None
            else round(lp * float(self.profile["batna_floor_ratio"]), 2)
        )
        # Guardrail: min_acceptable cannot exceed listing_price
        ma = min(ma, lp)

        self.product_name = product_name or self.profile.get("default_product", "Item")
        self.product_info = product_info or {}
        self.state = {
            "turn": 0,
            "profile_id": self.profile_id,
            "listing_price": lp,
            "seller_price": lp,
            "min_acceptable": ma,
            "buyer_price": None,
            "total_concessions_made": 0,
            "patience": WA_PATIENCE_START,
            "nonsense_streak": 0,
            "negative_streak": 0,
            "stall_turns": 0,
            "rounds_since_concession": 0,
            "last_buyer_price": None,
            "offer_history": collections.deque(maxlen=WA_REPEAT_N),
            "price_history": [lp],
            "negotiation_over": False,
            "deal_made": False,
            "walkaway_reason": None,
            "face_emotion_history": [],
            "fused_emotion_history": [],
            "bluff_history": [],
            "actions": [],
            "timeline_events": [],
            "vision_confidence_history": [],
            "turn_buyer_offers": [],
            "chat_history": [],
        }

    def _get_observation(self, emotion_vec: np.ndarray, bluff_prob: float) -> np.ndarray:
        """
        Constructs the exact 24-dimensional observation vector expected by phase2_brain.zip.
        DO NOT alter ordering, scaling, or dimensionality.
        """
        s = self.state
        norm = lambda x: float(np.clip(x / max(s["listing_price"], 1e-8), 0.0, 1.0))
        padded = np.zeros(5, dtype=np.float32)
        hist = [norm(p) for p in s["price_history"]]
        padded[: min(5, len(hist))] = hist[-5:]

        current_buyer = (
            s["buyer_price"]
            if s["buyer_price"] is not None
            else (s["listing_price"] * 0.55)
        )
        gap_norm = norm(s["seller_price"] - current_buyer)
        turn_norm = min(float(s["turn"]) / self.MAX_TURNS, 1.0)
        patience_norm = float(np.clip(s["patience"] / WA_PATIENCE_START, 0.0, 1.0))
        product_score = float(
            np.clip(np.log10(max(s["listing_price"], 1.0)) / np.log10(5000.0), 0.0, 1.0)
        )

        obs = np.concatenate(
            [
                [norm(s["seller_price"])],
                [turn_norm],
                emotion_vec,
                padded,
                [gap_norm],
                [patience_norm],
                [0.5],
                [min(s["rounds_since_concession"] / 5.0, 1.0)],
                [min(s["total_concessions_made"] / 6.0, 1.0)],
                [float(np.clip(bluff_prob, 0.0, 1.0))],
                [min(s["nonsense_streak"] / WA_NONSENSE_N, 1.0)],
                [min(s["stall_turns"] / WA_STALL_N, 1.0)],
                [min(s["negative_streak"] / WA_NEGATIVE_N, 1.0)],
                [product_score],
            ]
        ).astype(np.float32)
        return obs

    def _check_walkaway(self, buyer_offered: Optional[float], face_vec: np.ndarray):
        s = self.state
        lp = s["listing_price"]

        if s["turn"] >= self.MAX_TURNS:
            return True, f"Maximum turns reached ({self.MAX_TURNS}) without agreement."

        if buyer_offered is not None and buyer_offered < lp * WA_INSULT_RATIO:
            return True, f"${buyer_offered:.0f} is below 30% of asking price."

        hist = list(s["offer_history"])
        if (
            buyer_offered is not None
            and len(hist) >= WA_REPEAT_N
            and all(abs(p - buyer_offered) < 1.0 for p in hist[-WA_REPEAT_N:])
        ):
            return True, f"Same offer repeated {WA_REPEAT_N}× in a row."

        if s["nonsense_streak"] >= WA_NONSENSE_N:
            return True, f"No real offer in {WA_NONSENSE_N} consecutive turns."

        if s["patience"] <= 0:
            return True, "Patience exhausted — no progress."

        if s["negative_streak"] >= WA_NEGATIVE_N:
            return True, f"Sustained negative emotion for {WA_NEGATIVE_N} turns."

        if s["stall_turns"] >= WA_STALL_N:
            return True, f"Buyer price stalled for {WA_STALL_N} turns."

        return False, None

    def _fallback_action(
        self,
        face_vec: np.ndarray,
        fused_vec: np.ndarray,
        bluff_score: float,
        intent: str,
        gap: float,
    ) -> int:
        if intent == "greeting":
            return 0
        if intent == "accept" or gap <= 0.01:
            return 4
        if bluff_score > 0.45 or intent == "question":
            return 5
        if face_vec[IDX_HAP] > 0.45 and gap < 0.08:
            return 4
        conc = self.state["total_concessions_made"]
        if gap > 0.30:
            return 2 if conc < 2 else 3
        if gap > 0.15:
            return 1 if conc < 3 else 0
        return 0

    def _build_rationale(
        self,
        action: int,
        policy_source: str,
        guardrail_note: Optional[str],
        buyer_offered: Optional[float],
        sp_before: float,
        sp_after: float,
        fused_vec: np.ndarray,
        bluff_score: float,
        walkaway_reason: Optional[str],
        deescalation_note: Optional[str] = None,
        active_modality: str = "multimodal",
    ) -> str:
        s = self.state
        action_name = ACTION_NAMES.get(action, "stay_firm")
        dom_mood = EMOTION_NAMES[int(np.argmax(fused_vec))]
        offer_txt = f"${buyer_offered:.0f}" if buyer_offered is not None else "no explicit price"
        deesc_suffix = f" [{deescalation_note}]" if deescalation_note else ""
        mod_tag = "text-only" if active_modality == "text_only_fallback" else "multimodal"

        if action == 4:
            return (
                f"Accepted deal at ${sp_after:.2f}: buyer offer ({offer_txt}) met or exceeded "
                f"target/BATNA floor (${s['min_acceptable']:.2f})."
            )
        if action == 6:
            why = walkaway_reason or "Walk-away policy triggered to protect BATNA."
            return f"Walked away ({policy_source}): {why}"
        if action == 5:
            return (
                f"Called bluff / defended value at ${sp_after:.2f} ({policy_source}): "
                f"incongruence {bluff_score:.0%} with {dom_mood.lower()} {mod_tag} mood on {offer_txt}.{deesc_suffix}"
            )
        if action in (1, 2, 3):
            drop = sp_before - sp_after
            floor_note = (
                f" Clamped at BATNA floor (${s['min_acceptable']:.2f})."
                if abs(sp_after - s["min_acceptable"]) < 1e-2 and drop < (sp_before * 0.01)
                else ""
            )
            return (
                f"Selected {action_name} (${sp_before:.2f} -> ${sp_after:.2f}, {policy_source}) "
                f"under '{self.profile['label']}' concession scale ({self.profile.get('concession_scale', 1.0)}x) "
                f"in response to {offer_txt} ({dom_mood.lower()} {mod_tag} mood).{floor_note}{deesc_suffix}"
            )

        note_s = f" [{guardrail_note}]" if guardrail_note else ""
        return (
            f"Held firm at ${sp_after:.2f} ({policy_source}) facing {offer_txt} "
            f"({mod_tag} mood: {dom_mood.lower()}, incongruence: {bluff_score:.0%}).{note_s}{deesc_suffix}"
        )

    def process_message(
        self,
        user_message: str,
        face_vec: np.ndarray,
        fused_vec: np.ndarray,
        bluff_score: float = 0.0,
        vision_confidence: float = 1.0,
        privacy_mode: bool = False,
        text_vec: Optional[np.ndarray] = None,
    ) -> dict:
        s = self.state
        face_arr = np.asarray(face_vec, dtype="float32")
        vc = float(np.clip(vision_confidence, 0.0, 1.0))

        # Uncertainty-aware multimodal fusion & confidence-scaled incongruence
        if text_vec is not None:
            fusion = fuse_affect(
                face_arr, text_vec, vision_confidence=vc, privacy_mode=privacy_mode
            )
            fused_arr = fusion["fused_vec"]
            w_vis, w_text = fusion["w_vis"], fusion["w_text"]
            active_modality = fusion["active_modality"]
            effective_bluff = compute_incongruence_score(
                face_arr, text_vec, vision_confidence=vc, privacy_mode=privacy_mode
            )
        elif privacy_mode or vc < VISION_CONFIDENCE_FLOOR:
            fusion = fuse_affect(
                face_arr, fused_vec, vision_confidence=vc, privacy_mode=privacy_mode
            )
            fused_arr = fusion["fused_vec"]
            w_vis, w_text = fusion["w_vis"], fusion["w_text"]
            active_modality = fusion["active_modality"]
            effective_bluff = (
                0.0
                if (privacy_mode or vc <= 0.0)
                else float(
                    np.clip(
                        bluff_score
                        * (((vc / VISION_CONFIDENCE_FLOOR) ** 2) * VISION_CONFIDENCE_FLOOR),
                        0.0,
                        1.0,
                    )
                )
            )
        else:
            fused_arr = np.asarray(fused_vec, dtype="float32")
            w_vis = float(0.65 * vc)
            w_text = float(1.0 - w_vis)
            active_modality = "multimodal"
            effective_bluff = float(np.clip(bluff_score * vc, 0.0, 1.0))

        if s["negotiation_over"]:
            terminal_action = "accept_deal" if s.get("deal_made") else "walk_away"
            return {
                "response": "The negotiation has ended.",
                "action_name": terminal_action,
                "decision_rationale": "Negotiation session is already concluded.",
                "coaching_hint": (self.profile.get("coaching_hints") or {}).get(terminal_action, ""),
                "nlg_model": self.nlp.model,
                "nlg_mode": self.nlp.last_nlg_mode,
                "last_nlg_mode": self.nlp.last_nlg_mode,
                "nlg_error": self.nlp.last_nlg_error,
                "agreed_price": s["seller_price"] if s.get("deal_made") else None,
                "face_vec": face_arr.tolist(),
                "fused_vec": fused_arr.tolist(),
                "bluff_score": effective_bluff,
                "w_vis": w_vis,
                "w_text": w_text,
                "active_modality": active_modality,
                "latest_event": s["timeline_events"][-1] if s["timeline_events"] else None,
                "walkaway": not s.get("deal_made"),
                "deal_made": s.get("deal_made", False),
                "reason": s["walkaway_reason"],
                "patience": s["patience"],
                "is_bluff": False,
            }

        prev_fused = (
            np.asarray(s["fused_emotion_history"][-1], dtype="float32")
            if s["fused_emotion_history"]
            else None
        )
        prev_action = s["actions"][-1] if s["actions"] else None
        prev_offer = s["last_buyer_price"]

        s["turn"] += 1
        s["face_emotion_history"].append(face_arr.tolist())
        s["fused_emotion_history"].append(fused_arr.tolist())
        s["bluff_history"].append(effective_bluff)
        s["vision_confidence_history"].append(0.0 if privacy_mode else vc)

        intent = classify_intent(user_message, client=self.nlp.client, model=self.nlp.model)
        buyer_offered = extract_price(user_message)
        s["turn_buyer_offers"].append(buyer_offered)

        event_record = compute_event_delta(
            prev_affect_vec=prev_fused,
            curr_affect_vec=fused_arr,
            last_offer=prev_offer if prev_offer is not None else buyer_offered,
            last_action=prev_action,
            turn=s["turn"],
        )
        s["timeline_events"].append(event_record)

        if buyer_offered is not None:
            s["offer_history"].append(buyer_offered)
            s["buyer_price"] = buyer_offered
            s["last_buyer_price"] = buyer_offered
            s["nonsense_streak"] = 0
        else:
            if s["buyer_price"] is None:
                s["buyer_price"] = s["listing_price"] * 0.55
            if intent in ("general", "reject") and effective_bluff < 0.2:
                s["nonsense_streak"] += 1
            else:
                s["nonsense_streak"] = 0

        # Use fused affect when camera is suppressed, else facial affect
        streak_vec = fused_arr if active_modality == "text_only_fallback" else face_arr
        s["negative_streak"] = (
            s["negative_streak"] + 1
            if (streak_vec[IDX_ANG] + streak_vec[IDX_DIS]) > 0.35
            else 0
        )
        if (
            s["last_buyer_price"] is not None
            and buyer_offered is not None
            and len(s["offer_history"]) > 1
        ):
            prev = list(s["offer_history"])[-2]
            s["stall_turns"] = s["stall_turns"] + 1 if abs(buyer_offered - prev) < 1.0 else 0
        else:
            s["stall_turns"] = 0

        gap = (s["seller_price"] - s["buyer_price"]) / max(s["listing_price"], 1e-8)
        if gap > 0.25:
            s["patience"] -= 2
        elif gap > 0.10:
            s["patience"] -= 1
        if streak_vec[IDX_HAP] > 0.35 and gap < 0.12:
            s["patience"] = min(s["patience"] + 1, WA_PATIENCE_START)

        should_walk, reason = self._check_walkaway(buyer_offered, streak_vec)

        # Strategy Selection
        deal_reached = False
        policy_source = "rule guardrail"
        guardrail_note = None

        if (
            buyer_offered is not None
            and buyer_offered >= s["seller_price"]
            and buyer_offered >= s["min_acceptable"]
        ):
            action = 4
            deal_reached = True
            policy_source = "closing rule"
        elif should_walk:
            action = 6
            s["negotiation_over"] = True
            s["walkaway_reason"] = reason
            policy_source = "walk-away guardrail"
        elif self.rl_model is not None:
            policy_source = "PPO RL policy"
            obs = self._get_observation(fused_arr, effective_bluff)
            action = int(self.rl_model.predict(obs, deterministic=True)[0])

            if action == 4:
                if (
                    s["last_buyer_price"] is None
                    or s["buyer_price"] is None
                    or s["buyer_price"] < s["min_acceptable"]
                ):
                    action = 0
                    guardrail_note = "BATNA floor blocked premature acceptance"
                else:
                    deal_reached = True

            if (
                intent in ("greeting", "general", "question")
                and buyer_offered is None
                and action in (1, 2, 3, 4)
            ):
                action = 0
                deal_reached = False
                guardrail_note = "Held anchor on non-offer turn"

            if s["turn"] <= 2 and action in (1, 2, 4):
                action = 0
                deal_reached = False
                guardrail_note = "Early-turn anchor protection"

            if action == 6:
                s["negotiation_over"] = True
                reason = reason or "RL policy opted to walk away to protect BATNA."
                s["walkaway_reason"] = reason
        else:
            policy_source = "heuristic fallback"
            action = self._fallback_action(
                streak_vec, fused_arr, effective_bluff, intent, gap
            )
            if action == 4:
                if (
                    s["last_buyer_price"] is None
                    or s["buyer_price"] is None
                    or s["buyer_price"] < s["min_acceptable"]
                ):
                    action = 0
                    guardrail_note = "BATNA floor blocked sub-floor acceptance"
                else:
                    deal_reached = True

            if (
                intent in ("greeting", "general", "question")
                and buyer_offered is None
                and action in (1, 2, 3, 4)
            ):
                action = 0
                deal_reached = False
                guardrail_note = "Held anchor on non-offer turn"

        # Event-aligned frustration-spike soft de-escalation (strictly respecting BATNA)
        deescalation_hint = ""
        deescalation_note = None
        if (
            event_record["frustration_spike"]
            and bool(self.profile.get("allow_soft_deescalation", True))
            and not s["negotiation_over"]
            and action not in (4, 6)
        ):
            deescalation_hint = self.profile.get(
                "deescalation_hint",
                "Acknowledge frustration empathetically and soften tone without breaching BATNA.",
            )
            if action in (0, 5) and s["seller_price"] > s["min_acceptable"]:
                action = 3  # Gentle BATNA-clamped counter_offer micro-concession
                deescalation_note = (
                    f"Frustration spike ({event_record['neg_delta']:+.2f} neg affect after "
                    f"{event_record['trigger_action']}): applied soft de-escalation above BATNA"
                )
            else:
                deescalation_note = (
                    f"Frustration spike ({event_record['neg_delta']:+.2f} neg affect after "
                    f"{event_record['trigger_action']}): applied empathetic de-escalation tone"
                )

        sp_before = s["seller_price"]
        sp = sp_before
        scale = float(self.profile.get("concession_scale", 1.0))

        if action == 1:
            sp = max(sp * (1.0 - 0.04 * scale), s["min_acceptable"])
            s["total_concessions_made"] += 1
            s["rounds_since_concession"] = 0
        elif action == 2:
            sp = max(sp * (1.0 - 0.10 * scale), s["min_acceptable"])
            s["total_concessions_made"] += 1
            s["rounds_since_concession"] = 0
        elif action == 3:
            sp = max(sp * (1.0 - 0.015 * scale), s["min_acceptable"])
            s["total_concessions_made"] += 1
            s["rounds_since_concession"] = 0
        elif action == 4 or deal_reached:
            action = 4
            if s["last_buyer_price"] is not None and s["last_buyer_price"] >= s["min_acceptable"]:
                sp = max(float(s["last_buyer_price"]), s["min_acceptable"])
            else:
                sp = max(sp, s["min_acceptable"])
            s["deal_made"] = True
            s["negotiation_over"] = True
            s["rounds_since_concession"] += 1
        else:
            sp = max(sp, s["min_acceptable"])
            s["rounds_since_concession"] = s.get("rounds_since_concession", 0) + 1

        s["seller_price"] = sp
        s["price_history"].append(sp)

        decision_rationale = self._build_rationale(
            action=action,
            policy_source=policy_source,
            guardrail_note=guardrail_note,
            buyer_offered=buyer_offered,
            sp_before=sp_before,
            sp_after=sp,
            fused_vec=fused_arr,
            bluff_score=effective_bluff,
            walkaway_reason=reason,
            deescalation_note=deescalation_note,
            active_modality=active_modality,
        )
        action_name = ACTION_NAMES.get(action, "stay_firm")
        base_coaching = (self.profile.get("coaching_hints") or {}).get(action_name, "")
        coaching_hint = (
            f"{deescalation_hint} ({base_coaching})"
            if (deescalation_hint and base_coaching)
            else (deescalation_hint or base_coaching)
        )

        recent_history = list(s["chat_history"][-6:])
        response = self.nlp.generate(
            action,
            face_arr,
            fused_arr,
            sp,
            {
                "user_message": user_message,
                "recent_history": recent_history,
                "turn": s["turn"],
                "product_name": self.product_name,
                "intent": intent,
                "buyer_offered": buyer_offered,
                "listing_price": s["listing_price"],
                "concessions_made": s["total_concessions_made"],
                "key_features": self.product_info.get("key_features", []),
                "description": self.product_info.get("description", ""),
                "profile": self.profile,
                "decision_rationale": decision_rationale,
                "active_modality": active_modality,
                "deescalation_hint": deescalation_hint,
            },
        )
        s["chat_history"].append({"role": "user", "text": str(user_message)})
        s["chat_history"].append({"role": "assistant", "text": str(response)})
        s["actions"].append(action)

        return {
            "response": response,
            "action_name": action_name,
            "decision_rationale": decision_rationale,
            "coaching_hint": coaching_hint,
            "nlg_model": self.nlp.model,
            "nlg_mode": self.nlp.last_nlg_mode,
            "last_nlg_mode": self.nlp.last_nlg_mode,
            "nlg_error": self.nlp.last_nlg_error,
            "agreed_price": sp if s.get("deal_made") else None,
            "face_vec": face_arr.tolist(),
            "fused_vec": fused_arr.tolist(),
            "bluff_score": effective_bluff,
            "w_vis": w_vis,
            "w_text": w_text,
            "active_modality": active_modality,
            "latest_event": event_record,
            "walkaway": action == 6,
            "deal_made": s.get("deal_made", False),
            "reason": reason if action == 6 else None,
            "patience": s["patience"],
            "is_bluff": action == 5 and effective_bluff > 0.45,
        }


def compute_session_scorecard(state: dict) -> dict:
    """Computes structured KPIs for the Post-Session Coaching & Timeline dashboard."""
    turns = int(state.get("turn", 0))
    if state.get("deal_made"):
        deal_status = "Deal Closed"
    elif state.get("negotiation_over"):
        deal_status = "Walked Away"
    elif turns > 0:
        deal_status = "In Progress"
    else:
        deal_status = "Not Started"

    lp = float(state.get("listing_price", 0.0))
    ma = float(state.get("min_acceptable", 0.0))
    fp = float(state.get("seller_price", lp))
    margin_above_batna = fp - ma
    negotiable_band = max(lp - ma, 1e-8)
    batna_retention_pct = float(np.clip((margin_above_batna / negotiable_band) * 100.0, 0.0, 100.0))
    discount_pct = float(np.clip(((lp - fp) / max(lp, 1e-8)) * 100.0, 0.0, 100.0))

    vc_hist = state.get("vision_confidence_history") or []
    avg_vc = float(np.mean(vc_hist)) if vc_hist else 0.0

    events = state.get("timeline_events") or []
    frustration_spikes = sum(1 for ev in events if ev.get("frustration_spike"))
    bluff_alerts = sum(1 for b in (state.get("bluff_history") or []) if float(b) > 0.45)

    return {
        "turns": turns,
        "deal_status": deal_status,
        "listing_price": lp,
        "min_acceptable": ma,
        "final_price": fp,
        "margin_above_batna": margin_above_batna,
        "batna_retention_pct": batna_retention_pct,
        "discount_pct": discount_pct,
        "total_concessions": int(state.get("total_concessions_made", 0)),
        "avg_visual_confidence": avg_vc,
        "frustration_spikes": frustration_spikes,
        "bluff_alerts": bluff_alerts,
    }
