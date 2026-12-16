"""
core/nlg.py
-----------
Intent classification, price extraction, and profile-aware NLG powered by
the google-genai SDK (Gemini 2.5 Flash) with deterministic offline fallbacks.
"""

import logging
import os
import re
from typing import Optional

import numpy as np
from dotenv import load_dotenv

from core.constants import ACTION_NAMES, EMOTION_NAMES

load_dotenv()
logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
VALID_INTENTS = ("greeting", "question", "price_offer", "accept", "reject", "general")


def _build_genai_client(api_key: Optional[str] = None):
    key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        return None
    try:
        from google import genai

        return genai.Client(api_key=key)
    except Exception as exc:
        logger.warning("Unable to initialize google-genai Client: %s", exc)
        return None


_UNSET = object()


def classify_intent(
    text: str,
    client=_UNSET,
    model: str = DEFAULT_GEMINI_MODEL,
) -> str:
    if not text or not text.strip():
        return "general"

    active_client = _build_genai_client() if client is _UNSET else client
    if active_client is None:
        return "general"

    try:
        prompt = (
            "Classify into exactly one of "
            "[greeting,question,price_offer,accept,reject,general]. "
            f'Message: "{text}". Reply with ONLY the intent word.'
        )
        resp = active_client.models.generate_content(model=model, contents=prompt)
        raw_text = getattr(resp, "text", None) or ""
        intent = raw_text.strip().lower()
        return intent if intent in VALID_INTENTS else "general"
    except Exception as exc:
        logger.warning("Gemini classify_intent fallback to 'general': %s", exc)
        return "general"


def extract_price(text: str) -> Optional[float]:
    if not text:
        return None
    patterns = [
        r"\$\s*([\d,]+(?:\.\d+)?)",
        r"([\d,]+(?:\.\d+)?)\s*\$",
        r"([\d,]+(?:\.\d+)?)\s*(?:dollars?|bucks?)",
        r"(?:offer|pay|take|give|do|about|for|at)\s+(?:only\s+)?\$?\s*([\d,]+(?:\.\d+)?)",
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            raw = m.group(1).replace(",", "").strip()
            try:
                val = float(raw)
                if val > 0:
                    return val
            except ValueError:
                continue
    return None


class NLPEngine:
    def __init__(self, api_key: Optional[str] = None, model: str = DEFAULT_GEMINI_MODEL):
        self.model = model
        self.client = _build_genai_client(api_key=api_key)

    def generate(
        self,
        action: int,
        face_vec: np.ndarray,
        fused_vec: np.ndarray,
        sp: float,
        ctx: dict,
    ) -> str:
        name = ACTION_NAMES.get(action, "stay_firm")
        product = ctx.get("product_name", "the item")
        lp = ctx.get("listing_price", sp)
        offered = ctx.get("buyer_offered")
        intent = ctx.get("intent", "general")
        feats = ctx.get("key_features", [])
        desc = ctx.get("description", "")
        profile = ctx.get("profile") or {}
        rationale = ctx.get("decision_rationale", "")
        active_modality = ctx.get("active_modality", "multimodal")
        deescalation_hint = ctx.get("deescalation_hint", "")

        role_framing = profile.get(
            "role_framing",
            "You are a professional seller negotiating directly with a buyer.",
        )
        counterpart = profile.get("counterpart_label", "Buyer")
        tone_policy = profile.get("tone_policy", "Professional, concise, and natural.")
        coaching_hint = (profile.get("coaching_hints") or {}).get(name, "")

        face_dom = EMOTION_NAMES[int(np.argmax(face_vec))]
        fused_dom = EMOTION_NAMES[int(np.argmax(fused_vec))]
        feat_s = (
            f"Features: {', '.join(feats[:3])}."
            if feats
            else (desc[:80] if desc else "")
        )
        off_s = f"${offered:.0f}" if offered is not None else "none"
        if active_modality == "text_only_fallback":
            affect_s = (
                f"{counterpart} text sentiment: {fused_dom} "
                "(vision disabled/low-confidence; do not reference facial expressions)."
            )
        else:
            affect_s = (
                f"{counterpart} facial expression: {face_dom}, "
                f"overall fused mood: {fused_dom}."
            )
        deesc_s = (
            f"De-escalation guidance: {deescalation_hint} "
            if deescalation_hint
            else ""
        )

        if self.client is not None:
            try:
                prompt = (
                    f"{role_framing} "
                    f'Item/Offer: "{product}" (listed at ${lp:.0f}). '
                    f"Tone policy: {tone_policy} "
                    f"{counterpart} intent: {intent}. {counterpart} offer: {off_s}. "
                    f"{affect_s} "
                    f"Chosen negotiation move: {name}. "
                    f"Reason for move: {rationale} "
                    f"Tactical guidance: {coaching_hint} "
                    f"{deesc_s}"
                    f"Your current target price: ${sp:.0f}. {feat_s} "
                    f"Respond in 1-2 conversational sentences directly to the {counterpart.lower()}. "
                    "Do not include markdown or quotes."
                )
                res = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                )
                res_text = getattr(res, "text", None)
                if res_text:
                    return res_text.strip().replace('"', "")
            except Exception as exc:
                logger.warning("NLPEngine Gemini fallback triggered: %s", exc)

        return self._fallback_template(
            action, sp, product, profile, deescalation_hint=deescalation_hint
        )

    @staticmethod
    def _fallback_template(
        action: int,
        sp: float,
        product: str,
        profile: dict,
        deescalation_hint: str = "",
    ) -> str:
        pid = profile.get("id", "ecommerce_marketplace")
        empathy_prefix = (
            "I hear your concern and want to be fair— "
            if deescalation_hint and action not in (4, 6)
            else ""
        )
        if action == 4:
            if pid == "b2b_procurement":
                return f"Agreed at ${sp:.0f} for {product}. Let's proceed with purchase-order confirmation."
            if pid == "sales_training":
                return f"Glad we found alignment at ${sp:.0f} for {product}. Let's get your onboarding scheduled!"
            return f"Deal! I accept ${sp:.0f} for {product}. Pleasure doing business with you!"
        if action == 6:
            if pid == "b2b_procurement":
                return "We cannot meet terms below our commercial threshold today, so we will respectfully pass."
            if pid == "sales_training":
                return "It sounds like timing and budget aren't aligned right now, so let's pause here and reconnect later."
            return "I don't think we can find a mutually agreeable price today. I will have to pass."
        if action == 5:
            return f"{empathy_prefix}I hear your pushback, but given the value of {product}, my price stands firm at ${sp:.0f}."
        if action in (1, 2, 3):
            return f"{empathy_prefix}To help us move forward on {product}, I can adjust my offer to ${sp:.0f}."
        return f"{empathy_prefix}For {product}, I'm holding at ${sp:.0f}."

    def generate_coaching_recap(
        self,
        state: dict,
        profile: Optional[dict] = None,
        product_name: str = "the item",
    ) -> str:
        """
        Generates a 3-takeaway actionable post-session coaching recap via Gemini,
        falling back cleanly to a data-grounded rule-based summary if offline.
        """
        prof = profile or {}
        turns = int(state.get("turn", 0))
        lp = float(state.get("listing_price", 0.0))
        ma = float(state.get("min_acceptable", 0.0))
        fp = float(state.get("seller_price", lp))
        concessions = int(state.get("total_concessions_made", 0))
        deal_made = bool(state.get("deal_made", False))
        neg_over = bool(state.get("negotiation_over", False))
        status = (
            "Deal Closed"
            if deal_made
            else ("Walked Away" if neg_over else "In Progress")
        )
        vc_hist = state.get("vision_confidence_history") or []
        avg_vc = float(np.mean(vc_hist)) if vc_hist else 0.0
        events = state.get("timeline_events") or []
        spikes = [ev for ev in events if ev.get("frustration_spike")]
        bluffs = sum(1 for b in (state.get("bluff_history") or []) if float(b) > 0.45)

        if self.client is not None and turns > 0:
            try:
                event_summary = "; ".join(
                    f"Turn {ev.get('turn')}: {ev.get('event_note')}"
                    for ev in events[-6:]
                )
                prompt = (
                    f"You are an expert negotiation coach reviewing a '{prof.get('label', 'Negotiation')}' session "
                    f'for "{product_name}". '
                    f"Status: {status} after {turns} turns. Listing target: ${lp:.2f}, "
                    f"BATNA floor: ${ma:.2f}, final/current price: ${fp:.2f}. "
                    f"Total concessions: {concessions}. Frustration spikes: {len(spikes)}. "
                    f"Incongruence/bluff alerts: {bluffs}. Avg visual confidence: {avg_vc:.0%}. "
                    f"Recent timeline events: {event_summary or 'None'}. "
                    "Provide exactly 3 concise, numbered actionable takeaways (1., 2., 3.) "
                    "covering price/margin discipline, emotional/de-escalation timing, and tactical closing."
                )
                res = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                )
                res_text = getattr(res, "text", None)
                if res_text and res_text.strip():
                    return res_text.strip()
            except Exception as exc:
                logger.warning("Gemini coaching recap fallback triggered: %s", exc)

        return self._fallback_coaching_recap(
            turns=turns,
            status=status,
            lp=lp,
            ma=ma,
            fp=fp,
            concessions=concessions,
            spike_count=len(spikes),
            bluff_count=bluffs,
            avg_vc=avg_vc,
            profile_label=prof.get("label", "Negotiation"),
        )

    @staticmethod
    def _fallback_coaching_recap(
        turns: int,
        status: str,
        lp: float,
        ma: float,
        fp: float,
        concessions: int,
        spike_count: int,
        bluff_count: int,
        avg_vc: float,
        profile_label: str,
    ) -> str:
        if turns == 0:
            return (
                "1. **Establish Your Anchor:** Start the negotiation with a clear value statement around your listing target.\n"
                "2. **Watch Post-Move Affect Shifts:** Monitor whether firm anchors trigger frustration spikes before conceding.\n"
                "3. **Protect Your BATNA Floor:** Trade any price movement for concrete counterpart commitment."
            )

        margin_retained = fp - ma
        band = max(lp - ma, 1e-8)
        retention_pct = max(0.0, min(100.0, (margin_retained / band) * 100.0))

        t1 = (
            f"1. **Margin & BATNA Discipline ({status}):** Position stands at **${fp:.2f}** "
            f"(target ${lp:.2f}, BATNA ${ma:.2f}), retaining **{retention_pct:.0f}%** of your negotiable margin "
            f"across {concessions} concession(s). Pace future drops in smaller increments as you approach ${ma:.2f}."
        )
        if spike_count > 0:
            t2 = (
                f"2. **De-escalation Timing:** Detected **{spike_count} frustration spike(s)** right after firm moves. "
                "Pair firm price anchors with non-monetary value framing or micro-concessions earlier to prevent stall-outs."
            )
        elif bluff_count > 0:
            t2 = (
                f"2. **Incongruence Awareness:** Flagged **{bluff_count} high-incongruence turn(s)** where hostile text diverged from calm facial cues. "
                "Holding firm rather than panic-discounting preserved key leverage."
            )
        else:
            t2 = (
                "2. **Emotional Pacing:** Counterpart affect stayed controlled without sharp frustration spikes. "
                "You have room to test value-based anchors before offering further concessions."
            )

        modality_note = (
            f"Visual confidence averaged **{avg_vc:.0%}**—keep leveraging multimodal gaze and facial cues."
            if avg_vc >= 0.25
            else "Session ran primarily in **Text-Only / Low-Vision mode**—lean on explicit diagnostic questions to surface counterpart constraints."
        )
        t3 = (
            f"3. **{profile_label} Closing Tactic:** {modality_note} "
            "Tie any final concession directly to an immediate close condition."
        )
        return f"{t1}\n{t2}\n{t3}"

    def generate_live_suggestion(
        self,
        topic: str,
        affect_summary: dict,
        profile: Optional[dict] = None,
        product_name: str = "the proposal",
    ) -> str:
        """
        Generates a real-time 'What to Say Next' spoken line for Live Call Co-Pilot Mode
        using Gemini 2.5 Flash, with a fast rule-based fallback when offline.
        """
        prof = profile or {}
        clean_topic = (topic or affect_summary.get("topic") or "General").strip()
        nudge_type = str(affect_summary.get("nudge_type", "steady_engagement"))
        dom_emo = str(affect_summary.get("dominant_emotion", "Neutral"))
        att_pct = float(affect_summary.get("attention_score", 0.0)) * 100.0
        vc_pct = float(affect_summary.get("visual_confidence", 0.0)) * 100.0
        note = str(affect_summary.get("note", "")).strip()
        advice = str(affect_summary.get("nudge_advice", "")).strip()

        if self.client is not None:
            try:
                note_clause = f' User context note: "{note}".' if note else ""
                prompt = (
                    f"{prof.get('role_framing', 'You are a skilled negotiator on a live video call.')} "
                    f'Deal/Product: "{product_name}". Tone policy: {prof.get("tone_policy", "Consultative and concise.")} '
                    f"Current call stage: {clean_topic}.{note_clause} "
                    f"Counterparty non-verbal summary: dominant mood={dom_emo}, attention={att_pct:.0f}%, "
                    f"visual confidence={vc_pct:.0f}%, active co-pilot alert={nudge_type}. "
                    f"Tactical goal: {advice} "
                    "Write 1-2 natural, ready-to-speak sentences the user can say out loud right now. "
                    "Do not include markdown or quotation marks."
                )
                res = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                )
                res_text = getattr(res, "text", None)
                if res_text and res_text.strip():
                    return res_text.strip().replace('"', "")
            except Exception as exc:
                logger.warning("Gemini live suggestion fallback triggered: %s", exc)

        return self._fallback_live_suggestion(
            topic=clean_topic,
            nudge_type=nudge_type,
            note=note,
            product_name=product_name,
        )

    @staticmethod
    def _fallback_live_suggestion(
        topic: str,
        nudge_type: str,
        note: str,
        product_name: str,
    ) -> str:
        ctx_ref = f" ({note})" if note else ""
        if nudge_type == "frustration_spike":
            return (
                f"I want to make sure {product_name} genuinely works within your constraints{ctx_ref}—"
                f"before locking numbers on {topic.lower()}, which part of the structure feels tightest on your side?"
            )
        if nudge_type == "attention_drop":
            return (
                f"To keep this super focused on what matters most to your team{ctx_ref}: "
                f"if we align on {topic.lower()} today, what is the single #1 outcome you need from {product_name}?"
            )
        if nudge_type == "hesitation":
            return (
                f"It makes complete sense to scrutinize {topic.lower()}{ctx_ref}—"
                f"would walking through our concrete deliverables and SLA guarantees on {product_name} help give you confidence here?"
            )
        if nudge_type == "receptive_window":
            return (
                f"It sounds like we have strong alignment on {topic.lower()} for {product_name}{ctx_ref}—"
                "shall we go ahead and lock in these terms so we can kick off next steps?"
            )
        if nudge_type == "low_confidence":
            return (
                f"As we review {topic.lower()} for {product_name}{ctx_ref}, "
                "how does this structure line up with your current priorities and timeline?"
            )
        return (
            f"Looking at {topic.lower()} for {product_name}{ctx_ref}, "
            "what adjustments, if any, would help you feel comfortable moving forward today?"
        )
