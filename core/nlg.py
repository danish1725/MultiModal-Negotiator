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


def classify_intent(
    text: str,
    client=None,
    model: str = DEFAULT_GEMINI_MODEL,
) -> str:
    if not text or not text.strip():
        return "general"

    active_client = client if client is not None else _build_genai_client()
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

        if self.client is not None:
            try:
                prompt = (
                    f"{role_framing} "
                    f'Item/Offer: "{product}" (listed at ${lp:.0f}). '
                    f"Tone policy: {tone_policy} "
                    f"{counterpart} intent: {intent}. {counterpart} offer: {off_s}. "
                    f"{counterpart} facial expression: {face_dom}, overall fused mood: {fused_dom}. "
                    f"Chosen negotiation move: {name}. "
                    f"Reason for move: {rationale} "
                    f"Tactical guidance: {coaching_hint} "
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

        return self._fallback_template(action, sp, product, profile)

    @staticmethod
    def _fallback_template(action: int, sp: float, product: str, profile: dict) -> str:
        pid = profile.get("id", "ecommerce_marketplace")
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
            return f"I hear your pushback, but given the value of {product}, my price stands firm at ${sp:.0f}."
        if action in (1, 2, 3):
            return f"To help us move forward on {product}, I can adjust my offer to ${sp:.0f}."
        return f"For {product}, I'm holding at ${sp:.0f}."
