"""
core/nlg.py
-----------
Intent classification, price extraction, and profile-aware NLG powered by
the google-genai SDK (configurable via GEMINI_MODEL) with deterministic offline fallbacks.
"""

import logging
import os
import re
from typing import Optional

import numpy as np
from dotenv import load_dotenv

from core.constants import ACTION_NAMES, EMOTION_NAMES, GEMINI_MODEL

load_dotenv()
logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = GEMINI_MODEL
VALID_INTENTS = ("greeting", "question", "price_offer", "accept", "reject", "general")
_PLACEHOLDER_KEYS = {"", "your_gemini_api_key_here", "your_api_key_here"}
_CLIENT_DISABLED_MODELS: dict[int, dict[str, str]] = {}


def _resolve_gemini_model(model: Optional[str] = None) -> str:
    """Returns explicit `model` if given, else live `GEMINI_MODEL` env var / constant."""
    if model is not None and str(model).strip():
        return str(model).strip()
    env_model = os.getenv("GEMINI_MODEL")
    if env_model is not None and env_model.strip():
        return env_model.strip()
    return GEMINI_MODEL or "gemini-3.5-flash-lite"


def _is_not_found_error(exc: Exception) -> bool:
    """Detects HTTP 404 / NOT_FOUND model errors from `google.genai.errors` or mocks."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code == 404:
        return True
    status = str(getattr(exc, "status", "") or "").upper()
    if status == "NOT_FOUND":
        return True
    msg = str(exc).lower()
    return (
        "404" in msg
        or "not_found" in msg
        or "not found" in msg
        or "no longer available" in msg
    )


def _get_disabled_model_reason(client, model_name: str) -> Optional[str]:
    if client is None:
        return None
    store = getattr(client, "_adapt_disabled_models", None)
    if isinstance(store, dict):
        return store.get(model_name)
    return _CLIENT_DISABLED_MODELS.get(id(client), {}).get(model_name)


def _disable_model_on_404(client, model_name: str, exc: Exception) -> str:
    err_msg = f"{type(exc).__name__}: {exc}"
    reason = (
        f"Model '{model_name}' returned 404 / NOT_FOUND ({err_msg}). "
        "Please change GEMINI_MODEL in .env to an available Gemini model "
        "(e.g. GEMINI_MODEL=gemini-3.5-flash-lite)."
    )
    logger.warning(
        "[NLPEngine] %s Falling back to offline templates without retrying '%s'.",
        reason,
        model_name,
    )
    if client is not None:
        try:
            store = getattr(client, "_adapt_disabled_models", None)
            if not isinstance(store, dict):
                store = {}
                setattr(client, "_adapt_disabled_models", store)
            store[model_name] = reason
        except (AttributeError, TypeError):
            _CLIENT_DISABLED_MODELS.setdefault(id(client), {})[model_name] = reason
    return reason


def _resolve_genai_client(api_key: Optional[str] = None, log_warnings: bool = True):
    """
    Resolves and initializes a `google.genai.Client`, returning `(client_or_none, error_reason)`.
    Logs an explicit warning whenever `GEMINI_API_KEY` is missing, placeholder, or invalid at init.
    """
    raw = (
        api_key
        if api_key is not None
        else os.environ.get("GEMINI_API_KEY", "")
    )
    key = str(raw).strip().strip('"').strip("'")
    if key.lower() in _PLACEHOLDER_KEYS:
        reason = (
            "GEMINI_API_KEY is missing or empty"
            if not key
            else "GEMINI_API_KEY is set to placeholder text instead of a valid API key"
        )
        if log_warnings:
            logger.warning("[NLPEngine] %s — running in offline_fallback mode.", reason)
        return None, reason

    try:
        from google import genai

        return genai.Client(api_key=key), ""
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        if log_warnings:
            logger.warning(
                "[NLPEngine] Unable to initialize google-genai Client (%s) — running in offline_fallback mode.",
                reason,
            )
        return None, reason


def _build_genai_client(api_key: Optional[str] = None):
    client, _ = _resolve_genai_client(api_key=api_key, log_warnings=True)
    return client


_UNSET = object()


def _heuristic_classify_intent(text: str) -> str:
    """Deterministic offline intent classifier so greetings, questions, and offers work without an API key."""
    if not text or not text.strip():
        return "general"

    cleaned = text.strip().lower()
    if extract_price(text) is not None:
        return "price_offer"

    # Explicit non-negated deal acceptance (when no counter-price is attached)
    if not re.search(r"\b(no|not|don'?t|cant|can'?t|never|won'?t)\b", cleaned):
        if re.search(
            r"\b(deal|agreed|i accept|accept that|i'?ll take it|let'?s do it|works for me|sold)\b",
            cleaned,
        ):
            return "accept"

    # Explicit rejection / pushback without a question
    if "?" not in cleaned and re.search(
        r"\b(no deal|too high|too expensive|too steep|way too much|forget it|not interested|i pass|no thanks|never mind)\b",
        cleaned,
    ):
        return "reject"

    # Product / terms / pricing questions (checked before greeting so "Hi, tell me more..." answers the question)
    if "?" in cleaned or re.search(
        r"\b(tell me|what|how|why|when|where|which|who|does it|do you|is it|is there|are there|can you explain|more info|more about|details|specs|specifications|features|condition|warranty|included|include|comes with|battery|quality|shipping|delivery|sla|lead time)\b",
        cleaned,
    ):
        return "question"

    # Pure conversational greetings / openers
    if re.search(
        r"^(hi|hello|hey|yo|good morning|good afternoon|good evening|greetings|howdy)\b",
        cleaned,
    ):
        return "greeting"

    return "general"


def classify_intent(
    text: str,
    client=_UNSET,
    model: Optional[str] = None,
) -> str:
    if not text or not text.strip():
        return "general"

    active_model = _resolve_gemini_model(model)
    active_client = (
        _resolve_genai_client(log_warnings=False)[0] if client is _UNSET else client
    )
    if active_client is None or _get_disabled_model_reason(active_client, active_model):
        return _heuristic_classify_intent(text)

    try:
        prompt = (
            "Classify the buyer/counterpart message into exactly one of "
            "[greeting,question,price_offer,accept,reject,general]. "
            "Use 'greeting' for pure hellos/openers, 'question' when asking about the product/terms/flexibility "
            "without naming a price, and 'price_offer' whenever proposing a numeric dollar figure. "
            f'Message: "{text}". Reply with ONLY the single intent word.'
        )
        resp = active_client.models.generate_content(model=active_model, contents=prompt)
        raw_text = getattr(resp, "text", None) or ""
        intent = raw_text.strip().lower()
        return intent if intent in VALID_INTENTS else _heuristic_classify_intent(text)
    except Exception as exc:
        if _is_not_found_error(exc):
            _disable_model_on_404(active_client, active_model, exc)
            return _heuristic_classify_intent(text)
        logger.warning(
            "[NLPEngine] Gemini classify_intent error (%s: %s) — falling back to heuristic intent.",
            type(exc).__name__,
            exc,
        )
        return _heuristic_classify_intent(text)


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
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.model = _resolve_gemini_model(model)
        logger.info("[NLPEngine] Gemini model: %s", self.model)
        print(f"[NLPEngine] Gemini model: {self.model}", flush=True)
        self.client, self._init_error = _resolve_genai_client(
            api_key=api_key, log_warnings=True
        )
        self._last_nlg_mode: str = (
            "gemini" if self.client is not None else "offline_fallback"
        )
        self._last_nlg_error: str = self._init_error

    @property
    def last_nlg_mode(self) -> str:
        return self._last_nlg_mode

    @property
    def last_nlg_error(self) -> str:
        return self._last_nlg_error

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
        lp = float(ctx.get("listing_price", sp))
        offered = ctx.get("buyer_offered")
        intent = ctx.get("intent", "general")
        user_message = str(ctx.get("user_message") or "").strip()
        recent_history = list(ctx.get("recent_history") or [])
        turn = int(ctx.get("turn", 1))
        feats = list(ctx.get("key_features") or [])
        desc = str(ctx.get("description") or "").strip()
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
        if feats:
            feat_s = f"Scraped product features: {', '.join(str(f) for f in feats[:4])}."
        elif desc:
            feat_s = f"Product description: {desc[:160]}."
        else:
            feat_s = (
                "No scraped spec sheet provided (Manual Setup mode) — when answering product "
                f'questions, use realistic, domain-appropriate value points matching "{product}".'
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
            f"De-escalation guidance: {deescalation_hint}\n"
            if deescalation_hint
            else ""
        )

        hist_lines = []
        for entry in recent_history[-6:]:
            role = entry.get("role", "user")
            speaker = counterpart if role == "user" else "You (Assistant)"
            txt = str(entry.get("text") or "").strip()
            if txt:
                hist_lines.append(f"  {speaker}: {txt}")
        history_block = (
            "Recent conversation history (last turns):\n" + "\n".join(hist_lines)
            if hist_lines
            else "Recent conversation history: (opening exchange)"
        )

        if action == 4:
            intent_directive = (
                f"Execute move 'accept_deal': warmly confirm the agreement at exactly ${sp:.0f} "
                f'for "{product}" and propose concrete next steps.'
            )
        elif action == 6:
            intent_directive = (
                "Execute move 'walk_away': politely decline and close out the negotiation "
                "in character without agreeing to a below-floor price."
            )
        elif intent == "greeting":
            intent_directive = (
                f"The {counterpart.lower()} greeted you. Respond warmly in character (1-2 sentences), "
                f'mention "{product}" and the asking price of ${sp:.0f} naturally, and ask what they '
                f'are looking for or what questions they have. NEVER say stiff phrases like "I\'m holding at ${sp:.0f}."'
            )
        elif intent == "question":
            intent_directive = (
                f'Directly answer the {counterpart.lower()}\'s question ("{user_message}") about "{product}" '
                "first using the product features/description (or realistic domain-appropriate value points "
                f'for "{product}"), then tie smoothly back to your current price of ${sp:.0f}.'
            )
        else:
            intent_directive = (
                f"Execute negotiation move '{name}' at exact price ${sp:.0f} in direct response to "
                f'"{user_message}", adapting your tone to their affect and any de-escalation guidance.'
            )

        disabled_reason = _get_disabled_model_reason(self.client, self.model)
        if self.client is not None and not disabled_reason:
            try:
                prompt = (
                    f"{role_framing}\n"
                    f'Item/Deal: "{product}" (original listing price: ${lp:.0f}, your mandatory price this turn: ${sp:.0f}).\n'
                    f"Tone policy: {tone_policy}\n"
                    f"{feat_s}\n"
                    f"{history_block}\n"
                    f'Current {counterpart} message (turn {turn}, intent={intent}, extracted_offer={off_s}): "{user_message}"\n'
                    f"Affect & Strategy context: {affect_s} Chosen move: {name}. Rationale: {rationale} "
                    f"Tactical hint: {coaching_hint}\n"
                    f"{deesc_s}"
                    "Rules:\n"
                    f"1. {intent_directive}\n"
                    "2. Maintain natural continuity with the recent conversation history and NEVER repeat the exact same sentence structure or phrasing as your previous reply.\n"
                    f"3. Strictly obey the numeric target price ${sp:.0f} (unless walking away)—NEVER invent or offer any other price.\n"
                    f"4. Reply in 1-2 natural conversational sentences directly to the {counterpart.lower()}, plain text only (no markdown bullets or surrounding quotes)."
                )
                res = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                )
                res_text = getattr(res, "text", None)
                if res_text and res_text.strip():
                    self._last_nlg_mode = "gemini"
                    self._last_nlg_error = ""
                    return res_text.strip().strip('"')

                self._last_nlg_mode = "offline_fallback"
                self._last_nlg_error = "Gemini returned an empty text response"
                logger.warning(
                    "[NLPEngine] %s — falling back to offline template.",
                    self._last_nlg_error,
                )
            except Exception as exc:
                self._last_nlg_mode = "offline_fallback"
                if _is_not_found_error(exc):
                    self._last_nlg_error = _disable_model_on_404(
                        self.client, self.model, exc
                    )
                else:
                    err_msg = f"{type(exc).__name__}: {exc}"
                    self._last_nlg_error = err_msg
                    logger.warning(
                        "[NLPEngine] Gemini generate_content failed (%s) — falling back to offline template.",
                        err_msg,
                    )
        else:
            self._last_nlg_mode = "offline_fallback"
            if disabled_reason:
                self._last_nlg_error = disabled_reason
            elif not self._last_nlg_error:
                self._last_nlg_error = self._init_error or "GEMINI_API_KEY is missing"

        return self._fallback_template(
            action=action,
            sp=sp,
            product=product,
            profile=profile,
            deescalation_hint=deescalation_hint,
            intent=intent,
            turn=turn,
            offered=offered,
            feats=feats,
            desc=desc,
        )

    @staticmethod
    def _product_value_summary(
        feats: list,
        desc: str,
        profile: dict,
    ) -> str:
        if feats:
            return ", ".join(str(f).strip().rstrip(".") for f in feats[:3] if str(f).strip())
        if desc:
            snippet = desc.strip().rstrip(".")
            return snippet[:110] + ("…" if len(snippet) > 110 else "")
        pid = profile.get("id", "ecommerce_marketplace")
        if pid == "sales_training":
            return "guided enterprise onboarding, priority support, and measurable workflow ROI"
        if pid == "b2b_procurement":
            return "certified QA tolerances, dependable lead-time SLAs, and consistent batch reliability"
        return "clean well-kept condition, dependable performance, and full ready-to-use quality"

    @classmethod
    def _fallback_template(
        cls,
        action: int,
        sp: float,
        product: str,
        profile: dict,
        deescalation_hint: str = "",
        intent: str = "general",
        turn: int = 1,
        offered: Optional[float] = None,
        feats: Optional[list] = None,
        desc: str = "",
    ) -> str:
        pid = profile.get("id", "ecommerce_marketplace")
        variant = max(int(turn) - 1, 0) % 3
        empathy_prefix = (
            "I hear your concern and want to keep this constructive— "
            if deescalation_hint and action not in (4, 6)
            else ""
        )

        # Terminal states take top priority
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

        # Non-offer conversational intents (greetings & product/terms questions)
        if intent == "greeting" and offered is None:
            greetings = (
                f"Hi there! Thanks for reaching out about {product}—it's listed at ${sp:.0f}. Are you looking for specific details, or did you have an offer in mind?",
                f"Hello! Glad {product} caught your eye (currently asking ${sp:.0f}). Happy to answer any questions or hear what budget you're working with.",
                f"Hey, welcome! {product} is available at ${sp:.0f}—let me know what you'd like to know about it or where you'd like to start.",
            )
            return greetings[variant]

        if intent == "question" and offered is None:
            highlights = cls._product_value_summary(feats or [], desc, profile)
            questions = (
                f"Great question—{product} comes with {highlights}, which is why I have it at ${sp:.0f}. How does that fit what you're looking for?",
                f"Happy to share more details: {product} offers {highlights}. At ${sp:.0f}, it represents strong value—what are your thoughts?",
                f"To answer that directly, {product} delivers {highlights}, making ${sp:.0f} a very fair price point. Would you like to put an offer on the table?",
            )
            return questions[variant]

        off_note = f" of ${offered:.0f}" if offered is not None else ""

        if action == 5:
            bluff_lines = (
                f"{empathy_prefix}I hear the pushback{off_note}, though given comparable market value for {product}, I need to stay at ${sp:.0f}.",
                f"{empathy_prefix}I understand you're pushing for a sharper deal{off_note}, but the quality behind {product} justifies ${sp:.0f}.",
                f"{empathy_prefix}I appreciate tough bargaining{off_note}, yet {product} commands ${sp:.0f} based on its condition and demand.",
            )
            return bluff_lines[variant]

        if action == 3:
            counter_lines = (
                f"{empathy_prefix}I appreciate your offer{off_note}—while I can't go that low on {product}, I can counter at ${sp:.0f}.",
                f"{empathy_prefix}To keep momentum going on {product}, let me meet you closer with a counter-offer of ${sp:.0f}.",
                f"{empathy_prefix}I'd like to make this work for both of us on {product}; how does ${sp:.0f} sound as a fair middle step?",
            )
            return counter_lines[variant]

        if action in (1, 2):
            concession_lines = (
                f"{empathy_prefix}To help us bridge the gap on {product}, I can bring my price down to ${sp:.0f} if we can close smoothly.",
                f"{empathy_prefix}Since you're negotiating seriously{off_note}, I'm willing to move to ${sp:.0f} for {product}—does that work on your end?",
                f"{empathy_prefix}Let's find common ground on {product}: I can adjust my offer to ${sp:.0f} today.",
            )
            return concession_lines[variant]

        # Action 0: stay_firm (3 distinct variations)
        if offered is not None:
            firm_with_offer = (
                f"{empathy_prefix}I appreciate the ${offered:.0f} offer, though given the value of {product}, I'm staying at ${sp:.0f} for now.",
                f"{empathy_prefix}Thanks for putting ${offered:.0f} on the table, but {product} is well worth ${sp:.0f}, so I need to stay firm there.",
                f"{empathy_prefix}${offered:.0f} is tighter than I can do on {product}; my price remains ${sp:.0f}, though I'm open to a closer counter.",
            )
            return firm_with_offer[variant]

        firm_no_offer = (
            f"{empathy_prefix}Given what {product} brings to the table, my asking price stands at ${sp:.0f}—let me know what offer works for you.",
            f"{empathy_prefix}Right now {product} is priced at ${sp:.0f} based on its quality and market value—where are you hoping to land?",
            f"{empathy_prefix}I have {product} set at ${sp:.0f} at this stage; feel free to share a concrete number if you'd like to talk terms.",
        )
        return firm_no_offer[variant]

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

        disabled_reason = _get_disabled_model_reason(self.client, self.model)
        if self.client is not None and not disabled_reason and turns > 0:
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
                    self._last_nlg_mode = "gemini"
                    self._last_nlg_error = ""
                    return res_text.strip()
            except Exception as exc:
                self._last_nlg_mode = "offline_fallback"
                if _is_not_found_error(exc):
                    self._last_nlg_error = _disable_model_on_404(
                        self.client, self.model, exc
                    )
                else:
                    err_msg = f"{type(exc).__name__}: {exc}"
                    self._last_nlg_error = err_msg
                    logger.warning(
                        "[NLPEngine] Gemini coaching recap failed (%s) — using offline fallback.",
                        err_msg,
                    )
        elif disabled_reason:
            self._last_nlg_mode = "offline_fallback"
            self._last_nlg_error = disabled_reason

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
        using the configured Gemini model (`GEMINI_MODEL`), with a fast rule-based fallback when offline.
        """
        prof = profile or {}
        clean_topic = (topic or affect_summary.get("topic") or "General").strip()
        nudge_type = str(affect_summary.get("nudge_type", "steady_engagement"))
        dom_emo = str(affect_summary.get("dominant_emotion", "Neutral"))
        att_pct = float(affect_summary.get("attention_score", 0.0)) * 100.0
        vc_pct = float(affect_summary.get("visual_confidence", 0.0)) * 100.0
        note = str(affect_summary.get("note", "")).strip()
        advice = str(affect_summary.get("nudge_advice", "")).strip()

        disabled_reason = _get_disabled_model_reason(self.client, self.model)
        if self.client is not None and not disabled_reason:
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
                    self._last_nlg_mode = "gemini"
                    self._last_nlg_error = ""
                    return res_text.strip().replace('"', "")
            except Exception as exc:
                self._last_nlg_mode = "offline_fallback"
                if _is_not_found_error(exc):
                    self._last_nlg_error = _disable_model_on_404(
                        self.client, self.model, exc
                    )
                else:
                    err_msg = f"{type(exc).__name__}: {exc}"
                    self._last_nlg_error = err_msg
                    logger.warning(
                        "[NLPEngine] Gemini live suggestion failed (%s) — using offline fallback.",
                        err_msg,
                    )
        elif disabled_reason:
            self._last_nlg_mode = "offline_fallback"
            self._last_nlg_error = disabled_reason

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
