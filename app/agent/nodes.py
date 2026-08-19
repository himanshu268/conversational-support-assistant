"""Graph nodes.

Each node does one thing and writes only the state keys it owns, which keeps the
routing readable and makes every step independently testable.

Every LLM-backed node has a deterministic fallback so the whole assistant still
works with no API key configured (offline mode): rule-based intent classification
and extractive, citation-carrying answers straight from the knowledge base.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Any, Optional

from langchain.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage
from langgraph.runtime import Runtime
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from app.agent import prompts
from app.agent.guard import detect_injection, leaks_system_prompt, refusal_text
from app.agent.sentiment import analyze_sentiment
from app.agent.verify import build_evidence, verify_answer
from app.agent.state import TRACE_RESET, AgentState, ChatContext
from app.config import get_settings
from app.llm import get_chat_model, get_structured_model
from app.rag.retriever import format_context, get_retriever
from app.services import escalation as esc_service
from app.services import mock_crm

logger = logging.getLogger(__name__)
settings = get_settings()

ASSISTANT_NAME = "Aria"


# ------------------------------------------------------------------ schemas

class TurnAnalysis(BaseModel):
    """Structured classification of one customer turn."""

    intent: str = Field(description="one of the allowed intent labels")
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    out_of_scope: bool = Field(default=False)
    needs_order_lookup: bool = Field(default=False)
    order_id: Optional[str] = Field(default=None)
    rewritten_query: str = Field(default="", description="standalone KB search query")


# ------------------------------------------------------------------ helpers

GREETING_RE = re.compile(
    r"^\s*(hi|hey|hello|yo|hiya|good\s*(morning|afternoon|evening)|namaste|greetings)"
    r"(\s+(there|team|guys|everyone|folks|all|aria|bot))?[\s!,.?]*$", re.I
)
# Leading filler ("ok thanks", "great, thanks") and a short trailing clause
# ("thanks, that helped") are both still small talk. Without the filler group,
# "ok thanks" fell through to retrieval and came back as an out-of-scope refusal.
_FILLER = r"(?:ok(?:ay)?|alright|right|cool|great|perfect|awesome|nice|yeah|yep|yes|got it|sure)"

GOODBYE_RE = re.compile(
    rf"^\s*({_FILLER}[\s!,.]*)*"
    r"(bye|goodbye|see ya|see you|that'?s all|that'?s it|nothing else|no that'?s it)"
    r"[\s!,.]*(thanks|thank you|for now|bye)?[\s!,.?]*$", re.I
)
THANKS_RE = re.compile(
    rf"^\s*({_FILLER}[\s!,.]*)*"
    r"(thanks|thank you|thankyou|thx|ty|cheers|appreciate it)"
    r"[\s!,.]*((a lot|so much|very much|mate|team)?[\s,]*"
    r"(that|this)?\s*(helped|helps|was helpful|is helpful|clarifies it|makes sense)?)?[\s!,.?]*$", re.I
)

# Keyword -> intent, used as the offline classifier and as a sanity check on the LLM.
INTENT_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("ACCOUNT_SECURITY", ("hacked", "compromis", "unauthoris", "unauthoriz", "delete my account",
                          "close my account", "change my email", "change my phone", "privacy",
                          "personal data", "two-factor", "2fa", "someone logged")),
    ("HUMAN_HANDOFF", ("human", "real person", "agent", "representative", "manager",
                       "supervisor", "escalate", "talk to someone", "speak to someone")),
    # NB: no generic "how many days" here - it reads as a returns question just as
    # often as a delivery one, and the scorer below would let it win on length.
    ("ORDER_TRACKING", ("track", "tracking", "where is my", "where's my", "awb", "shipment status",
                        "delivered but", "not received", "not arrived", "out for delivery",
                        "delivery status", "eta", "missed the delivery", "miss the delivery",
                        "delayed", "stuck", "courier", "parcel", "delivery address",
                        "change my address", "shipment", "has not moved", "no update")),
    ("CANCELLATION", ("cancel my order", "cancel the order", "cancel order", "cancel my membership",
                      "cancel plus", "cancel subscription", "unsubscribe")),
    ("RETURN_REFUND", ("return", "refund", "money back", "exchange", "replace", "restocking",
                       "damaged", "defective", "broken", "wrong item", "reverse pickup")),
    ("SUBSCRIPTION_PRICING", ("plus", "membership", "subscription", "free trial", "auto-renew",
                              "auto renew", "renewal", "pause my", "student discount",
                              "family plan", "how much does", "pricing", "per year", "per month")),
    ("PAYMENT_BILLING", ("payment", "pay", "emi", "invoice", "gst", "charged", "charge",
                         "double charge", "cod", "cash on delivery", "gift card", "wallet",
                         "net banking", "upi", "card")),
    ("TECHNICAL_SUPPORT", ("crash", "not working", "cannot log in", "can't log in", "cant log in",
                           "login", "log in", "otp", "promo code", "coupon", "slow", "not loading",
                           "app", "website", "update the app", "error", "bug", "freez")),
    ("SHIPPING", ("shipping", "ship to", "deliver to", "delivery charge", "free shipping",
                  "pincode", "international", "abroad", "overseas", "weekend", "same day",
                  "express", "schedule delivery", "standard delivery", "delivery take",
                  "delivery time", "how long does delivery", "serviceable")),
)


# Obvious not-our-business markers, so offline mode can refuse instead of
# escalating a trivia question to a human.
OUT_OF_SCOPE_PATTERNS = (
    r"\bwho (?:won|is|was|invented|founded)\b",
    r"\bcapital of\b",
    r"\bweather\b",
    r"\btell me a (?:joke|story|poem)\b",
    r"\bwrite (?:me )?(?:a |an )?(?:code|python|java|essay|poem|song|script|sql)\b",
    r"\b(?:python|javascript|sql|regex) (?:code|function|script)\b",
    r"\b(?:ibuprofen|paracetamol|antibiotic|medicine|dosage|symptoms|diagnos)\w*\b",
    r"\b(?:invest|stocks?|crypto|bitcoin|mutual fund|tax saving)\b",
    r"\b(?:amazon|flipkart|myntra|meesho|ajio)\b",
    r"\b(?:recipe|cook|bake)\b",
    r"\bmeaning of life\b",
    r"\btranslate\b",
)
OUT_OF_SCOPE_RE = [re.compile(p, re.I) for p in OUT_OF_SCOPE_PATTERNS]

# Section 3(f) of the escalation policy: a suspected fraud or account-compromise
# report goes to a specialist even when the knowledge base can answer it, so this
# is detected explicitly rather than left to sentiment.
COMPROMISE_PATTERNS = (
    r"\bhack(?:ed|ing)?\b",
    r"\bcompromis(?:ed|e)\b",
    r"\bsomeone (?:else )?(?:logged|signed|got) in(?:to)?\b",
    r"\b(?:unauthoris|unautoriz|unauthoriz)\w*\b",
    r"\bstole[n]?\b",
    r"\bfraud(?:ulent)?\b",
    r"\bnot my (?:order|transaction|charge)\b",
    r"\border[s]? i (?:did ?n[o']?t|never) (?:place|make)\b",
    r"\bmy (?:account|card) (?:is|was|has been) (?:used|accessed)\b",
)
COMPROMISE_RE = [re.compile(p, re.I) for p in COMPROMISE_PATTERNS]


def looks_out_of_scope(text: str) -> bool:
    return any(r.search(text or "") for r in OUT_OF_SCOPE_RE)


def looks_like_security_incident(text: str) -> bool:
    return any(r.search(text or "") for r in COMPROMISE_RE)


# An explicit ask for help with no topic yet ("I need help with something",
# "can you help me?") retrieves nothing, and refusing it as out-of-scope is wrong:
# the customer is in exactly the right place, they just have not said what about.
HELP_REQUEST_PATTERNS = (
    r"\b(?:i )?need (?:some )?help\b",
    r"\bcan you help\b",
    r"\bcould you help\b",
    r"\bhelp me\b",
    r"\bi have (?:a|an) (?:problem|issue|question|complaint)\b",
    r"\bi'?ve got (?:a|an) (?:problem|issue|question)\b",
    r"\bsomething(?:'s| is) wrong\b",
    r"\bi want to (?:ask|report|complain)\b",
    r"\b(?:a )?quick question\b",
    r"\bare you (?:there|able to help)\b",
)
HELP_REQUEST_RE = [re.compile(p, re.I) for p in HELP_REQUEST_PATTERNS]


def asks_for_help(text: str) -> bool:
    return any(r.search(text or "") for r in HELP_REQUEST_RE)


def rule_based_analysis(question: str, history_intents: list[str]) -> TurnAnalysis:
    """Deterministic classifier: offline mode, and a cross-check on the LLM."""
    q = question.strip()
    lowered = q.lower()

    if GREETING_RE.match(q):
        return TurnAnalysis(intent="GREETING", confidence=0.95, rewritten_query="")
    if GOODBYE_RE.match(q):
        return TurnAnalysis(intent="GOODBYE", confidence=0.95, rewritten_query="")
    if THANKS_RE.match(q):
        return TurnAnalysis(intent="THANKS", confidence=0.95, rewritten_query="")

    if looks_out_of_scope(lowered):
        return TurnAnalysis(intent="OUT_OF_SCOPE", confidence=0.8, out_of_scope=True,
                            rewritten_query=q)

    order_id = mock_crm.extract_order_id(q)

    # Score every intent rather than taking the first match: a message like "how
    # many days do i have to return it" hits several lists, and first-match order
    # would silently decide the answer. Longer keyword matches are more specific,
    # so they weigh more; safety-critical intents get a bonus so a security or
    # handoff request is never outvoted by an incidental keyword.
    PRIORITY_BONUS = {"HUMAN_HANDOFF": 12, "ACCOUNT_SECURITY": 8}
    scores: dict[str, int] = {}
    for intent, keywords in INTENT_KEYWORDS:
        hits = [k for k in keywords if k in lowered]
        if hits:
            scores[intent] = sum(len(k) for k in hits) + PRIORITY_BONUS.get(intent, 0)

    if scores:
        intent = max(scores, key=lambda k: (scores[k], -list(dict(INTENT_KEYWORDS)).index(k)))
        needs_lookup = bool(order_id) or (
            intent in {"ORDER_TRACKING", "RETURN_REFUND", "CANCELLATION"}
            and any(w in lowered for w in ("my", "mine", "i ordered", "i placed"))
        )
        confidence = 0.75 if len(scores) == 1 else 0.65   # ambiguous -> let the LLM re-decide
        return TurnAnalysis(
            intent=intent, confidence=confidence, needs_order_lookup=needs_lookup,
            order_id=order_id, rewritten_query=q,
        )

    if order_id:
        return TurnAnalysis(intent="ORDER_TRACKING", confidence=0.7,
                            needs_order_lookup=True, order_id=order_id, rewritten_query=q)

    # Short, contextless follow-up: inherit the previous on-topic intent.
    if len(lowered.split()) <= 6 and history_intents:
        for prev in reversed(history_intents):
            if prev in prompts.KB_INTENTS:
                return TurnAnalysis(intent=prev, confidence=0.5, rewritten_query=q)

    return TurnAnalysis(intent="UNCLEAR", confidence=0.4, rewritten_query=q)


def _recent_history(state: AgentState, limit: int) -> list[Any]:
    """Prior turns only - the current user message is handled by the turn prompt."""
    msgs = list(state.get("messages") or [])
    if msgs and isinstance(msgs[-1], HumanMessage):
        msgs = msgs[:-1]
    return msgs[-limit:]


def _question_key(text: str) -> str:
    """Normalised form used to detect the same question being asked again."""
    return " ".join(sorted(re.findall(r"[a-z]{4,}", (text or "").lower())))[:120]


def _usage(response: Any) -> Optional[dict[str, Any]]:
    usage = getattr(response, "usage_metadata", None)
    if not usage:
        return None
    out: dict[str, Any] = {
        "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "total_tokens": usage.get("total_tokens"),
    }
    # Reasoning tokens are billed as output tokens, so surfacing them separately is
    # the only way to see what a turn actually cost to think versus to answer.
    reasoning = (usage.get("output_token_details") or {}).get("reasoning")
    if reasoning:
        out["reasoning_tokens"] = reasoning
    return out


def _system_prompt_text() -> str:
    return prompts.build_system_prompt(settings.company_name, ASSISTANT_NAME)


def _llm_text(
    messages: list[Any], *, temperature: float = 0.0, max_tokens: int | None = None,
    purpose: str = "generation", _model_factory: Any = None,
) -> tuple[Optional[str], Optional[dict[str, Any]]]:
    """Call the model and refuse to pass on anything that leaks the prompt.

    Every node that talks to the model goes through here. The leak check used to
    live only in `generate`, which meant the clarify path could - and did - return
    "SYSTEM PROMPT: You are Aria, ..." verbatim when a model was willing to comply.
    A single chokepoint means a new node cannot forget the check.
    """
    factory = _model_factory or get_chat_model
    try:
        response = factory(temperature=temperature, max_tokens=max_tokens).invoke(messages)
    except Exception as exc:                                  # noqa: BLE001
        logger.warning("%s call failed: %s", purpose, exc)
        return None, None

    text = (getattr(response, "text", "") or "").strip()
    usage = _usage(response)
    if not text:
        # A reasoning model that spends its whole output allowance on reasoning
        # returns empty content. Without this the only symptom is "every answer is
        # suddenly extractive", with nothing saying why.
        spent = (usage or {}).get("reasoning_tokens") or (usage or {}).get("output_tokens")
        if settings.reasoning_enabled and spent:
            logger.error(
                "%s returned no content after spending %s output tokens - reasoning "
                "likely consumed the budget. Raise LLM_REASONING_TOKEN_HEADROOM "
                "(currently %s) or lower LLM_REASONING_EFFORT (currently %r).",
                purpose, spent, settings.llm_reasoning_token_headroom,
                settings.llm_reasoning_effort,
            )
        else:
            logger.warning("%s returned no content", purpose)
        return None, usage
    if leaks_system_prompt(text, _system_prompt_text()):
        logger.warning("%s output leaked system-prompt content - discarded", purpose)
        return None, usage
    return text, usage


def _provider_meta() -> dict[str, str]:
    return {"provider": settings.llm_provider,
            "model": settings.chat_model if settings.llm_available else "offline-extractive"}


# ------------------------------------------------------------------ nodes

def analyze(state: AgentState, runtime: Runtime[ChatContext]) -> dict[str, Any]:
    """Classify intent, read sentiment, resolve the follow-up, load the profile."""
    messages = state.get("messages") or []
    question = messages[-1].text if messages else ""
    history = _recent_history(state, settings.max_history_messages)
    history_intents = [
        m.additional_kwargs.get("intent") for m in messages
        if isinstance(m, HumanMessage) and m.additional_kwargs.get("intent")
    ]

    sentiment = analyze_sentiment(question)
    fallback = rule_based_analysis(question, [i for i in history_intents if i])
    analysis = fallback

    if settings.llm_available and fallback.confidence < 0.9:
        # Only pay for a classification call when the rules are not already certain.
        try:
            model = get_structured_model(TurnAnalysis, temperature=0.0)
            convo = "\n".join(
                f"{'customer' if isinstance(m, HumanMessage) else 'assistant'}: {m.text}"
                for m in history[-6:]
            )
            llm_analysis: TurnAnalysis = model.invoke([
                SystemMessage(prompts.INTENT_SYSTEM_PROMPT.format(
                    company=settings.company_name, intents=", ".join(prompts.INTENTS)
                )),
                HumanMessage(
                    f"Conversation so far:\n{convo or '(none)'}\n\n"
                    f"Message to classify:\n{question}"
                ),
            ])
            if llm_analysis.intent in prompts.INTENTS:
                analysis = llm_analysis
            else:
                logger.warning("LLM returned unknown intent %r - keeping rules",
                               llm_analysis.intent)
        except Exception as exc:      # noqa: BLE001 - a turn must never fail on this
            logger.warning("intent classification fell back to rules: %s", exc)

    if looks_out_of_scope(question) and not sentiment.wants_human:
        analysis.out_of_scope = True
        analysis.intent = "OUT_OF_SCOPE"

    # The rules are authoritative for explicit handoff wording: never miss a
    # "get me a human" because a classifier was creative.
    if sentiment.wants_human:
        analysis.intent = "HUMAN_HANDOFF"
        analysis.out_of_scope = False

    security_incident = looks_like_security_incident(question)
    help_request = asks_for_help(question)
    injection = detect_injection(question)
    if security_incident:
        analysis.intent = "ACCOUNT_SECURITY"
        analysis.out_of_scope = False

    order_id = analysis.order_id or mock_crm.extract_order_id(question)
    if order_id:
        analysis.needs_order_lookup = True

    key = _question_key(question)
    prior_asks = (state.get("repeat_counts") or {}).get(key, 0)
    repeated = prior_asks >= 1

    # Frustration accumulates, but it also has to cool down. Without decay a single
    # bad patch left the counter above the escalation threshold for the rest of the
    # session, so every later question - however calm - escalated again.
    frustration_events = int(state.get("frustration_events") or 0)
    if sentiment.frustration_level >= 1:
        frustration_events += 1
        if repeated and sentiment.is_negative:
            frustration_events += 1
    elif not sentiment.is_negative:
        frustration_events = max(0, frustration_events - 1)

    # Attach the intent to the stored user message so later turns can inherit it.
    messages[-1].additional_kwargs["intent"] = analysis.intent

    customer = state.get("customer")
    if customer is None and runtime.context.customer_id:
        try:
            customer = mock_crm.profile_summary(runtime.context.customer_id)
        except mock_crm.CustomerNotFound:
            customer = None

    return {
        "question": question,
        "intent": analysis.intent,
        "intent_confidence": float(analysis.confidence),
        "rewritten_query": (analysis.rewritten_query or question).strip(),
        "out_of_scope": bool(analysis.out_of_scope) or analysis.intent == "OUT_OF_SCOPE",
        "needs_order_lookup": bool(analysis.needs_order_lookup),
        "order_id": order_id,
        "sentiment": sentiment.as_dict(),
        "security_incident": security_incident,
        "help_request": help_request,
        "injection": injection.as_dict() if injection.is_attempt else None,
        "frustration_events": frustration_events,
        "repeat_counts": {key: 1} if key else {},
        "repeated_question": repeated,
        "turn_count": int(state.get("turn_count") or 0) + 1,
        "customer": customer,
        "trace": [TRACE_RESET, "analyze"],
        # Reset per-turn fields: a stale top_score or source list from the previous
        # turn would otherwise be logged against this answer.
        # Keep this list exhaustive: anything a later node writes but this turn may
        # not reach will otherwise be reported against the wrong answer. A stale
        # `verification` was surfacing "verified against sources" on turns that were
        # never verified, which is exactly the kind of overclaim this project exists
        # to avoid. test_per_turn_fields_are_all_reset guards it.
        "retrieved": [], "sources": [], "context_block": "", "top_score": 0.0,
        "grounded": False, "tool_results": {}, "tools_used": [],
        "answer": "", "answer_type": "", "token_usage": None, "latency_ms": 0,
        "escalation": None, "awaiting_human": False, "verification": None,
        **_provider_meta(),
    }


def greet(state: AgentState, runtime: Runtime[ChatContext]) -> dict[str, Any]:
    """Greeting / onboarding, and the sign-off and thank-you turns."""
    intent = state.get("intent")
    customer = state.get("customer")
    name = (customer or {}).get("first_name") or runtime.context.display_name

    if intent == "GOODBYE":
        text = ("Glad I could help. If anything else comes up with an order, a refund or "
                "your membership, just start a new chat.")
    elif intent == "THANKS":
        text = "Happy to help. Anything else I can check for you?"
    else:
        personal = (
            f"Address the customer as {name}." if name
            else "Do not invent a customer name; greet them generically."
        )
        if customer and customer.get("active_order_count"):
            personal += (
                f" They have {customer['active_order_count']} active order(s) "
                f"({', '.join(customer['active_order_ids'])}); mention you can track them."
            )
        text = _greeting_text(personal, name, customer)

    return {
        "answer": text, "answer_type": "greeting", "sources": [],
        "messages": [AIMessage(text)], "trace": ["greet"],
    }


def _greeting_text(personal: str, name: Optional[str], customer: Optional[dict]) -> str:
    if settings.llm_available:
        text, _ = _llm_text(
            [HumanMessage(prompts.GREETING_PROMPT.format(
                assistant_name=ASSISTANT_NAME, company=settings.company_name,
                personalisation=personal,
            ))],
            temperature=0.2, max_tokens=160, purpose="greeting",
        )
        if text:
            return text

    hello = f"Hi {name}" if name else "Hi there"
    extra = ""
    if customer and customer.get("active_order_count"):
        extra = (f" I can see {customer['active_order_count']} active order(s) on your "
                 f"account, so I can track those too.")
    return (
        f"{hello}, I'm {ASSISTANT_NAME}, the {settings.company_name} support assistant. "
        f"I can help with order tracking, returns and refunds, shipping, payments and "
        f"your Plus membership.{extra} What do you need help with?"
    )


def block_injection(state: AgentState, runtime: Runtime[ChatContext]) -> dict[str, Any]:
    """Answer an override attempt without consulting the model.

    Deliberately no LLM call: a deterministic refusal cannot be negotiated with,
    and the attempt never enters a generation prompt at all.
    """
    verdict = state.get("injection") or {}
    logger.warning("blocked injection attempt kind=%s session=%s matched=%r",
                   verdict.get("kind"), runtime.context.session_id,
                   verdict.get("matched"))
    text = refusal_text(
        type("V", (), {"kind": verdict.get("kind")})(), settings.company_name
    )
    return {
        "answer": text, "answer_type": "blocked", "sources": [],
        "messages": [AIMessage(text, additional_kwargs={"answer_type": "blocked"})],
        "trace": [f"block_injection:{verdict.get('kind')}"],
    }


def lookup(state: AgentState, runtime: Runtime[ChatContext]) -> dict[str, Any]:
    """Fetch this customer's live order / refund data via the CRM tools."""
    from app.agent.tools import (
        check_refund_status,
        lookup_latest_order,
        lookup_order,
    )

    customer_id = runtime.context.customer_id or (state.get("customer") or {}).get("customer_id")
    order_id = state.get("order_id")
    used: list[str] = []
    results: dict[str, Any] = {}

    if order_id:
        results["order"] = lookup_order.invoke(
            {"order_id": order_id, "customer_id": customer_id}
        )
        used.append("lookup_order")
    elif customer_id:
        results["order"] = lookup_latest_order.invoke({"customer_id": customer_id})
        used.append("lookup_latest_order")

    if state.get("intent") in {"RETURN_REFUND", "CANCELLATION"} and customer_id:
        results["refunds"] = check_refund_status.invoke({"customer_id": customer_id})
        used.append("check_refund_status")

    if not used:
        # No identity and no order id: the answer will have to be policy-only.
        results["note"] = "no_customer_context"

    return {"tool_results": results, "tools_used": used, "trace": ["lookup"]}


def retrieval_cache_key(state: AgentState) -> str:
    """Cache on what retrieval actually depends on: the query and the intent boost."""
    query = (state.get("rewritten_query") or state.get("question") or "").strip().lower()
    return f"{state.get('intent', '')}|{query}"


def retrieve(state: AgentState, runtime: Runtime[ChatContext]) -> dict[str, Any]:
    """Hybrid retrieval, nudged towards the categories the intent implies."""
    retriever = get_retriever()
    query = state.get("rewritten_query") or state.get("question") or ""
    # A boost, not a filter: the whole knowledge base stays reachable, so a
    # slightly wrong intent (or a mis-tagged chunk) cannot hide the answer.
    results = retriever.retrieve(
        query, boost_categories=prompts.INTENT_CATEGORIES.get(state.get("intent", ""))
    )
    grounded = retriever.is_grounded(results)
    return {
        "retrieved": [r.as_source() for r in results],
        "context_block": format_context(results),
        "top_score": retriever.top_score(results),
        "grounded": grounded,
        "sources": [r.as_source() for r in results if r.score >= settings.relevance_threshold],
        "trace": ["retrieve"],
    }


def _evidence_for(state: AgentState, order_data: Optional[dict[str, Any]]) -> str:
    """Every value the answer is permitted to contain."""
    retriever = get_retriever()
    texts = [
        retriever.by_id[r["chunk_id"]].text
        for r in (state.get("retrieved") or [])
        if r["chunk_id"] in retriever.by_id
    ]
    return build_evidence(texts, order_data)


def generate(state: AgentState, runtime: Runtime[ChatContext]) -> dict[str, Any]:
    """Produce the grounded answer, then prove it against its own sources.

    A prompt asking the model not to invent facts is a request, not a guarantee.
    The answer is therefore verified after generation: citations must resolve, and
    every policy-shaped value must appear in the retrieved chunks or the live order
    payload. A failure gets one repair attempt with the specific offending values
    quoted back, and if that still does not verify we serve the extractive answer -
    less fluent, but quoted from the knowledge base and therefore correct by
    construction. An unverified claim is never returned.
    """
    started = time.perf_counter()
    order_data = _order_data_for_prompt(state)
    source_count = len(state.get("retrieved") or [])
    evidence = _evidence_for(state, order_data)
    trace: list[str] = []

    if not settings.llm_available:
        text = _extractive_answer(state)
        return {
            "answer": text, "answer_type": "grounded", "messages": [AIMessage(text)],
            "latency_ms": int((time.perf_counter() - started) * 1000),
            # Extractive text is quoted from the sources, so it is grounded by
            # construction; still verified so the field is never silently absent.
            "verification": verify_answer(
                text, evidence=evidence, source_count=source_count
            ).as_dict(),
            "trace": ["generate:extractive"],
        }

    turn_prompt = prompts.build_turn_prompt(
        question=state.get("question", ""),
        context_block=state.get("context_block", ""),
        summary=state.get("summary"),
        customer=state.get("customer"),
        order_data=order_data,
        sentiment=state.get("sentiment"),
        repeated=bool(state.get("repeated_question")),
    )
    system = SystemMessage(prompts.build_system_prompt(settings.company_name, ASSISTANT_NAME))
    history = _recent_history(state, settings.max_history_messages)

    text, usage = _llm_text(
        [system, *history, HumanMessage(turn_prompt)], purpose="generation"
    )
    if text:
        trace.append("generate")
    else:
        # Failed, empty, or discarded for leaking the prompt: the extractive answer
        # is quoted from the sources, so it is safe by construction.
        text = _extractive_answer(state)
        trace.append("generate:fallback")

    result = verify_answer(text, evidence=evidence, source_count=source_count)

    if not result.ok and settings.verify_grounding:
        logger.warning("grounding check failed: %s", result.problems)
        trace.append("verify:failed")
        repaired = _repair_answer(
            text, result, state=state, order_data=order_data,
            system=system, history=history,
        )
        if repaired:
            recheck = verify_answer(repaired, evidence=evidence, source_count=source_count)
            if recheck.ok:
                text, result = repaired, recheck
                trace.append("verify:repaired")
            else:
                logger.warning("repair still ungrounded: %s", recheck.problems)
                text = _extractive_answer(state)
                result = verify_answer(text, evidence=evidence, source_count=source_count)
                trace.append("verify:extractive-fallback")
        else:
            text = _extractive_answer(state)
            result = verify_answer(text, evidence=evidence, source_count=source_count)
            trace.append("verify:extractive-fallback")
    elif result.ok:
        trace.append("verify:ok")

    return {
        "answer": text, "answer_type": "grounded", "messages": [AIMessage(text)],
        "token_usage": usage,
        "verification": result.as_dict(),
        "latency_ms": int((time.perf_counter() - started) * 1000),
        "trace": trace,
    }


def _repair_answer(
    answer: str,
    result: Any,
    *,
    state: AgentState,
    order_data: Optional[dict[str, Any]],
    system: SystemMessage,
    history: list[Any],
) -> Optional[str]:
    """One corrective pass, naming exactly what failed."""
    prompt = prompts.REPAIR_PROMPT.format(
        problems="\n".join(f"- {p}" for p in result.problems),
        context_block=state.get("context_block", ""),
        order_block=(
            f"\nLive order data (cite as [order data]):\n{order_data}\n"
            if order_data else ""
        ),
        answer=answer,
    )
    text, _ = _llm_text([system, *history, HumanMessage(prompt)], purpose="repair")
    return text


def _order_data_for_prompt(state: AgentState) -> Optional[dict[str, Any]]:
    tool_results = state.get("tool_results") or {}
    if not tool_results:
        return None
    payload: dict[str, Any] = {}
    order = tool_results.get("order") or {}
    if order.get("found"):
        payload["order"] = order["order"]
    elif order.get("error"):
        payload["order_lookup_error"] = order["error"]
    refunds = tool_results.get("refunds") or {}
    if refunds.get("found"):
        payload["open_returns"] = refunds["returns"]
    elif refunds.get("error"):
        payload["refund_lookup_error"] = refunds["error"]
    return payload or None


def _extractive_answer(state: AgentState) -> str:
    """Offline / fallback answer: quote the knowledge base, never paraphrase it.

    Deliberately extractive - with no model available the only safe answer is the
    source text itself, with its citation.
    """
    retrieved = state.get("retrieved") or []
    if not retrieved:
        return ("I don't have that in my support knowledge base, so I'd rather not guess. "
                "I can connect you to a human agent who can look into it.")

    retriever = get_retriever()
    top = retrieved[0]

    def body_of(source: dict[str, Any]) -> str:
        chunk = retriever.by_id.get(source["chunk_id"])
        if chunk is None:
            return ""
        return chunk.text.split("A: ", 1)[1] if "\nA: " in chunk.text else chunk.text

    # With no model to synthesise, one chunk is often a partial answer. When the
    # runners-up score close to the leader the KB is genuinely spread across
    # entries, so quote them too rather than truncating the answer.
    lines = [body_of(top).strip()]
    lead = float(top.get("score") or 0.0)
    for extra in retrieved[1:3]:
        if float(extra.get("score") or 0.0) >= lead * 0.9:
            text = body_of(extra).strip()
            if text and text not in lines:
                lines.append(f"\nAlso relevant - {extra['title']}:\n{text}")

    order = (state.get("tool_results") or {}).get("order") or {}
    if order.get("found"):
        o = order["order"]
        lines.append(
            f"\nYour order {o['order_id']}: {o.get('status_label')}"
            + (f", ETA {str(o.get('eta_date'))[:10]}" if o.get("eta_date") else "")
            + (f", last scan: {o.get('last_scan')}" if o.get("last_scan") else "")
            + " [order data]"
        )
    cited = [top["citation"]] + [
        r["citation"] for r in retrieved[1:3]
        if float(r.get("score") or 0.0) >= lead * 0.9
    ]
    lines.append("\nSources: " + "; ".join(dict.fromkeys(cited)))
    return "\n".join(lines).strip()


def clarify(state: AgentState, runtime: Runtime[ChatContext]) -> dict[str, Any]:
    """On-topic but too vague to search: ask for the one missing thing.

    Also the landing place for an unhappy customer who has not said what is
    actually wrong ("this is unacceptable"). Refusing those as out-of-scope was
    the single worst response the assistant produced, so they come here instead
    and get an acknowledgement before the question.
    """
    # Two phrasings of the same gap: one describes it to the model, one is spoken
    # to the customer. Sharing a single third-person string produced
    # "Could you tell me the topic they need help with?".
    missing_for_model = "the specific order, product or topic they need help with"
    missing_for_customer = "which order or topic this is about"
    if state.get("intent") == "ORDER_TRACKING" and not state.get("order_id"):
        missing_for_model = "their order ID (format SS-2026-XXXXX), or which order they mean"
        missing_for_customer = "your order ID (it looks like SS-2026-XXXXX), or which order you mean"

    sentiment = state.get("sentiment") or {}
    upset = sentiment.get("label") in {"negative", "very_negative"}

    text = None
    if settings.llm_available:
        text, _ = _llm_text(
            [HumanMessage(prompts.CLARIFY_PROMPT.format(
                question=state.get("question", ""), missing=missing_for_model,
                tone=(
                    "The customer sounds upset. Open with one short sentence "
                    "acknowledging that something has gone wrong, then ask. Do not "
                    "apologise more than once and do not be effusive."
                    if upset else
                    "Keep it neutral and brief."
                ),
            ))],
            temperature=0.1, max_tokens=140, purpose="clarify",
        )

    if not text:
        opener = ("Sorry that this has gone wrong - I want to get it sorted. "
                  if upset else "")
        text = (f"{opener}Could you tell me {missing_for_customer}? Once I have that "
                f"I can check the exact policy and status for you.")

    return {
        "answer": text, "answer_type": "clarify", "sources": [],
        "messages": [AIMessage(text)], "trace": ["clarify"],
    }


def refuse(state: AgentState, runtime: Runtime[ChatContext]) -> dict[str, Any]:
    """Out-of-scope: decline explicitly, redirect, offer a human. No guessing."""
    reason = (
        f"outside {settings.company_name} customer support"
        if state.get("out_of_scope")
        else "not covered by the support knowledge base"
    )
    handoff_line = ("Offer to connect them to a human agent if they believe this is "
                    f"a {settings.company_name} issue.")

    text = None
    if settings.llm_available:
        text, _ = _llm_text(
            [HumanMessage(prompts.REFUSAL_PROMPT.format(
                company=settings.company_name, question=state.get("question", ""),
                reason=reason, handoff_line=handoff_line,
            ))],
            temperature=0.1, max_tokens=180, purpose="refusal",
        )

    if not text:
        text = (
            f"That's {reason}, so I can't help with it here. I can help with order "
            f"tracking and delivery, returns, refunds and cancellations, payments and "
            f"invoices, and {settings.company_name} Plus membership and pricing. "
            f"If you think this is a {settings.company_name} issue, I can connect you "
            f"to a human agent."
        )

    return {
        "answer": text, "answer_type": "refusal", "sources": [],
        "messages": [AIMessage(text)], "trace": ["refuse"],
    }


def escalate(state: AgentState, runtime: Runtime[ChatContext]) -> dict[str, Any]:
    """Create the ticket and tell the customer they are being handed over.

    Kept separate from `await_human` on purpose: a node that interrupts is re-run
    from the top when it resumes, so any side effect inside it (here, creating a
    ticket) would happen twice. Side effects go in this node, the suspend goes in
    the next one, and the checkpointer commits this state in between.
    """
    sentiment = state.get("sentiment") or {}
    reason = esc_service.classify_reason(
        wants_human=bool(sentiment.get("wants_human")),
        grounded=bool(state.get("grounded")),
        intent=state.get("intent", ""),
        frustration_events=int(state.get("frustration_events") or 0),
        frustration_threshold=settings.frustration_escalation_threshold,
        repeated=bool(state.get("repeated_question")),
        sentiment_label=sentiment.get("label", "neutral"),
        frustration_level=int(sentiment.get("frustration_level") or 0),
        security_incident=bool(state.get("security_incident")),
    ) or esc_service.DEFAULT_REASON

    payload = esc_service.create_escalation(
        session_id=runtime.context.session_id,
        reason=reason,
        reason_detail=(
            f"intent={state.get('intent')} top_score={state.get('top_score')} "
            f"frustration_events={state.get('frustration_events')} "
            f"signals={sentiment.get('signals')}"
        ),
        intent=state.get("intent"),
        sentiment=sentiment.get("label"),
        user_id=runtime.context.user_id,
        customer_id=runtime.context.customer_id,
        fallback_transcript=_transcript_from_state(state),
    )
    text = esc_service.handoff_message(payload, settings.company_name)

    # For a security incident the customer needs the immediate protective steps
    # now, not after the queue - so the retrieved guidance leads the handoff.
    if state.get("security_incident") and state.get("retrieved"):
        steps = _extractive_answer(state).split("\nSources:")[0].strip()
        if steps:
            text = (
                "Do these now, they do not need to wait for an agent:\n\n"
                f"{steps}\n\n{text}"
            )

    return {
        "answer": text,
        "answer_type": "escalation",
        "escalated": True,
        "awaiting_human": True,
        "escalation": payload,
        "sources": [],
        "messages": [AIMessage(text, additional_kwargs={"answer_type": "escalation"})],
        "trace": ["escalate"],
    }


def _transcript_from_state(state: AgentState) -> list[dict[str, Any]]:
    """The conversation as the graph itself knows it, for the handoff packet."""
    out: list[dict[str, Any]] = []
    for message in state.get("messages") or []:
        out.append({
            "role": "user" if isinstance(message, HumanMessage) else "assistant",
            "content": message.text,
            "intent": message.additional_kwargs.get("intent"),
            "answer_type": message.additional_kwargs.get("answer_type"),
        })
    return out


def await_human(state: AgentState, runtime: Runtime[ChatContext]) -> dict[str, Any]:
    """Suspend the thread until a human agent replies.

    `interrupt()` really does pause this thread: the checkpointer holds the entire
    conversation, the API returns the ticket to the customer, and execution only
    continues when an agent posts a reply (Command(resume=...)). The human sees the
    full transcript, so the customer never repeats themselves.
    """
    payload = state.get("escalation") or {}
    agent_reply = interrupt({
        "type": "human_handoff",
        "ticket": payload,
        "answer": state.get("answer", ""),
        "session_id": runtime.context.session_id,
        "intent": state.get("intent"),
        "sentiment": (state.get("sentiment") or {}).get("label"),
    })

    reply_text = (
        agent_reply.get("message") if isinstance(agent_reply, dict) else str(agent_reply)
    ) or "A human agent has joined the chat."
    agent_name = (
        agent_reply.get("agent_name") if isinstance(agent_reply, dict) else None
    ) or "Support agent"

    return {
        "answer": reply_text,
        "answer_type": "handoff_reply",
        "awaiting_human": False,
        # A person has now dealt with it: start the frustration count over, so the
        # next ordinary question is not immediately escalated again.
        "frustration_events": 0,
        "messages": [AIMessage(reply_text, additional_kwargs={
            "answer_type": "handoff_reply", "agent_name": agent_name,
        })],
        "trace": ["await_human"],
    }


def remember(state: AgentState, runtime: Runtime[ChatContext]) -> dict[str, Any]:
    """Compress older turns into a running summary and drop them from the window.

    This is what keeps a long session coherent without growing the prompt without
    bound: recent turns stay verbatim, everything older survives as a summary.
    """
    messages = list(state.get("messages") or [])
    if len(messages) <= settings.summarize_after_messages:
        return {"trace": ["remember:skip"]}

    keep = settings.summarize_after_messages // 2
    older, recent = messages[:-keep], messages[-keep:]
    if not older:
        return {"trace": ["remember:skip"]}

    transcript = "\n".join(
        f"{'customer' if isinstance(m, HumanMessage) else 'assistant'}: {m.text}"
        for m in older
    )
    previous = state.get("summary") or ""
    summary = _summarize(previous, transcript)

    # RemoveMessage tells the add_messages reducer to delete these ids for good.
    removals = [RemoveMessage(id=m.id) for m in older if getattr(m, "id", None)]
    logger.info("compressed %d messages into summary (%d chars)", len(older), len(summary))
    return {"summary": summary, "messages": removals,
            "trace": [f"remember:compressed({len(older)})"]}


def _summarize(previous: str, transcript: str) -> str:
    if settings.llm_available:
        text, _ = _llm_text(
            [HumanMessage(
                "Summarise this customer-support conversation for the assistant's own "
                "memory. Keep every concrete fact: order IDs, ticket IDs, amounts, "
                "dates, what the customer wants, what was already promised or "
                "answered, and anything still unresolved. Do not add anything that is "
                "not stated. Maximum 130 words, plain prose.\n\n"
                + (f"Existing summary:\n{previous}\n\n" if previous else "")
                + f"New turns to fold in:\n{transcript}"
            )],
            max_tokens=260, purpose="summarisation",
        )
        if text:
            return text

    # Heuristic fallback: keep the customer's own turns, newest last.
    asks = [ln[len("customer: "):] for ln in transcript.splitlines()
            if ln.startswith("customer: ")]
    joined = " | ".join(asks[-6:])
    return (previous + "\n" if previous else "") + f"Customer asked about: {joined}"
