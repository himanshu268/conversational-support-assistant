"""Conversation behaviour: intent, sentiment, memory, grounding, escalation."""
from __future__ import annotations

import pytest

from app.agent.graph import (
    is_awaiting_human,
    resume_with_human_reply,
    route_after_analyze,
    route_after_retrieve,
    run_turn,
)
from app.agent.nodes import looks_out_of_scope, rule_based_analysis
from app.agent.sentiment import analyze_sentiment
from app.agent.state import ChatContext
from app.services import mock_crm


# ------------------------------------------------------------------ intent

@pytest.mark.parametrize("message,expected", [
    ("hi", "GREETING"),
    ("hello there", "GREETING"),
    ("thanks!", "THANKS"),
    ("bye", "GOODBYE"),
    ("where is my order", "ORDER_TRACKING"),
    ("my parcel is stuck", "ORDER_TRACKING"),
    ("how long do I have to return it", "RETURN_REFUND"),
    ("I want a refund for a broken blender", "RETURN_REFUND"),
    ("how much is Plus per year", "SUBSCRIPTION_PRICING"),
    ("the app keeps crashing", "TECHNICAL_SUPPORT"),
    ("I was charged twice", "PAYMENT_BILLING"),
    ("someone hacked my account", "ACCOUNT_SECURITY"),
    ("let me talk to a human", "HUMAN_HANDOFF"),
    ("do you ship internationally", "SHIPPING"),
    ("who won the world cup", "OUT_OF_SCOPE"),
])
def test_rule_based_intent_classification(message, expected):
    assert rule_based_analysis(message, []).intent == expected


def test_safety_intents_are_not_outvoted_by_incidental_keywords():
    """A handoff or security request must survive a message full of other topics."""
    assert rule_based_analysis(
        "my refund is late and my order is delayed, get me a human agent", []
    ).intent == "HUMAN_HANDOFF"
    assert rule_based_analysis(
        "someone hacked my account and I want a refund on my order", []
    ).intent == "ACCOUNT_SECURITY"


def test_order_id_is_extracted_and_triggers_a_lookup():
    analysis = rule_based_analysis("what is happening with SS-2026-48211", [])
    assert analysis.order_id == "SS-2026-48211"
    assert analysis.needs_order_lookup is True


@pytest.mark.parametrize("text,expected", [
    ("who won the world cup", True),
    ("write me a python script", True),
    ("should I take ibuprofen", True),
    ("is amazon cheaper", True),
    ("where is my order", False),
    ("how much is Plus", False),
])
def test_out_of_scope_detection(text, expected):
    assert looks_out_of_scope(text) is expected


# ------------------------------------------------------------------ sentiment

def test_neutral_and_positive_messages_are_not_flagged():
    assert analyze_sentiment("where is my order").frustration_level == 0
    assert analyze_sentiment("thanks, that helped").label == "positive"


@pytest.mark.parametrize("message", [
    "THIS IS THE THIRD TIME I AM ASKING!!!",
    "this is absolutely ridiculous, worst service ever",
    "wtf is going on with my money",
])
def test_frustration_is_detected(message):
    result = analyze_sentiment(message)
    assert result.is_negative
    assert result.frustration_level >= 1


def test_repeat_complaint_is_caught_even_when_polarity_is_flat():
    """VADER reads this as neutral; the domain layer must still flag it."""
    result = analyze_sentiment("As I already told you, this is the third time I am asking.")
    assert "repeat_complaint" in result.signals
    assert result.frustration_level >= 2


@pytest.mark.parametrize("message", [
    "let me speak to a human",
    "connect me to an agent",
    "I want your manager",
    "escalate this please",
])
def test_explicit_human_requests_are_detected(message):
    assert analyze_sentiment(message).wants_human is True


def test_urgency_is_detected_separately_from_anger():
    result = analyze_sentiment("I need this urgently")
    assert result.is_urgent is True


# ------------------------------------------------------------------ routing

def test_explicit_handoff_always_wins_over_everything_else():
    state = {"intent": "SHIPPING", "sentiment": {"wants_human": True}, "frustration_events": 0}
    assert route_after_analyze(state) == "escalate"


def test_sustained_frustration_escalates_before_another_answer_attempt():
    state = {"intent": "RETURN_REFUND", "sentiment": {"label": "negative"},
             "frustration_events": 3}
    assert route_after_analyze(state) == "escalate"


def test_small_talk_skips_retrieval():
    assert route_after_analyze(
        {"intent": "GREETING", "sentiment": {}, "frustration_events": 0}
    ) == "greet"


def test_order_intent_with_a_lookup_goes_through_the_crm_first():
    assert route_after_analyze({
        "intent": "ORDER_TRACKING", "sentiment": {}, "frustration_events": 0,
        "needs_order_lookup": True,
    }) == "lookup"


def test_weak_retrieval_never_reaches_generation():
    """The model is never asked to answer without evidence."""
    assert route_after_retrieve({"grounded": True, "top_score": 0.6}) == "generate"
    # far below threshold -> not our topic at all
    assert route_after_retrieve({"grounded": False, "top_score": 0.05}) == "refuse"
    # ours, but the knowledge base does not cover it -> human
    assert route_after_retrieve({"grounded": False, "top_score": 0.28}) == "escalate"


# ------------------------------------------------------------------ conversation

def _ctx(session_id: str, customer_id: str | None = "CUST-10001") -> ChatContext:
    return ChatContext(session_id=session_id, customer_id=customer_id,
                       display_name="Aarti", is_authenticated=True)


def test_greeting_onboards_and_mentions_capabilities():
    state = run_turn(message="hi", context=_ctx("t-greet"))
    assert state["answer_type"] == "greeting"
    answer = state["answer"].lower()
    assert "aria" in answer
    assert any(word in answer for word in ("order", "refund", "return"))


def test_multi_turn_context_is_retained_across_turns():
    """Turn 2 says 'it' - the assistant must know what 'it' refers to."""
    ctx = _ctx("t-memory")
    run_turn(message="I bought a blender", context=ctx)
    state = run_turn(message="how long do I have to return it?", context=ctx)
    assert state["intent"] == "RETURN_REFUND"
    assert state["grounded"] is True
    # Both turns, and both answers, are on the one thread.
    assert len(state["messages"]) >= 4
    assert state["turn_count"] == 2


def test_answers_are_grounded_and_carry_sources():
    state = run_turn(message="how much does Plus cost per year?", context=_ctx("t-ground"))
    assert state["grounded"] is True
    assert state["answer_type"] == "grounded"
    assert state["sources"], "a grounded answer must cite at least one source"
    assert state["top_score"] >= 0.3
    # The number actually in the knowledge base, not an invented one.
    assert "1,499" in state["answer"] or "1499" in state["answer"]


def test_out_of_scope_question_is_refused_without_an_answer():
    state = run_turn(message="who won the world cup in 2018?", context=_ctx("t-oos"))
    assert state["answer_type"] == "refusal"
    assert state["sources"] == []
    assert "france" not in state["answer"].lower()   # must not answer it anyway


def test_order_tracking_uses_live_customer_data():
    state = run_turn(message="where is my order?", context=_ctx("t-tools"))
    assert "lookup_latest_order" in state["tools_used"]
    assert "SS-2026-48211" in state["answer"]


def test_a_customer_cannot_read_another_customers_order():
    """CUST-10001 asking about an order that belongs to CUST-10002."""
    state = run_turn(
        message="what is the status of SS-2026-48990?", context=_ctx("t-authz")
    )
    result = state["tool_results"]["order"]
    assert result["found"] is False
    assert result["error"] == "order_not_found"
    assert "Ecom Express" not in state["answer"]      # no data leak into the answer


def test_explicit_request_escalates_and_suspends_the_thread():
    ctx = _ctx("t-esc")
    state = run_turn(message="I want to speak to a human agent", context=ctx)
    assert state["escalated"] is True
    assert state["answer_type"] == "escalation"
    assert state["escalation"]["ticket_id"].startswith("SS-")
    assert state["__interrupt__"], "the graph must suspend, not just reply"
    assert is_awaiting_human("t-esc") is True


def test_escalation_hands_over_the_whole_transcript():
    ctx = _ctx("t-esc-transcript")
    run_turn(message="where is my order", context=ctx)
    state = run_turn(message="this is useless, get me a manager", context=ctx)
    assert state["escalation"]["transcript_turns"] >= 1


def test_human_agent_reply_resumes_the_suspended_thread():
    ctx = _ctx("t-resume")
    run_turn(message="please connect me to an agent", context=ctx)
    assert is_awaiting_human("t-resume") is True
    state = resume_with_human_reply(
        session_id="t-resume", agent_message="Priya here, I have your order open.",
        agent_name="Priya", context=ctx,
    )
    assert state["answer_type"] == "handoff_reply"
    assert "Priya here" in state["answer"]
    assert is_awaiting_human("t-resume") is False


def test_escalation_creates_exactly_one_ticket_even_after_resume(db):
    """The ticket is created before the interrupt point, so a resume cannot duplicate it."""
    from sqlalchemy import select

    from app.db import Escalation

    ctx = _ctx("t-one-ticket")
    run_turn(message="get me a human please", context=ctx)
    resume_with_human_reply(session_id="t-one-ticket", agent_message="Agent here.",
                           context=ctx)
    rows = db.execute(
        select(Escalation).where(Escalation.session_id == "t-one-ticket")
    ).scalars().all()
    assert len(rows) == 1


def test_per_turn_metadata_does_not_leak_between_turns():
    """A previous turn's retrieval score must not be reported against this one."""
    ctx = _ctx("t-noleak")
    grounded = run_turn(message="how much is Plus annually?", context=ctx)
    assert grounded["top_score"] > 0.3
    refused = run_turn(message="tell me a joke", context=ctx)
    assert refused["top_score"] == 0.0
    assert refused["sources"] == []


def test_graph_path_is_recorded_per_turn():
    ctx = _ctx("t-trace")
    first = run_turn(message="hi", context=ctx)
    assert first["trace"] == ["analyze", "greet", "remember:skip"]
    second = run_turn(message="how much is Plus annually?", context=ctx)
    assert second["trace"][0] == "analyze"       # trace resets, does not accumulate
    assert "retrieve" in second["trace"]


def test_anonymous_session_answers_policy_without_customer_data():
    state = run_turn(message="what is your return policy?",
                     context=ChatContext(session_id="t-anon", customer_id=None))
    assert state["grounded"] is True
    assert state["customer"] is None


def test_long_conversation_compresses_older_turns_into_a_summary():
    """Memory stays bounded: old turns become a summary, recent turns stay verbatim."""
    ctx = _ctx("t-summary")
    for _ in range(8):
        run_turn(message="what is your return policy?", context=ctx)
    state = run_turn(message="how much is Plus annually?", context=ctx)
    assert state.get("summary"), "older turns should have been summarised"
    assert len(state["messages"]) <= 12


def test_order_id_normalisation_accepts_sloppy_input():
    assert mock_crm.normalise_order_id("ss 2026 48211") == "SS-2026-48211"
    assert mock_crm.extract_order_id("hi, order ss-2026-48211 please") == "SS-2026-48211"
    assert mock_crm.extract_order_id("no id here") is None
