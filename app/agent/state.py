"""LangGraph state and runtime context.

State = what persists per conversation thread (checkpointed to SQLite).
Context = what is supplied per invocation and must never be checkpointed
(who is calling, which session, which channel).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Any, Optional

from langchain.messages import AnyMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


def _merge_counts(left: dict[str, int] | None, right: dict[str, int] | None) -> dict[str, int]:
    """Reducer for the repeat-question counter: add, don't overwrite."""
    merged = dict(left or {})
    for key, value in (right or {}).items():
        merged[key] = merged.get(key, 0) + value
    return merged


def _keep_last(left: Any, right: Any) -> Any:
    """Reducer that ignores a None update, so nodes can omit a key safely."""
    return left if right is None else right


TRACE_RESET = "__turn__"


def _append_trace(left: list[str] | None, right: list[str] | None) -> list[str]:
    """Append node names; a leading TRACE_RESET starts a fresh turn's trace.

    Without the reset the trace would grow for the life of the session, which
    makes per-turn debugging (and the `path` field in the API response) useless.
    """
    right = list(right or [])
    if right and right[0] == TRACE_RESET:
        return right[1:]
    return [*(left or []), *right]


class AgentState(TypedDict, total=False):
    """Conversation state. `messages` is the multi-turn memory."""

    # ---- conversation ----
    messages: Annotated[list[AnyMessage], add_messages]
    summary: Annotated[Optional[str], _keep_last]
    turn_count: int

    # ---- analysis of the current turn ----
    question: str
    intent: str
    intent_confidence: float
    rewritten_query: str
    out_of_scope: bool
    sentiment: dict[str, Any]
    security_incident: bool                       # suspected fraud / account compromise
    help_request: bool                            # asked for help without naming a topic
    injection: Optional[dict[str, Any]]           # detected prompt-injection attempt
    frustration_events: int                       # running total for the session
    repeat_counts: Annotated[dict[str, int], _merge_counts]
    repeated_question: bool

    # ---- retrieval ----
    retrieved: list[dict[str, Any]]
    context_block: str
    top_score: float
    grounded: bool

    # ---- tools / personalisation ----
    needs_order_lookup: bool
    order_id: Optional[str]
    tools_used: list[str]
    tool_results: dict[str, Any]
    customer: Optional[dict[str, Any]]

    # ---- output ----
    answer: str
    answer_type: str            # greeting|grounded|clarify|refusal|escalation|handoff_reply
    sources: list[dict[str, Any]]
    verification: Optional[dict[str, Any]]     # runtime grounding-check result
    escalated: bool
    escalation: Optional[dict[str, Any]]
    awaiting_human: bool

    # ---- observability ----
    trace: Annotated[list[str], _append_trace]
    latency_ms: int
    provider: str
    model: str
    token_usage: Optional[dict[str, Any]]


@dataclass
class ChatContext:
    """Per-invocation context, injected via LangGraph's Runtime."""

    session_id: str
    user_id: Optional[str] = None
    customer_id: Optional[str] = None
    channel: str = "web"
    display_name: Optional[str] = None
    is_authenticated: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


ANSWER_TYPES = (
    "greeting", "grounded", "clarify", "refusal", "escalation", "handoff_reply",
    "blocked", "error",
)
