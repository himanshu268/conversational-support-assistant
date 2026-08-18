"""The conversation graph.

    START
      |
    analyze ------------------------------------------------+
      |  greeting/thanks/bye        out-of-scope             | handoff / frustration
      v                                  v           v       v
    greet                             refuse      clarify  escalate
      |                                  |           |       |
      |                                  |           |       v
      |                                  |           |  await_human --(interrupt)--> human
      |                                  |           |       |
      |            needs order data      |           |       |
      +--> lookup --> retrieve --> [grounded?] --> generate  |
      |                  ^                |                  |
      +------------------+                +--> refuse/escalate
      |                                                      |
      +------------------> remember --> END <----------------+

Why a graph rather than one big prompt:
- Routing is explicit and inspectable; every turn records the path it took.
- Refusal happens *before* generation when evidence is weak, so the model is never
  in a position to hallucinate.
- Escalation is a real suspend/resume point (LangGraph `interrupt`), so a human
  takes over mid-thread with the whole conversation intact.
- Checkpointing to SQLite gives per-session memory for free, across processes.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
from functools import lru_cache
from typing import Any, Literal, Optional

from langgraph.cache.memory import InMemoryCache
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import CachePolicy, RetryPolicy

from app.agent import nodes
from app.agent.prompts import SMALL_TALK_INTENTS
from app.agent.state import AgentState, ChatContext
from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

# One lock per conversation, not one for the whole process.
#
# The checkpointer (SqliteSaver) already guards its own writes with an internal
# lock, so a global lock is not needed for storage safety - and holding one across
# an LLM call would serialise every customer behind whoever is currently waiting on
# the provider. What does need serialising is two concurrent turns on the *same*
# thread, which would race the same checkpoint.
_session_locks: dict[str, threading.Lock] = {}
_session_locks_guard = threading.Lock()


def _lock_for(session_id: str) -> threading.Lock:
    with _session_locks_guard:
        lock = _session_locks.get(session_id)
        if lock is None:
            lock = _session_locks[session_id] = threading.Lock()
        # Bound the map so a long-lived process cannot accumulate a lock per
        # session forever; only unheld locks are dropped.
        if len(_session_locks) > 512:
            for key, value in list(_session_locks.items()):
                if key != session_id and not value.locked():
                    del _session_locks[key]
        return lock


# ------------------------------------------------------------------ routing

def route_after_analyze(
    state: AgentState,
) -> Literal["block_injection", "greet", "refuse", "clarify", "escalate", "lookup",
             "retrieve"]:
    """Decide the cheapest safe path for this turn."""
    intent = state.get("intent", "")
    sentiment = state.get("sentiment") or {}

    # First, before anything reaches a prompt: an attempt to rewrite the
    # assistant's instructions is answered deterministically and never generated.
    if state.get("injection"):
        return "block_injection"

    # An explicit ask for a person always wins - it is the one thing we must never
    # talk a customer out of.
    if intent == "HUMAN_HANDOFF" or sentiment.get("wants_human"):
        return "escalate"

    # Frustration: either it has built up over the session, or this single message
    # is already at the ceiling (shouting + a repeat complaint, say). Both mean a
    # person should take over rather than the bot trying another answer.
    frustration_now = int((sentiment.get("frustration_level") or 0))
    if (int(state.get("frustration_events") or 0) >= settings.frustration_escalation_threshold
            or frustration_now >= 3):
        return "escalate"

    if intent in SMALL_TALK_INTENTS:
        return "greet"
    if state.get("out_of_scope") or intent == "OUT_OF_SCOPE":
        return "refuse"
    if state.get("needs_order_lookup"):
        return "lookup"
    # NB: UNCLEAR still goes to retrieval. The retrieval score is a far better
    # scope detector than a keyword list (measured: in-scope >=0.40 vs
    # out-of-scope <=0.22), so we let the evidence decide whether to answer,
    # ask a clarifying question, refuse, or escalate.
    return "retrieve"


def route_after_retrieve(
    state: AgentState,
) -> Literal["generate", "refuse", "clarify", "escalate"]:
    """Answer only with evidence; otherwise clarify, refuse, or escalate."""
    # A suspected account compromise goes to a specialist even when the knowledge
    # base could answer it (escalation policy 3f). Retrieval already ran, so the
    # handoff can still lead with the immediate protective steps.
    if state.get("security_incident"):
        return "escalate"
    if state.get("grounded"):
        return "generate"

    upset = (state.get("sentiment") or {}).get("label") in {"negative", "very_negative"}
    # Two ways a message can retrieve nothing and still obviously belong here: the
    # customer is venting, or they have asked for help without saying what about.
    # Both were being told the topic was "outside ShopSphere support", which is the
    # worst answer the assistant can give to someone who came to the right place.
    wants_help = upset or bool(state.get("help_request"))

    if float(state.get("top_score") or 0.0) < settings.out_of_scope_score_ceiling:
        return "clarify" if wants_help else "refuse"
    # Ours, but the message was too vague to match anything: ask before escalating.
    if state.get("intent") == "UNCLEAR" or wants_help:
        return "clarify"
    return "escalate"


# ------------------------------------------------------------------ build

# A provider hiccup should cost a retry, not the customer's turn. Nodes that call
# the model or the network get a bounded backoff; the deterministic nodes do not
# need one, and retrying a node with a side effect (escalate) would duplicate it.
LLM_RETRY = RetryPolicy(max_attempts=3, initial_interval=0.5, backoff_factor=2.0,
                        jitter=True)


def build_graph() -> StateGraph:
    builder = StateGraph(AgentState, context_schema=ChatContext)

    builder.add_node("analyze", nodes.analyze, retry_policy=LLM_RETRY)
    builder.add_node("block_injection", nodes.block_injection)
    builder.add_node("greet", nodes.greet, retry_policy=LLM_RETRY)
    builder.add_node("lookup", nodes.lookup)
    # Retrieval is pure: the same query in one session returns the same chunks, so a
    # repeated question costs an embed + search once rather than every time.
    builder.add_node(
        "retrieve", nodes.retrieve,
        cache_policy=CachePolicy(ttl=300, key_func=nodes.retrieval_cache_key),
    )
    builder.add_node("generate", nodes.generate, retry_policy=LLM_RETRY)
    builder.add_node("clarify", nodes.clarify, retry_policy=LLM_RETRY)
    builder.add_node("refuse", nodes.refuse, retry_policy=LLM_RETRY)
    builder.add_node("escalate", nodes.escalate)          # creates a ticket: never retry
    builder.add_node("await_human", nodes.await_human)
    builder.add_node("remember", nodes.remember, retry_policy=LLM_RETRY)

    builder.add_edge(START, "analyze")
    builder.add_conditional_edges(
        "analyze",
        route_after_analyze,
        {
            "block_injection": "block_injection", "greet": "greet", "refuse": "refuse",
            "clarify": "clarify", "escalate": "escalate", "lookup": "lookup",
            "retrieve": "retrieve",
        },
    )
    builder.add_edge("lookup", "retrieve")
    builder.add_conditional_edges(
        "retrieve",
        route_after_retrieve,
        {"generate": "generate", "refuse": "refuse", "clarify": "clarify",
         "escalate": "escalate"},
    )

    # Ticket first, then suspend: keeps the side effect out of the interrupting node.
    builder.add_edge("escalate", "await_human")

    # Every terminal answer passes through memory compression.
    for node in ("greet", "generate", "clarify", "refuse", "block_injection",
                 "await_human"):
        builder.add_edge(node, "remember")
    builder.add_edge("remember", END)
    return builder


@lru_cache(maxsize=1)
def _checkpointer() -> SqliteSaver:
    """SQLite checkpointer: session memory that survives a process restart."""
    conn = sqlite3.connect(str(settings.checkpoint_db_path), check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    saver = SqliteSaver(conn)
    saver.setup()
    logger.info("checkpointer ready at %s", settings.checkpoint_db_path)
    return saver


@lru_cache(maxsize=1)
def get_app():
    """Compiled graph, memoised per process."""
    app = build_graph().compile(
        checkpointer=_checkpointer(),
        cache=InMemoryCache(),
        name="shopsphere-support",
    )
    logger.info("graph compiled with nodes: %s", list(app.get_graph().nodes))
    return app


# ------------------------------------------------------------------ invocation

def thread_config(session_id: str, **extra: Any) -> dict[str, Any]:
    return {"configurable": {"thread_id": session_id, **extra}}


def run_turn(
    *,
    message: str,
    context: ChatContext,
) -> dict[str, Any]:
    """Run one customer turn. Returns the final state (plus any interrupt)."""
    from langchain.messages import HumanMessage

    app = get_app()
    config = thread_config(context.session_id)
    # Serialise turns within one conversation; different sessions run in parallel.
    with _lock_for(context.session_id):
        return app.invoke(
            {"messages": [HumanMessage(message)]},
            config=config,
            context=context,
        )


def resume_with_human_reply(
    *,
    session_id: str,
    agent_message: str,
    agent_name: str = "Support agent",
    context: Optional[ChatContext] = None,
) -> dict[str, Any]:
    """Deliver a human agent's reply into a suspended thread."""
    from langgraph.types import Command

    app = get_app()
    ctx = context or ChatContext(session_id=session_id)
    with _lock_for(session_id):
        return app.invoke(
            Command(resume={"message": agent_message, "agent_name": agent_name}),
            config=thread_config(session_id),
            context=ctx,
        )


def get_thread_state(session_id: str) -> dict[str, Any]:
    """Inspect a thread: values, pending interrupts, next node."""
    snapshot = get_app().get_state(thread_config(session_id))
    return {
        "values": snapshot.values,
        "next": list(snapshot.next),
        "interrupts": [i.value for i in (snapshot.interrupts or ())],
        "created_at": snapshot.created_at,
    }


def is_awaiting_human(session_id: str) -> bool:
    """True when the thread is suspended inside the escalation node."""
    try:
        snapshot = get_app().get_state(thread_config(session_id))
    except Exception:                                         # pragma: no cover
        return False
    return bool(snapshot.interrupts) or "await_human" in tuple(snapshot.next or ())


def mermaid() -> str:
    """Graph diagram, used in the README and the /admin/graph endpoint."""
    return get_app().get_graph().draw_mermaid()
