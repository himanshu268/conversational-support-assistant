"""Chat orchestration: sessions, graph invocation, and the logging trail.

The graph owns conversational memory (checkpointed). This layer owns the durable
record: every user turn and every assistant turn is written to SQLite with its
timestamp, intent, sentiment, retrieved sources, latency and provider, which is
what makes feedback, analytics and the escalation transcript possible.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agent.graph import (
    get_thread_state,
    is_awaiting_human,
    resume_with_human_reply,
    run_turn,
)
from app.agent.state import ChatContext
from app.config import get_settings
from app.db import ChatSession, Escalation, MessageLog, User, utcnow
from app.services import escalation as esc_service

logger = logging.getLogger(__name__)
settings = get_settings()


class SessionNotFound(LookupError):
    pass


class SessionForbidden(PermissionError):
    pass


# ------------------------------------------------------------------ sessions

def get_or_create_session(
    db: Session,
    *,
    session_id: Optional[str],
    user: Optional[User],
    customer_id: Optional[str],
    channel: str = "web",
) -> ChatSession:
    if session_id:
        chat = db.get(ChatSession, session_id)
        if chat is None:
            raise SessionNotFound(session_id)
        # A logged-in user may only touch their own sessions; anonymous sessions
        # (user_id is NULL) stay open so a demo can continue without a login.
        if chat.user_id and (user is None or chat.user_id != user.id):
            raise SessionForbidden(session_id)
        return chat

    chat = ChatSession(
        user_id=user.id if user else None,
        customer_id=customer_id or (user.customer_id if user else None),
        channel=channel,
        meta={"anonymous": user is None},
    )
    db.add(chat)
    db.commit()
    db.refresh(chat)
    logger.info("session created id=%s user=%s customer=%s",
                chat.id, chat.user_id, chat.customer_id)
    return chat


def _log_message(db: Session, chat: ChatSession, **fields: Any) -> MessageLog:
    row = MessageLog(session_id=chat.id, turn_index=chat.turn_count, **fields)
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


# ------------------------------------------------------------------ main turn

def handle_message(
    db: Session,
    *,
    message: str,
    session_id: Optional[str],
    user: Optional[User],
    customer_id: Optional[str] = None,
    channel: str = "web",
) -> dict[str, Any]:
    """Run one turn end to end and return the API payload."""
    chat = get_or_create_session(
        db, session_id=session_id, user=user, customer_id=customer_id, channel=channel
    )

    # The thread is suspended waiting for a human: park the message on the ticket
    # instead of re-entering the graph (which would re-fire the interrupt).
    if is_awaiting_human(chat.id):
        return _queue_for_human(db, chat, message)

    context = ChatContext(
        session_id=chat.id,
        user_id=user.id if user else None,
        customer_id=chat.customer_id,
        channel=channel,
        display_name=(user.full_name.split()[0] if user and user.full_name else None),
        is_authenticated=user is not None,
    )

    user_row = _log_message(db, chat, role="user", content=message)

    try:
        state = run_turn(message=message, context=context)
    except Exception as exc:                                  # noqa: BLE001
        logger.exception("turn failed for session %s", chat.id)
        text = (
            "Something went wrong on my side, so I don't want to give you an answer I "
            "can't stand behind. I can connect you to a human agent."
        )
        bot_row = _log_message(
            db, chat, role="assistant", content=text, answer_type="error",
            intent="ERROR", grounded=False,
        )
        chat.last_active_at = utcnow()
        db.commit()
        return {
            "session_id": chat.id, "message_id": bot_row.id, "answer": text,
            "answer_type": "error", "intent": "ERROR", "intent_confidence": 0.0,
            "grounded": False, "top_score": 0.0, "sources": [], "sentiment": None,
            "escalated": False, "awaiting_human": False, "escalation": None,
            "tools_used": [], "turn_count": chat.turn_count, "path": ["error"],
            "latency_ms": 0, "provider": settings.llm_provider, "model": "",
            "token_usage": None, "created_at": bot_row.created_at,
            "error": f"{type(exc).__name__}",
        }

    sentiment = state.get("sentiment") or {}
    interrupts = state.get("__interrupt__") or ()
    awaiting = bool(interrupts)

    # Enrich the user turn with the analysis the graph produced for it.
    user_row.intent = state.get("intent")
    user_row.sentiment = sentiment.get("label")
    user_row.sentiment_score = sentiment.get("score")
    user_row.frustration_level = sentiment.get("frustration_level")

    bot_row = _log_message(
        db, chat,
        role="assistant",
        content=state.get("answer") or "",
        intent=state.get("intent"),
        sentiment=sentiment.get("label"),
        sentiment_score=sentiment.get("score"),
        answer_type=state.get("answer_type"),
        grounded=bool(state.get("grounded")),
        top_score=float(state.get("top_score") or 0.0),
        sources=state.get("sources") or [],
        verification=state.get("verification"),
        verified=bool((state.get("verification") or {}).get("ok")) or None,
        tools_used=state.get("tools_used") or [],
        latency_ms=int(state.get("latency_ms") or 0),
        token_usage=state.get("token_usage"),
        provider=state.get("provider"),
        model=state.get("model"),
    )

    chat.turn_count = int(state.get("turn_count") or chat.turn_count + 1)
    chat.frustration_events = int(state.get("frustration_events") or 0)
    chat.last_active_at = utcnow()
    if state.get("escalated"):
        chat.escalated = True
        chat.status = "escalated" if awaiting else "active"
    if not chat.title:
        chat.title = message[:60]
    db.commit()

    return {
        "session_id": chat.id,
        "message_id": bot_row.id,
        "answer": state.get("answer") or "",
        "answer_type": state.get("answer_type") or "grounded",
        "intent": state.get("intent") or "UNCLEAR",
        "intent_confidence": float(state.get("intent_confidence") or 0.0),
        "grounded": bool(state.get("grounded")),
        "top_score": float(state.get("top_score") or 0.0),
        "sources": state.get("sources") or [],
        "sentiment": sentiment or None,
        "verification": state.get("verification"),
        "injection": state.get("injection"),
        "escalated": bool(state.get("escalated")),
        "awaiting_human": awaiting,
        "escalation": state.get("escalation"),
        "tools_used": state.get("tools_used") or [],
        "turn_count": chat.turn_count,
        "path": state.get("trace") or [],
        "latency_ms": int(state.get("latency_ms") or 0),
        "provider": state.get("provider") or settings.llm_provider,
        "model": state.get("model") or "",
        "token_usage": state.get("token_usage"),
        "created_at": bot_row.created_at,
    }


def _queue_for_human(db: Session, chat: ChatSession, message: str) -> dict[str, Any]:
    """Session is with a human agent: attach the message, don't answer it."""
    ticket = db.execute(
        select(Escalation)
        .where(Escalation.session_id == chat.id, Escalation.status == "open")
        .order_by(Escalation.created_at.desc())
    ).scalars().first()

    user_row = _log_message(db, chat, role="user", content=message,
                            intent="AWAITING_HUMAN")
    if ticket is not None:
        ticket.transcript = esc_service.build_transcript(chat.id)

    text = (
        f"Your message has been added to ticket {ticket.ticket_id}." if ticket
        else "Your message has been added to your open support ticket."
    ) + " A human agent is reviewing this conversation and will reply here."

    payload = None
    if ticket is not None:
        _priority, explanation, ack_target = esc_service.ESCALATION_REASONS.get(
            ticket.reason, esc_service.ESCALATION_REASONS[esc_service.DEFAULT_REASON]
        )
        payload = {
            "ticket_id": ticket.ticket_id,
            "reason": ticket.reason,
            "reason_explanation": explanation,
            "priority": ticket.priority,
            "ack_target": ack_target,
            "queue_position": ticket.queue_position or 1,
            "created_at": ticket.created_at.isoformat(timespec="seconds"),
            "channels": list(esc_service.HUMAN_CHANNELS),
            "transcript_turns": len(ticket.transcript or []),
        }

    bot_row = _log_message(db, chat, role="assistant", content=text,
                           answer_type="escalation", intent="AWAITING_HUMAN",
                           grounded=True)
    chat.turn_count += 1
    chat.last_active_at = utcnow()
    db.commit()

    return {
        "session_id": chat.id, "message_id": bot_row.id, "answer": text,
        "answer_type": "escalation", "intent": "AWAITING_HUMAN",
        "intent_confidence": 1.0, "grounded": True, "top_score": 0.0,
        "sources": [], "sentiment": None, "escalated": True, "awaiting_human": True,
        "escalation": payload,
        "tools_used": [], "turn_count": chat.turn_count, "path": ["queue_for_human"],
        "latency_ms": 0, "provider": settings.llm_provider, "model": "",
        "token_usage": None, "created_at": bot_row.created_at,
        "_user_message_id": user_row.id,
    }


# ------------------------------------------------------------------ human agent

def deliver_agent_reply(
    db: Session,
    *,
    session_id: str,
    agent_message: str,
    agent_name: str = "Support agent",
) -> dict[str, Any]:
    """Resume a suspended thread with a human agent's reply."""
    chat = db.get(ChatSession, session_id)
    if chat is None:
        raise SessionNotFound(session_id)
    if not is_awaiting_human(session_id):
        raise ValueError("This session is not waiting for a human agent reply.")

    context = ChatContext(
        session_id=session_id, user_id=chat.user_id, customer_id=chat.customer_id,
        channel=chat.channel,
    )
    state = resume_with_human_reply(
        session_id=session_id, agent_message=agent_message,
        agent_name=agent_name, context=context,
    )

    row = _log_message(
        db, chat, role="assistant", content=state.get("answer") or agent_message,
        answer_type="handoff_reply", intent=state.get("intent"), grounded=True,
        provider="human", model=agent_name,
    )
    chat.status = "active"
    chat.last_active_at = utcnow()
    db.commit()

    return {
        "session_id": session_id, "message_id": row.id,
        "answer": state.get("answer") or agent_message, "answer_type": "handoff_reply",
        "agent_name": agent_name, "escalated": True, "awaiting_human": False,
        "path": state.get("trace") or [], "created_at": row.created_at,
    }


# ------------------------------------------------------------------ reads

def list_sessions(db: Session, *, user: Optional[User], limit: int = 50) -> list[ChatSession]:
    stmt = select(ChatSession).order_by(ChatSession.last_active_at.desc()).limit(limit)
    if user is not None:
        stmt = select(ChatSession).where(ChatSession.user_id == user.id).order_by(
            ChatSession.last_active_at.desc()
        ).limit(limit)
    return list(db.execute(stmt).scalars().all())


def get_session_detail(
    db: Session, *, session_id: str, user: Optional[User]
) -> dict[str, Any]:
    chat = db.get(ChatSession, session_id)
    if chat is None:
        raise SessionNotFound(session_id)
    if chat.user_id and (user is None or chat.user_id != user.id):
        raise SessionForbidden(session_id)

    messages = list(db.execute(
        select(MessageLog)
        .where(MessageLog.session_id == session_id)
        .order_by(MessageLog.created_at.asc())
    ).scalars().all())

    summary = None
    try:
        summary = (get_thread_state(session_id)["values"] or {}).get("summary")
    except Exception:                                         # pragma: no cover
        pass

    return {
        **{c.name: getattr(chat, c.name) for c in chat.__table__.columns},
        "messages": messages,
        "summary": summary,
        "awaiting_human": is_awaiting_human(session_id),
    }


def close_session(db: Session, *, session_id: str, user: Optional[User]) -> ChatSession:
    chat = db.get(ChatSession, session_id)
    if chat is None:
        raise SessionNotFound(session_id)
    if chat.user_id and (user is None or chat.user_id != user.id):
        raise SessionForbidden(session_id)
    chat.status = "closed"
    chat.last_active_at = utcnow()
    db.commit()
    return chat


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
