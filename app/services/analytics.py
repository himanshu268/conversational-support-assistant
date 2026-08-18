"""Aggregate reporting over the message log."""
from __future__ import annotations

from collections import Counter
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db import ChatSession, Escalation, Feedback, MessageLog
from app.services.feedback_service import knowledge_gaps


def _count(db: Session, model, *where) -> int:
    stmt = select(func.count()).select_from(model)
    for clause in where:
        stmt = stmt.where(clause)
    return int(db.execute(stmt).scalar_one())


def summary(db: Session) -> dict[str, Any]:
    sessions = _count(db, ChatSession)
    messages = _count(db, MessageLog)
    user_messages = _count(db, MessageLog, MessageLog.role == "user")
    assistant_messages = _count(db, MessageLog, MessageLog.role == "assistant")
    escalations = _count(db, Escalation)
    # Per *session*, so a session escalated twice cannot push the rate above 1.
    escalated_sessions = _count(db, ChatSession, ChatSession.escalated.is_(True))

    # "Of the turns where the customer asked a real support question, how often
    # could we actually answer it from the knowledge base?" Greetings, clarifying
    # questions and human-agent replies are excluded - they are not KB attempts,
    # and counting them would flatter the number.
    kb_attempts = db.execute(
        select(MessageLog.answer_type)
        .where(MessageLog.role == "assistant",
               MessageLog.answer_type.in_(("grounded", "refusal", "escalation")))
    ).scalars().all()
    answered = sum(1 for a in kb_attempts if a == "grounded")
    grounded_rate = round(answered / len(kb_attempts), 4) if kb_attempts else 0.0

    up = _count(db, Feedback, Feedback.rating == "up")
    down = _count(db, Feedback, Feedback.rating == "down")
    total_fb = up + down

    avg_latency = db.execute(
        select(func.avg(MessageLog.latency_ms))
        .where(MessageLog.role == "assistant", MessageLog.latency_ms > 0)
    ).scalar()

    intents = Counter(
        i for i, in db.execute(
            select(MessageLog.intent).where(MessageLog.role == "user",
                                            MessageLog.intent.is_not(None))
        ).all()
    )
    answer_types = Counter(
        a for a, in db.execute(
            select(MessageLog.answer_type).where(MessageLog.answer_type.is_not(None))
        ).all()
    )
    sentiments = Counter(
        s for s, in db.execute(
            select(MessageLog.sentiment).where(MessageLog.role == "user",
                                               MessageLog.sentiment.is_not(None))
        ).all()
    )

    # Which knowledge-base chunks actually carry the traffic.
    source_counter: Counter[str] = Counter()
    for sources, in db.execute(
        select(MessageLog.sources).where(MessageLog.sources.is_not(None))
    ).all():
        for src in sources or []:
            if isinstance(src, dict) and src.get("chunk_id"):
                source_counter[src["chunk_id"]] += 1

    return {
        "sessions": sessions,
        "messages": messages,
        "user_messages": user_messages,
        "assistant_messages": assistant_messages,
        "escalations": escalations,
        "escalation_rate": round(escalated_sessions / sessions, 4) if sessions else 0.0,
        "grounded_rate": grounded_rate,
        "feedback_total": total_fb,
        "thumbs_up": up,
        "thumbs_down": down,
        "satisfaction_rate": round(up / total_fb, 4) if total_fb else 0.0,
        "avg_latency_ms": round(float(avg_latency or 0.0), 1),
        "intents": dict(intents.most_common()),
        "answer_types": dict(answer_types.most_common()),
        "sentiments": dict(sentiments.most_common()),
        "top_sources": dict(source_counter.most_common(10)),
        "knowledge_gaps": knowledge_gaps(db),
    }
