"""Feedback capture and the prompt-refinement loop.

A thumbs-down is only useful if you can act on it, so every downvote is stored
with the question, the answer, the retrieved sources and their scores, and is then
triaged automatically into the action that would actually fix it:

    retrieval_gap  -> the KB has no good chunk for this question: add content
    grounding_gap  -> chunks were found but the answer ignored them: fix the prompt
    scope_gap      -> we refused something we should cover: extend scope
    answer_quality -> evidence and grounding were fine: tune tone/length

Repeat downvotes on one intent raise it to a mandatory knowledge-base review,
which is what section 8 of the support policy requires.
"""
from __future__ import annotations

import logging
from collections import Counter
from typing import Any, Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import Feedback, MessageLog

logger = logging.getLogger(__name__)
settings = get_settings()

REPEAT_DOWNVOTE_REVIEW_THRESHOLD = 3


class MessageNotFound(LookupError):
    pass


def _preceding_question(db: Session, message: MessageLog) -> Optional[str]:
    """The user turn that produced this answer."""
    row = db.execute(
        select(MessageLog)
        .where(
            MessageLog.session_id == message.session_id,
            MessageLog.role == "user",
            MessageLog.created_at <= message.created_at,
        )
        .order_by(MessageLog.created_at.desc())
        .limit(1)
    ).scalars().first()
    return row.content if row else None


def classify_action(message: MessageLog, reason: Optional[str]) -> str:
    """Map a downvote onto the concrete fix it implies."""
    if reason == "off_topic" or message.answer_type == "refusal":
        return "scope_gap"
    if not message.grounded or (message.top_score or 0.0) < settings.relevance_threshold:
        return "retrieval_gap"
    if reason in {"wrong", "not_grounded"}:
        return "grounding_gap"
    if reason in {"incomplete"} and (message.top_score or 0.0) < 0.5:
        return "retrieval_gap"
    return "answer_quality"


def submit_feedback(
    db: Session,
    *,
    message_id: str,
    rating: str,
    comment: Optional[str] = None,
    reason: Optional[str] = None,
) -> Feedback:
    message = db.get(MessageLog, message_id)
    if message is None or message.role != "assistant":
        raise MessageNotFound(message_id)

    row = Feedback(
        message_id=message_id,
        session_id=message.session_id,
        rating=rating,
        comment=comment,
        reason=reason,
        # Upvotes need no triage; downvotes enter the review queue.
        review_status="not_required" if rating == "up" else "pending",
    )
    db.add(row)
    db.commit()
    db.refresh(row)

    if rating == "down":
        action = classify_action(message, reason)
        logger.info("downvote message=%s intent=%s action=%s reason=%s",
                    message_id, message.intent, action, reason)
        if _downvotes_for_intent(db, message.intent) >= REPEAT_DOWNVOTE_REVIEW_THRESHOLD:
            logger.warning(
                "intent %s has %d downvotes - mandatory knowledge-base review",
                message.intent, _downvotes_for_intent(db, message.intent),
            )
    return row


def _downvotes_for_intent(db: Session, intent: Optional[str]) -> int:
    if not intent:
        return 0
    return int(db.execute(
        select(func.count())
        .select_from(Feedback)
        .join(MessageLog, MessageLog.id == Feedback.message_id)
        .where(Feedback.rating == "down", MessageLog.intent == intent)
    ).scalar_one())


def review_queue(
    db: Session, *, status: Optional[str] = "pending", limit: int = 100
) -> list[dict[str, Any]]:
    """Disliked answers, each with the evidence needed to fix them."""
    stmt = select(Feedback).where(Feedback.rating == "down")
    if status:
        stmt = stmt.where(Feedback.review_status == status)
    rows = db.execute(stmt.order_by(Feedback.created_at.desc()).limit(limit)).scalars().all()

    items: list[dict[str, Any]] = []
    for fb in rows:
        message = db.get(MessageLog, fb.message_id)
        if message is None:
            continue
        items.append({
            "feedback_id": fb.id,
            "created_at": fb.created_at,
            "rating": fb.rating,
            "reason": fb.reason,
            "comment": fb.comment,
            "review_status": fb.review_status,
            "session_id": fb.session_id,
            "question": _preceding_question(db, message),
            "answer": message.content,
            "intent": message.intent,
            "answer_type": message.answer_type,
            "grounded": message.grounded,
            "top_score": message.top_score,
            "retrieved_sources": message.sources or [],
            "suggested_action": classify_action(message, fb.reason),
        })
    return items


def update_review(
    db: Session, *, feedback_id: str, review_status: str, reviewer_note: Optional[str] = None
) -> Feedback:
    fb = db.get(Feedback, feedback_id)
    if fb is None:
        raise MessageNotFound(feedback_id)
    fb.review_status = review_status
    if reviewer_note:
        fb.reviewer_note = reviewer_note
    db.commit()
    db.refresh(fb)
    return fb


def knowledge_gaps(db: Session, limit: int = 10) -> list[dict[str, Any]]:
    """Where the assistant is weakest: ungrounded turns and downvoted intents.

    This is the report that drives the next round of KB writing.
    """
    ungrounded = db.execute(
        select(MessageLog.intent, func.count())
        .where(MessageLog.role == "assistant", MessageLog.grounded.is_(False))
        .group_by(MessageLog.intent)
    ).all()

    downvoted = Counter(
        intent for intent, in db.execute(
            select(MessageLog.intent)
            .join(Feedback, Feedback.message_id == MessageLog.id)
            .where(Feedback.rating == "down")
        ).all()
    )

    merged: dict[str, dict[str, Any]] = {}
    for intent, count in ungrounded:
        key = intent or "UNKNOWN"
        merged[key] = {"intent": key, "ungrounded_answers": int(count), "downvotes": 0}
    for intent, count in downvoted.items():
        key = intent or "UNKNOWN"
        merged.setdefault(key, {"intent": key, "ungrounded_answers": 0, "downvotes": 0})
        merged[key]["downvotes"] = int(count)

    for row in merged.values():
        row["priority_score"] = row["ungrounded_answers"] + 2 * row["downvotes"]
        row["recommended_action"] = (
            "add or expand knowledge-base content for this intent"
            if row["ungrounded_answers"] >= row["downvotes"]
            else "review the prompt and the retrieved chunks for this intent"
        )
    return sorted(merged.values(), key=lambda r: r["priority_score"], reverse=True)[:limit]
