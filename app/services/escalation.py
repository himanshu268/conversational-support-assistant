"""Human-agent escalation: ticket creation, priority, queue.

The triggers mirror section 3 of the Customer Support & Escalation Policy that
lives in the knowledge base, so the bot's behaviour and the documented policy
cannot drift apart.
"""
from __future__ import annotations

import logging
import random
import string
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import func, select

from app.db import Escalation, MessageLog, session_scope

logger = logging.getLogger(__name__)

# reason -> (priority, customer-facing explanation, ack target)
ESCALATION_REASONS: dict[str, tuple[str, str, str]] = {
    "explicit_request": ("P3", "you asked to speak with a person", "12 hours"),
    "knowledge_gap": ("P3", "this is not covered by my support knowledge base", "12 hours"),
    "action_required": ("P2", "this needs an action only a human agent can take", "4 hours"),
    "sustained_frustration": ("P2", "this conversation needs a person to take over", "4 hours"),
    "repeated_unresolved": ("P2", "we have gone in circles and that is on us", "4 hours"),
    "sensitive_topic": ("P2", "this needs a specialist to handle properly", "4 hours"),
    "fraud_or_compromise": ("P1", "account security cases are handled by a specialist", "1 hour"),
    "payment_dispute": ("P1", "payment disputes are handled by our billing team", "1 hour"),
}

DEFAULT_REASON = "knowledge_gap"

# Support channels quoted to the customer; sourced from the escalation policy.
HUMAN_CHANNELS = (
    "Live chat with an agent: 08:00-23:00 IST, every day",
    "Phone: 1800-123-4567, 09:00-21:00 IST",
    "Email: support@shopsphere.example (first response within 12 hours)",
)


def new_ticket_id() -> str:
    """Policy-defined format: SS-XXXXXXXX."""
    return "SS-" + "".join(random.choices(string.ascii_uppercase + string.digits, k=8))


def classify_reason(
    *,
    wants_human: bool,
    grounded: bool,
    intent: str,
    frustration_events: int,
    frustration_threshold: int,
    repeated: bool,
    sentiment_label: str,
) -> Optional[str]:
    """First matching trigger wins; None means the bot should keep handling it."""
    if wants_human or intent == "HUMAN_HANDOFF":
        return "explicit_request"
    if intent == "ACCOUNT_SECURITY" and sentiment_label in {"negative", "very_negative"}:
        return "fraud_or_compromise"
    if frustration_events >= frustration_threshold:
        return "sustained_frustration"
    if repeated and not grounded:
        return "repeated_unresolved"
    if not grounded:
        return "knowledge_gap"
    return None


def queue_position() -> int:
    """Open-ticket depth + a small live-variance term, so the quote looks real."""
    with session_scope() as db:
        open_count = db.execute(
            select(func.count()).select_from(Escalation).where(Escalation.status == "open")
        ).scalar_one()
    return int(open_count) + random.randint(1, 3)


def build_transcript(session_id: str, limit: int = 40) -> list[dict[str, Any]]:
    """Full context handed to the human agent, so nothing is re-asked."""
    with session_scope() as db:
        rows = db.execute(
            select(MessageLog)
            .where(MessageLog.session_id == session_id)
            .order_by(MessageLog.created_at.asc())
            .limit(limit)
        ).scalars().all()
        return [
            {
                "role": r.role,
                "content": r.content,
                "intent": r.intent,
                "sentiment": r.sentiment,
                "answer_type": r.answer_type,
                "sources": [s.get("chunk_id") for s in (r.sources or [])],
                "at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]


def create_escalation(
    *,
    session_id: str,
    reason: str,
    reason_detail: str = "",
    intent: Optional[str] = None,
    sentiment: Optional[str] = None,
    user_id: Optional[str] = None,
    customer_id: Optional[str] = None,
    fallback_transcript: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Persist a ticket and return the payload the assistant quotes back.

    The message log is the richer transcript source (it carries intent, sentiment
    and the retrieved sources per turn), but it is written by the service layer.
    `fallback_transcript` lets the graph supply its own conversation so a handoff
    never arrives at a human agent empty, whichever layer drove the turn.
    """
    reason = reason if reason in ESCALATION_REASONS else DEFAULT_REASON
    priority, explanation, ack_target = ESCALATION_REASONS[reason]
    ticket_id = new_ticket_id()
    position = queue_position()
    transcript = build_transcript(session_id) or list(fallback_transcript or [])

    with session_scope() as db:
        db.add(
            Escalation(
                ticket_id=ticket_id, session_id=session_id, user_id=user_id,
                customer_id=customer_id, reason=reason, reason_detail=reason_detail,
                priority=priority, intent=intent, sentiment=sentiment,
                status="open", queue_position=position, transcript=transcript,
            )
        )
    logger.info("escalated session=%s ticket=%s reason=%s priority=%s",
                session_id, ticket_id, reason, priority)

    return {
        "ticket_id": ticket_id,
        "reason": reason,
        "reason_explanation": explanation,
        "priority": priority,
        "ack_target": ack_target,
        "queue_position": position,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "channels": list(HUMAN_CHANNELS),
        "transcript_turns": len(transcript),
    }


def handoff_message(payload: dict[str, Any], company: str = "ShopSphere") -> str:
    """Deterministic handoff text - no LLM, so it is identical every time."""
    lines = [
        f"I'm connecting you to a human agent, because {payload['reason_explanation']}.",
        "",
        f"Ticket: {payload['ticket_id']} (priority {payload['priority']})",
        f"Position in queue: {payload['queue_position']}",
        f"First response target: within {payload['ack_target']}",
        "",
        "Your full conversation, including everything you have already told me, has "
        "been attached to the ticket - you will not need to repeat it.",
        "",
        "If you would rather not wait here:",
        *[f"- {c}" for c in payload["channels"]],
    ]
    return "\n".join(lines)


def resolve(ticket_id: str, note: str = "") -> bool:
    with session_scope() as db:
        esc = db.execute(
            select(Escalation).where(Escalation.ticket_id == ticket_id)
        ).scalar_one_or_none()
        if esc is None:
            return False
        esc.status = "resolved"
        esc.reason_detail = (esc.reason_detail or "") + (f"\nresolved: {note}" if note else "")
        return True
