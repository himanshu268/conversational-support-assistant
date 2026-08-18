"""The chat endpoint and session management."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.auth import current_user_optional
from app.db import User, get_db
from app.schemas import (
    AgentReplyRequest,
    ChatRequest,
    ChatResponse,
    SessionDetail,
    SessionOut,
)
from app.services import chat_service

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(
    payload: ChatRequest,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(current_user_optional),
) -> ChatResponse:
    """Send one message. Omit `session_id` to start a new conversation.

    The returned `message_id` is what you submit feedback against.
    """
    try:
        result = chat_service.handle_message(
            db,
            message=payload.message,
            session_id=payload.session_id,
            user=user,
            customer_id=payload.customer_id,
            channel=payload.channel,
        )
    except chat_service.SessionNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown session_id")
    except chat_service.SessionForbidden:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "This session belongs to another user")
    return ChatResponse.model_validate(result)


@router.get("/sessions", response_model=list[SessionOut])
def list_sessions(
    limit: int = 50,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(current_user_optional),
) -> list[SessionOut]:
    rows = chat_service.list_sessions(db, user=user, limit=limit)
    return [SessionOut.model_validate(r) for r in rows]


@router.get("/sessions/{session_id}", response_model=SessionDetail)
def session_detail(
    session_id: str,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(current_user_optional),
) -> SessionDetail:
    """Full transcript with per-turn intent, sentiment, sources and latency."""
    try:
        detail = chat_service.get_session_detail(db, session_id=session_id, user=user)
    except chat_service.SessionNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown session_id")
    except chat_service.SessionForbidden:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "This session belongs to another user")
    return SessionDetail.model_validate(detail)


@router.post("/sessions/{session_id}/close", response_model=SessionOut)
def close_session(
    session_id: str,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(current_user_optional),
) -> SessionOut:
    try:
        chat = chat_service.close_session(db, session_id=session_id, user=user)
    except chat_service.SessionNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown session_id")
    except chat_service.SessionForbidden:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "This session belongs to another user")
    return SessionOut.model_validate(chat)


@router.post("/sessions/{session_id}/agent-reply")
def agent_reply(
    session_id: str,
    payload: AgentReplyRequest,
    db: Session = Depends(get_db),
) -> dict:
    """Human-agent takeover: resumes a session suspended at the handoff point.

    This is the other half of the escalation flow - the graph is genuinely paused
    inside `await_human`, and this call resumes it with the agent's message.
    """
    try:
        return chat_service.deliver_agent_reply(
            db, session_id=session_id,
            agent_message=payload.message, agent_name=payload.agent_name,
        )
    except chat_service.SessionNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown session_id")
    except ValueError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc))
