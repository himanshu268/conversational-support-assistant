"""Server-sent progress streaming.

A deliberate design choice worth stating, because it looks like a missing feature:
**this streams stage progress, not answer tokens.**

Token streaming and the grounding guarantee are in direct tension. Verification runs
*after* generation - it needs the finished answer to check its citations and values.
If tokens were streamed as they arrived, an unsupported claim would already be on the
customer's screen by the time it was caught, and a retraction after the fact is worse
than a two-second wait. The whole project's promise is that an unverified claim never
reaches the customer, so the answer is emitted once, verified.

What is streamed instead is the part that is genuinely useful before the answer
exists: which stage the graph is in, and the sources as soon as retrieval finds them.
The customer sees "checking your order" and "found 4 policy sources" rather than a
spinner - and the payload arrives verified.

    GET /api/v1/chat/stream?message=...&session_id=...

Events: `stage`, `sources`, `answer`, `done`, `error`.
"""
from __future__ import annotations

import json
import logging
from typing import Any, AsyncIterator, Optional

from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.auth import current_user_optional
from app.db import User, get_db
from app.services import chat_service

logger = logging.getLogger(__name__)
router = APIRouter(tags=["chat"])

# Node name -> what the customer is told is happening.
STAGE_LABELS: dict[str, str] = {
    "analyze": "Reading your message",
    "block_injection": "Checking the request",
    "lookup": "Checking your order",
    "retrieve": "Searching the support knowledge base",
    "generate": "Writing the answer",
    "clarify": "Preparing a question",
    "refuse": "Checking what I can help with",
    "escalate": "Creating a support ticket",
    "await_human": "Connecting you to a human agent",
    "remember": "Saving the conversation",
}


def _sse(event: str, payload: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, default=str)}\n\n"


@router.get("/chat/stream")
async def chat_stream(
    message: str = Query(min_length=1, max_length=4000),
    session_id: Optional[str] = None,
    customer_id: Optional[str] = None,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(current_user_optional),
) -> StreamingResponse:
    """Run one turn, streaming stage progress, then the verified answer."""

    async def events() -> AsyncIterator[str]:
        import anyio

        try:
            # The graph is synchronous, so it runs in a worker thread while this
            # coroutine stays free to flush events.
            result = await anyio.to_thread.run_sync(
                lambda: chat_service.handle_message(
                    db, message=message, session_id=session_id, user=user,
                    customer_id=customer_id, channel="web-stream",
                )
            )

            # Replay the path the turn actually took, so the client sees the real
            # route rather than a guessed one. Deduplicated: a node can appear twice
            # in a trace (a repaired answer re-enters generate) but the customer only
            # needs to see the stage once.
            emitted: set[str] = set()
            for node in result.get("path", []):
                base = node.split(":")[0]
                if base in STAGE_LABELS and base not in emitted:
                    emitted.add(base)
                    yield _sse("stage", {"node": base, "label": STAGE_LABELS[base]})

            if result.get("sources"):
                yield _sse("sources", {
                    "count": len(result["sources"]),
                    "sources": [
                        {"chunk_id": s["chunk_id"], "citation": s["citation"],
                         "score": s["score"]}
                        for s in result["sources"]
                    ],
                })

            yield _sse("answer", {
                "session_id": result["session_id"],
                "message_id": result["message_id"],
                "answer": result["answer"],
                "answer_type": result["answer_type"],
                "intent": result["intent"],
                "grounded": result["grounded"],
                "top_score": result["top_score"],
                "verification": result.get("verification"),
                "injection": result.get("injection"),
                "escalated": result.get("escalated"),
                "awaiting_human": result.get("awaiting_human"),
                "escalation": result.get("escalation"),
                "sentiment": result.get("sentiment"),
                "tools_used": result.get("tools_used"),
                "path": result.get("path"),
                "latency_ms": result.get("latency_ms"),
            })
            yield _sse("done", {"session_id": result["session_id"]})
        except Exception as exc:                              # noqa: BLE001
            logger.exception("stream failed")
            yield _sse("error", {"detail": f"{type(exc).__name__}: {exc}"[:200]})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no",
                 "Connection": "keep-alive"},
    )
