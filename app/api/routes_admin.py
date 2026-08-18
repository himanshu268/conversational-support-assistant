"""Operational endpoints: health, analytics, escalation queue, KB inspection."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app import __version__
from app.config import get_settings
from app.db import ChatSession, Escalation, Feedback, MessageLog, get_db
from app.llm import provider_health
from app.rag.retriever import get_retriever
from app.rag.store import build_index, clear_caches, read_manifest
from app.schemas import AnalyticsResponse, HealthResponse
from app.services import escalation as esc_service
from app.services.analytics import summary

router = APIRouter(tags=["admin"])
settings = get_settings()


@router.get("/health", response_model=HealthResponse)
def health(db: Session = Depends(get_db)) -> HealthResponse:
    """Config, index and data counts. Does not call the LLM provider."""
    def total(model) -> int:
        return int(db.execute(select(func.count()).select_from(model)).scalar_one())

    counts = {
        "sessions": total(ChatSession), "messages": total(MessageLog),
        "feedback": total(Feedback), "escalations": total(Escalation),
    }
    index: dict = {"error": "index not built - run scripts/build_index.py"}
    try:
        index = {**read_manifest(), **get_retriever().stats()}
    except Exception as exc:                                  # pragma: no cover
        index = {"error": str(exc)[:200]}
    return HealthResponse(
        status="ok", version=__version__,
        provider={"configured": settings.describe()}, index=index, counts=counts,
    )


@router.get("/health/provider")
def health_provider() -> dict:
    """Live provider reachability - makes one cheap call to the configured LLM."""
    return provider_health()


@router.get("/analytics", response_model=AnalyticsResponse)
def analytics(db: Session = Depends(get_db)) -> AnalyticsResponse:
    """Volumes, intent mix, sentiment mix, grounding, satisfaction, KB gaps."""
    return AnalyticsResponse.model_validate(summary(db))


@router.get("/escalations")
def list_escalations(
    status_filter: Optional[str] = Query(default=None, alias="status"),
    limit: int = 100,
    db: Session = Depends(get_db),
) -> list[dict]:
    """The human-agent queue, newest first, with the attached transcript."""
    stmt = select(Escalation).order_by(Escalation.created_at.desc()).limit(limit)
    if status_filter:
        stmt = select(Escalation).where(Escalation.status == status_filter).order_by(
            Escalation.created_at.desc()
        ).limit(limit)
    rows = db.execute(stmt).scalars().all()
    return [
        {
            "ticket_id": r.ticket_id, "session_id": r.session_id, "reason": r.reason,
            "priority": r.priority, "status": r.status, "intent": r.intent,
            "sentiment": r.sentiment, "queue_position": r.queue_position,
            "created_at": r.created_at, "transcript_turns": len(r.transcript or []),
            "reason_detail": r.reason_detail,
        }
        for r in rows
    ]


@router.get("/escalations/{ticket_id}")
def get_escalation(ticket_id: str, db: Session = Depends(get_db)) -> dict:
    row = db.execute(
        select(Escalation).where(Escalation.ticket_id == ticket_id)
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown ticket {ticket_id}")
    return {
        "ticket_id": row.ticket_id, "session_id": row.session_id, "reason": row.reason,
        "reason_detail": row.reason_detail, "priority": row.priority,
        "status": row.status, "intent": row.intent, "sentiment": row.sentiment,
        "queue_position": row.queue_position, "created_at": row.created_at,
        "transcript": row.transcript or [],
    }


@router.post("/escalations/{ticket_id}/resolve")
def resolve_escalation(ticket_id: str, note: str = "") -> dict:
    if not esc_service.resolve(ticket_id, note):
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown ticket {ticket_id}")
    return {"ticket_id": ticket_id, "status": "resolved"}


# ------------------------------------------------------------------ knowledge base

@router.get("/kb/stats")
def kb_stats() -> dict:
    return {**read_manifest(), **get_retriever().stats(),
            "relevance_threshold": settings.relevance_threshold,
            "hybrid_dense_weight": settings.hybrid_dense_weight}


@router.get("/kb/search")
def kb_search(
    q: str = Query(min_length=2, description="query to run against the knowledge base"),
    top_k: int = Query(default=5, ge=1, le=20),
    category: Optional[str] = None,
) -> dict:
    """Raw retrieval output: dense score, sparse score and the fused score.

    Useful for tuning the threshold and for showing exactly why an answer was
    grounded or refused.
    """
    retriever = get_retriever()
    results = retriever.retrieve(
        q, top_k=top_k, categories=[category] if category else None
    )
    return {
        "query": q,
        "grounded": retriever.is_grounded(results),
        "top_score": retriever.top_score(results),
        "relevance_threshold": settings.relevance_threshold,
        "results": [{**r.as_source(), "text": r.text} for r in results],
    }


@router.post("/kb/reindex")
def kb_reindex(force: bool = True) -> dict:
    """Rebuild the FAISS index (after editing the knowledge base)."""
    # Order matters: drop the cached chunk list and vector store first, otherwise
    # build_index re-embeds the *cached* chunks and the retriever is rebuilt around
    # the old index - the endpoint reported success and changed nothing.
    clear_caches()
    manifest = build_index(force=force)
    clear_caches()
    get_retriever.cache_clear()
    stats = get_retriever().stats()
    return {"status": "rebuilt", "manifest": manifest, "loaded": stats}


@router.get("/graph")
def graph_diagram() -> dict:
    """The compiled conversation graph, as Mermaid."""
    from app.agent.graph import get_app, mermaid

    return {"nodes": list(get_app().get_graph().nodes), "mermaid": mermaid()}
