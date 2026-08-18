"""Feedback capture and the disliked-answer review queue."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.db import get_db
from app.schemas import (
    FeedbackOut,
    FeedbackRequest,
    ReviewQueueItem,
    ReviewUpdateRequest,
)
from app.services import feedback_service

router = APIRouter(tags=["feedback"])


@router.post("/feedback", response_model=FeedbackOut, status_code=status.HTTP_201_CREATED)
def submit_feedback(payload: FeedbackRequest, db: Session = Depends(get_db)) -> FeedbackOut:
    """Thumbs up/down (plus optional text) on one assistant message."""
    try:
        row = feedback_service.submit_feedback(
            db, message_id=payload.message_id, rating=payload.rating,
            comment=payload.comment, reason=payload.reason,
        )
    except feedback_service.MessageNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown assistant message_id")
    return FeedbackOut.model_validate(row)


@router.get("/feedback/review-queue", response_model=list[ReviewQueueItem])
def get_review_queue(
    status_filter: Optional[str] = "pending",
    limit: int = 100,
    db: Session = Depends(get_db),
) -> list[ReviewQueueItem]:
    """Every disliked answer, triaged into the fix it needs.

    `suggested_action` is one of retrieval_gap, grounding_gap, scope_gap,
    answer_quality - the feedback loop that drives prompt and KB refinement.
    """
    items = feedback_service.review_queue(db, status=status_filter, limit=limit)
    return [ReviewQueueItem.model_validate(i) for i in items]


@router.patch("/feedback/{feedback_id}", response_model=FeedbackOut)
def update_review(
    feedback_id: str, payload: ReviewUpdateRequest, db: Session = Depends(get_db)
) -> FeedbackOut:
    try:
        row = feedback_service.update_review(
            db, feedback_id=feedback_id,
            review_status=payload.review_status, reviewer_note=payload.reviewer_note,
        )
    except feedback_service.MessageNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown feedback_id")
    return FeedbackOut.model_validate(row)
