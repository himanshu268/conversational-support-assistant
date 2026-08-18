"""Logging trail, feedback capture, and the prompt-refinement loop."""
from __future__ import annotations

import pytest

PREFIX = "/api/v1"


@pytest.fixture()
def answered(client):
    """One answered turn, with its assistant message_id."""
    body = client.post(f"{PREFIX}/chat",
                       json={"message": "how long does a refund take?"}).json()
    return body


# ------------------------------------------------------------------ logging

def test_every_turn_is_logged_with_a_timestamp_and_analysis(client, db, answered):
    from app.db import MessageLog

    row = db.get(MessageLog, answered["message_id"])
    assert row is not None
    assert row.role == "assistant"
    assert row.created_at is not None                # timestamped, per the brief
    assert row.intent == "RETURN_REFUND"
    assert row.answer_type == "grounded"
    assert row.grounded is True
    assert row.top_score and row.top_score > 0.3
    assert row.sources, "retrieved sources are logged with the answer"
    assert row.provider


def test_the_user_turn_is_logged_with_its_sentiment(client, db):
    from sqlalchemy import select

    from app.db import MessageLog

    body = client.post(f"{PREFIX}/chat",
                       json={"message": "this is ridiculous, I am furious"}).json()
    rows = db.execute(
        select(MessageLog)
        .where(MessageLog.session_id == body["session_id"], MessageLog.role == "user")
    ).scalars().all()
    assert rows
    user_turn = rows[-1]
    assert user_turn.sentiment in {"negative", "very_negative"}
    assert user_turn.sentiment_score is not None
    assert user_turn.frustration_level >= 1


# ------------------------------------------------------------------ feedback

def test_thumbs_up_is_recorded_and_needs_no_review(client, answered):
    r = client.post(f"{PREFIX}/feedback",
                    json={"message_id": answered["message_id"], "rating": "up"})
    assert r.status_code == 201
    assert r.json()["review_status"] == "not_required"


def test_thumbs_down_with_text_enters_the_review_queue(client, answered):
    r = client.post(f"{PREFIX}/feedback", json={
        "message_id": answered["message_id"], "rating": "down",
        "reason": "incomplete", "comment": "did not mention COD refunds",
    })
    assert r.status_code == 201
    fb = r.json()
    assert fb["review_status"] == "pending"

    queue = client.get(f"{PREFIX}/feedback/review-queue").json()
    item = next(i for i in queue if i["feedback_id"] == fb["id"])
    # Everything needed to actually fix the answer is captured with it.
    assert item["question"] == "how long does a refund take?"
    assert item["answer"]
    assert item["intent"] == "RETURN_REFUND"
    assert item["comment"] == "did not mention COD refunds"
    assert item["retrieved_sources"]
    assert item["suggested_action"] in {
        "retrieval_gap", "grounding_gap", "scope_gap", "answer_quality"}


def test_feedback_on_an_unknown_message_is_a_404(client):
    r = client.post(f"{PREFIX}/feedback", json={"message_id": "msg_nope", "rating": "up"})
    assert r.status_code == 404


def test_invalid_rating_is_rejected(client, answered):
    r = client.post(f"{PREFIX}/feedback",
                    json={"message_id": answered["message_id"], "rating": "sideways"})
    assert r.status_code == 422


def test_review_item_can_be_actioned(client, answered):
    fb = client.post(f"{PREFIX}/feedback", json={
        "message_id": answered["message_id"], "rating": "down", "reason": "wrong"}).json()
    r = client.patch(f"{PREFIX}/feedback/{fb['id']}", json={
        "review_status": "actioned", "reviewer_note": "added a COD line to FAQ-011"})
    assert r.status_code == 200
    assert r.json()["review_status"] == "actioned"
    # Actioned items leave the pending queue.
    pending = client.get(f"{PREFIX}/feedback/review-queue").json()
    assert all(i["feedback_id"] != fb["id"] for i in pending)


# ------------------------------------------------------------------ triage logic

@pytest.mark.parametrize("grounded,top_score,answer_type,reason,expected", [
    (False, 0.10, "refusal", None, "scope_gap"),
    (False, 0.20, "escalation", None, "retrieval_gap"),
    (True, 0.65, "grounded", "wrong", "grounding_gap"),
    (True, 0.65, "grounded", "too_long", "answer_quality"),
    (True, 0.35, "grounded", "incomplete", "retrieval_gap"),
])
def test_downvotes_are_triaged_into_the_right_fix(grounded, top_score, answer_type,
                                                 reason, expected):
    from app.db import MessageLog
    from app.services.feedback_service import classify_action

    message = MessageLog(session_id="x", role="assistant", content="a",
                         grounded=grounded, top_score=top_score, answer_type=answer_type)
    assert classify_action(message, reason) == expected


# ------------------------------------------------------------------ analytics

def test_analytics_reports_volumes_quality_and_gaps(client):
    body = client.get(f"{PREFIX}/analytics").json()
    assert body["sessions"] > 0
    assert body["messages"] > 0
    assert 0.0 <= body["grounded_rate"] <= 1.0
    assert 0.0 <= body["escalation_rate"] <= 1.0, "per-session, so it cannot exceed 1"
    assert 0.0 <= body["satisfaction_rate"] <= 1.0
    assert body["intents"], "intent mix is reported"
    assert body["answer_types"]
    assert body["sentiments"]
    assert isinstance(body["knowledge_gaps"], list)


def test_top_sources_show_which_kb_entries_carry_traffic(client):
    body = client.get(f"{PREFIX}/analytics").json()
    assert body["top_sources"], "answered turns should attribute to KB chunks"
    assert all(isinstance(v, int) for v in body["top_sources"].values())
