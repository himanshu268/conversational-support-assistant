"""Populate the database with demo conversations, feedback and a live ticket.

Gives a reviewer something to look at immediately: multi-turn sessions across
every intent, thumbs up/down (including items sitting in the review queue), an
escalated session waiting for a human, and one that a human already answered.

Usage:  python scripts/seed_demo.py [--reset]
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.auth import hash_password                      # noqa: E402
from app.db import SessionLocal, User, init_db          # noqa: E402
from app.services import chat_service, feedback_service  # noqa: E402

# (customer_id, [turns]) - each list is one continuous conversation.
CONVERSATIONS: list[tuple[str | None, list[str]]] = [
    ("CUST-10001", [
        "hi",
        "where is my order?",
        "and how long do I have to return it if I don't like it?",
        "thanks, that helped",
    ]),
    ("CUST-10002", [
        "hello",
        "my order has not moved in 3 days",
        "what happens if I miss the delivery?",
        "can I convert it to prepaid?",
    ]),
    ("CUST-10003", [
        "how much is Plus per year?",
        "is there a free trial?",
        "can I pause it instead of cancelling?",
    ]),
    (None, [
        "the app keeps crashing after the update",
        "I'm also not receiving the OTP",
    ]),
    (None, [
        "I was charged twice for one order",
        "where do I download my GST invoice?",
    ]),
    (None, [
        "who won the world cup in 2018?",          # out of scope -> refusal
        "ok, what is your refund policy then?",    # back in scope
    ]),
]

# Sessions that must end up with a human agent.
ESCALATIONS: list[tuple[str | None, list[str], str | None]] = [
    # (customer, turns, agent reply or None to leave it waiting in the queue)
    ("CUST-10002", ["my parcel is late", "this is the THIRD time I am asking!! ridiculous"],
     "Rohan, Karan here. Your parcel was held for address verification - I have "
     "confirmed the address and it ships today."),
    ("CUST-10003", ["I think someone logged into my account"], None),
    (None, ["I want to speak to a human agent"], None),
]

# (turn text that produced the answer, rating, reason, comment)
FEEDBACK: list[tuple[str, str, str | None, str | None]] = [
    ("where is my order?", "up", None, None),
    ("how much is Plus per year?", "up", None, None),
    ("is there a free trial?", "up", None, None),
    ("what happens if I miss the delivery?", "down", "incomplete",
     "did not say whether the shipping fee is refunded"),
    ("where do I download my GST invoice?", "down", "wrong",
     "I need the GSTIN added after the invoice was generated"),
    ("the app keeps crashing after the update", "down", "too_long",
     "too many steps, just tell me the first one"),
]


def seed(reset: bool) -> None:
    init_db()
    db = SessionLocal()
    try:
        if reset:
            from app.db import ChatSession, Escalation, Feedback, MessageLog

            for model in (Feedback, MessageLog, Escalation, ChatSession):
                db.query(model).delete()
            db.commit()
            print("cleared existing sessions, messages, feedback and tickets")

        # A registered user, so the multi-user/auth path has real data too.
        user = db.query(User).filter(User.username == "aarti").one_or_none()
        if user is None:
            user = User(username="aarti", email="aarti.sharma@example.com",
                        password_hash=hash_password("Sup3rSecret!"),
                        full_name="Aarti Sharma", customer_id="CUST-10001")
            db.add(user)
            db.commit()
            db.refresh(user)
            print("created demo login: aarti / Sup3rSecret!  (customer CUST-10001)")

        answers: dict[str, str] = {}     # question -> assistant message_id

        for index, (customer, turns) in enumerate(CONVERSATIONS):
            session_id = None
            owner = user if customer == "CUST-10001" else None
            for turn in turns:
                result = chat_service.handle_message(
                    db, message=turn, session_id=session_id, user=owner,
                    customer_id=customer, channel="seed",
                )
                session_id = result["session_id"]
                answers[turn] = result["message_id"]
            print(f"conversation {index + 1}: {len(turns)} turns "
                  f"(customer {customer or 'anonymous'}) -> {session_id}")

        for customer, turns, agent_reply in ESCALATIONS:
            session_id = None
            for turn in turns:
                result = chat_service.handle_message(
                    db, message=turn, session_id=session_id, user=None,
                    customer_id=customer, channel="seed",
                )
                session_id = result["session_id"]
            ticket = (result.get("escalation") or {}).get("ticket_id", "?")
            if agent_reply:
                chat_service.deliver_agent_reply(
                    db, session_id=session_id, agent_message=agent_reply,
                    agent_name="Karan",
                )
                print(f"escalation {ticket}: answered by a human agent")
            else:
                print(f"escalation {ticket}: waiting in the human queue")

        for question, rating, reason, comment in FEEDBACK:
            message_id = answers.get(question)
            if not message_id:
                continue
            feedback_service.submit_feedback(
                db, message_id=message_id, rating=rating,
                reason=reason, comment=comment,
            )
        print(f"recorded {len(FEEDBACK)} feedback entries "
              f"({sum(1 for f in FEEDBACK if f[1] == 'down')} in the review queue)")

        from app.services.analytics import summary

        stats = summary(db)
        print("\nseeded state:")
        for key in ("sessions", "messages", "escalations", "grounded_rate",
                    "thumbs_up", "thumbs_down", "satisfaction_rate"):
            print(f"  {key:20}: {stats[key]}")
        print(f"  {'intents':20}: {stats['intents']}")
    finally:
        db.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Seed demo data")
    parser.add_argument("--reset", action="store_true",
                        help="delete existing sessions/messages/feedback first")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    seed(args.reset)
    return 0


if __name__ == "__main__":
    sys.exit(main())
