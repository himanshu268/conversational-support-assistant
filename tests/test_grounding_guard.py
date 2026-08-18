"""Runtime grounding verification: does an unsupported claim ever reach the customer?

These test the property the whole project is built around. The offline evaluation
*measures* hallucination; this module proves it is *prevented* — including when the
model is actively uncooperative.
"""
from __future__ import annotations

import pytest

from app.agent.verify import (
    build_evidence,
    citations_in,
    claim_dates,
    claim_numbers,
    claim_ranges,
    verify_answer,
)

SOURCES = [
    "Q: How long does a refund take?\nA: UPI and wallets 1-2 business days, "
    "debit/credit card 3-5 business days, net-banking 5-7 business days.",
    "Return & Refund Policy v4.2 - Return window: 30 calendar days; "
    "electronics and appliances 15 days; Plus members 45 days.",
]
ORDER = {"order_id": "SS-2026-48211", "eta_date": "2026-08-19T06:31:35+00:00",
         "total": 8999}
EVIDENCE = build_evidence(SOURCES, ORDER)


def _verify(answer: str, source_count: int = 2):
    return verify_answer(answer, evidence=EVIDENCE, source_count=source_count)


# ────────────────────────── supported answers pass ──────────────────────────

@pytest.mark.parametrize("answer", [
    "Card refunds take 3-5 business days [1].",
    "The return window is 30 calendar days [2]; electronics get 15 days [2].",
    "Plus members have 45 days to return an item [2].",
    "Your order SS-2026-48211 arrives 2026-08-19 [order data].",
    "The order total was 8999 [order data] and refunds take 1-2 days on UPI [1].",
    "Refunds land in three to five business days [1].",       # paraphrased, no digits
])
def test_a_supported_answer_verifies(answer):
    result = _verify(answer)
    assert result.ok, result.problems


def test_range_endpoints_count_as_supported():
    """A source saying "3-5 business days" supports an answer saying "5 days"."""
    assert _verify("Allow up to 5 business days [1].").ok


# ────────────────────────── fabrications are caught ──────────────────────────

def test_an_invented_fee_is_caught():
    result = _verify("A 12% restocking fee applies [2].")
    assert not result.ok
    assert "12" in result.unsupported_numbers


def test_an_invented_window_is_caught():
    result = _verify("Refunds take 7-10 business days [1].")
    assert not result.ok
    assert "7-10" in result.unsupported_ranges


def test_an_invented_date_is_caught():
    result = _verify("It will arrive by 2026-12-25 [order data].")
    assert not result.ok
    assert "2026-12-25" in result.unsupported_dates


def test_a_citation_to_a_source_that_does_not_exist_is_caught():
    """Fabricated provenance is worse than no provenance."""
    result = _verify("The return window is 30 days [7].")
    assert not result.ok
    assert 7 in result.invalid_citations


def test_a_plausible_but_wrong_number_is_still_caught():
    """The dangerous case: 30 days is real policy, 60 is invented and sounds fine."""
    result = _verify("You have 60 days to return it [2].")
    assert not result.ok
    assert "60" in result.unsupported_numbers


# ────────────────────────── the checker's own precision ──────────────────────

def test_source_ids_are_not_read_as_claims():
    """"FAQ-011" must not register as the number 11."""
    assert "11" not in claim_numbers("Refunds take 3-5 days.\nSources: FAQ FAQ-011 - x")


def test_citation_markers_are_not_read_as_claims():
    assert claim_numbers("The window is 30 days [1][2].") == {"30"}


def test_a_date_is_compared_whole_not_as_three_numbers():
    assert claim_dates("ETA 2026-08-19") == {"2026-08-19"}
    assert "19" not in claim_numbers("ETA 2026-08-19")


def test_a_date_matches_the_iso_timestamp_in_the_source():
    evidence = build_evidence([], {"eta_date": "2026-08-19T06:31:35+00:00"})
    assert verify_answer("Arrives 2026-08-19 [order data].",
                         evidence=evidence, source_count=0).ok


def test_ranges_are_not_parsed_out_of_dates():
    assert claim_ranges("Due 2026-09-01.") == set()


def test_citations_are_extracted():
    assert citations_in("see [1] and [12] and [3]") == {1, 12, 3}


def test_the_extractive_footer_counts_as_provenance():
    result = _verify("The window is 30 days.\nSources: FAQ FAQ-009 - return policy")
    assert result.has_citations


def test_an_empty_answer_never_verifies():
    assert not _verify("").ok


# ────────────────────────── integration through the graph ────────────────────

def test_every_grounded_answer_carries_a_verification_result():
    from app.agent.graph import run_turn
    from app.agent.state import ChatContext

    state = run_turn(message="how long does a refund take?",
                     context=ChatContext(session_id="vg-1", customer_id="CUST-10001"))
    assert state["verification"] is not None
    assert state["verification"]["ok"] is True
    assert state["verification"]["has_citations"] is True


def test_the_api_exposes_the_verification_result(client):
    body = client.post("/api/v1/chat",
                       json={"message": "how much is Plus per year?"}).json()
    assert body["verification"]["ok"] is True
    assert body["verification"]["problems"] == []


def test_the_verification_result_is_persisted_for_audit(client, db):
    from app.db import MessageLog

    body = client.post("/api/v1/chat",
                       json={"message": "what is your return policy?"}).json()
    row = db.get(MessageLog, body["message_id"])
    assert row.verification is not None
    assert row.verified is True


def test_offline_extractive_answers_are_grounded_by_construction():
    """With no model available the answer is quoted from the sources, so it must
    always verify - there is nothing for a model to invent."""
    from app.agent.graph import run_turn
    from app.agent.state import ChatContext

    for question in ["how long does a refund take?", "how much is Plus per year?",
                     "is cash on delivery available?", "do you offer EMI?",
                     "what happens if I miss the delivery?"]:
        state = run_turn(message=question,
                         context=ChatContext(session_id=f"vg-{hash(question)}"))
        assert state["verification"]["ok"], (question, state["verification"]["problems"])
