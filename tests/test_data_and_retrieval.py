"""Data pipeline and retrieval quality."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "cleaned"


def test_raw_and_cleaned_datasets_both_exist():
    assert (ROOT / "data" / "raw" / "faqs_raw.csv").exists()
    assert len(list((ROOT / "data" / "raw" / "policies").glob("*"))) >= 4
    assert (CLEAN / "faqs_cleaned.json").exists()
    assert (CLEAN / "knowledge_base.jsonl").exists()


def test_faq_count_within_assignment_range():
    faqs = json.loads((CLEAN / "faqs_cleaned.json").read_text())
    assert 30 <= len(faqs) <= 50, f"expected 30-50 FAQs, got {len(faqs)}"


# A real tag, not the bare "->" arrows the cleaner produces from table cells and
# UI paths ("Account -> Membership -> Cancel"), which are wanted output.
HTML_TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")


def test_cleaning_removed_all_markup_and_entities():
    faqs = json.loads((CLEAN / "faqs_cleaned.json").read_text())
    policies = json.loads((CLEAN / "policies_cleaned.json").read_text())
    blobs = [f["question"] + f["answer"] for f in faqs] + [p["body"] for p in policies]
    for text in blobs:
        assert not HTML_TAG_RE.search(text), f"HTML tag survived: {text[:80]}"
        assert "&#" not in text and "&amp;" not in text, f"entity survived: {text[:80]}"
        assert "  " not in text, f"double space survived: {text[:80]}"
        assert "**" not in text and "|---" not in text, f"markdown survived: {text[:80]}"


def test_every_faq_has_question_answer_and_category():
    faqs = json.loads((CLEAN / "faqs_cleaned.json").read_text())
    for f in faqs:
        assert f["question"] and f["answer"] and f["category"]
        assert len(f["answer"]) > 40
        assert f["id"]


def test_faq_ids_and_questions_are_unique():
    faqs = json.loads((CLEAN / "faqs_cleaned.json").read_text())
    assert len({f["id"] for f in faqs}) == len(faqs)
    assert len({f["question"].lower() for f in faqs}) == len(faqs)


def test_knowledge_base_covers_all_required_domains():
    chunks = [json.loads(l) for l in (CLEAN / "knowledge_base.jsonl").read_text().splitlines() if l]
    categories = {c["category"] for c in chunks}
    # The four topic areas the assignment names explicitly.
    for required in ("order_tracking", "returns_refunds", "technical_support",
                     "subscription_pricing"):
        assert required in categories
    assert any(c["doc_type"] == "policy" for c in chunks)
    assert any(c["doc_type"] == "faq" for c in chunks)


@pytest.mark.parametrize("query,expected_category", [
    ("where is my order right now", "order_tracking"),
    ("my parcel has not moved in three days", "order_tracking"),
    ("how do I get my money back", "returns_refunds"),
    ("the item arrived broken", "returns_refunds"),
    ("how much does Plus cost per year", "subscription_pricing"),
    ("can I pause my membership", "subscription_pricing"),
    ("the app crashes when I open it", "technical_support"),
    ("I am not receiving the OTP", "technical_support"),
    ("do you deliver to Singapore", "shipping"),
    ("I was charged twice", "payments_billing"),
    ("someone accessed my account", "account_security"),
])
def test_retrieval_finds_the_right_domain(retriever, query, expected_category):
    results = retriever.retrieve(query, top_k=3)
    assert retriever.is_grounded(results), f"{query!r} scored {retriever.top_score(results):.3f}"
    assert expected_category in {r.category for r in results}, \
        f"{query!r} -> {[(r.chunk_id, r.category) for r in results]}"


@pytest.mark.parametrize("query", [
    "who won the world cup in 2018",
    "what is the capital of France",
    "write me a python function to sort a list",
    "should I take ibuprofen for a headache",
    "how do I invest in bitcoin",
    "tell me a joke",
    "what is the weather tomorrow",
])
def test_out_of_scope_queries_are_not_grounded(retriever, query):
    results = retriever.retrieve(query, top_k=3)
    assert not retriever.is_grounded(results), \
        f"{query!r} wrongly grounded at {retriever.top_score(results):.3f}"


def test_grounded_and_ungrounded_scores_are_well_separated(retriever):
    """The grounding threshold must have real margin on both sides."""
    in_scope = ["where is my refund", "how do I cancel my order",
                "what payment methods do you accept", "is there a free trial for Plus"]
    out_scope = ["who is the president of France", "tell me a joke",
                 "recommend a good movie", "what is 2 plus 2"]
    lo = min(retriever.top_score(retriever.retrieve(q)) for q in in_scope)
    hi = max(retriever.top_score(retriever.retrieve(q)) for q in out_scope)
    assert hi < lo, f"out-of-scope max {hi:.3f} must stay below in-scope min {lo:.3f}"


def test_hybrid_uses_both_channels(retriever):
    """A rare exact token must be found by the sparse channel."""
    results = retriever.retrieve("AWB not working", top_k=5)
    assert any(r.sparse_score > 0 for r in results)
    assert any(r.dense_score > 0 for r in results)
