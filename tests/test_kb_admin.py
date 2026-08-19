"""Editing the knowledge base at runtime: add, override, retire, delete.

The property under test is not "a row was written" — it is **"the change is
searchable"**. A create that returns 201 but leaves the index untouched is a silent
failure, and this codebase has already produced that exact bug once (a reindex endpoint
that reported success and changed nothing). So most of these assert through retrieval
rather than through the database.
"""
from __future__ import annotations

import uuid

import pytest

PREFIX = "/api/v1"


@pytest.fixture(scope="module")
def admin(client):
    """A signed-in operator. Writes are refused without one."""
    name = f"kbadmin_{uuid.uuid4().hex[:8]}"
    body = client.post(f"{PREFIX}/auth/register", json={
        "username": name, "email": f"{name}@example.com", "password": "Sup3rSecret!",
    }).json()
    return {"Authorization": f"Bearer {body['access_token']}"}


@pytest.fixture()
def cleanup(client, admin):
    """Remove anything a test created, so the corpus is unchanged afterwards."""
    created: list[str] = []
    yield created
    for entry_id in created:
        client.delete(f"{PREFIX}/kb/faqs/{entry_id}", headers=admin)


def _search(client, query: str) -> dict:
    return client.get(f"{PREFIX}/kb/search",
                      params={"q": query, "top_k": 3}).json()


# ────────────────────────────── authorisation ──────────────────────────────

def test_writes_require_a_login(client):
    """The knowledge base is what every answer is grounded in. If anyone could edit
    it, they could simply insert the claim they wanted the bot to make."""
    payload = {"question": "Can anyone edit this?", "category": "shipping",
               "answer": "This should never be written without authentication."}
    assert client.post(f"{PREFIX}/kb/faqs", json=payload).status_code == 401
    assert client.put(f"{PREFIX}/kb/faqs/whatever", json={"answer": "x" * 25}).status_code == 401
    assert client.delete(f"{PREFIX}/kb/faqs/whatever").status_code == 401


def test_reads_are_open(client):
    assert client.get(f"{PREFIX}/kb/overview").status_code == 200
    assert client.get(f"{PREFIX}/kb/faqs").status_code == 200
    assert client.get(f"{PREFIX}/kb/faqs/files").status_code == 200


# ────────────────────────────── create ──────────────────────────────

def test_a_new_faq_becomes_searchable_and_answerable(client, admin, cleanup):
    question = "Do you sell refurbished laptops?"
    before = _search(client, question)
    assert not before["grounded"], "the corpus should not already answer this"

    response = client.post(f"{PREFIX}/kb/faqs", headers=admin, json={
        "question": question,
        "answer": ("Yes. Refurbished laptops are fully tested, carry a 12-month "
                   "warranty and have the standard 15-day electronics return window."),
        "category": "returns_refunds", "tags": ["refurbished", "laptop"],
    })
    assert response.status_code == 201
    body = response.json()
    cleanup.append(body["entry"]["id"])

    # The write reports its own effect rather than leaving you to check.
    assert body["reindexed_ms"] > 0
    assert body["retrieval_check"]["grounded"] is True
    assert body["retrieval_check"]["top_chunks"][0] == body["entry"]["chunk_id"]

    after = _search(client, question)
    assert after["grounded"] is True
    assert after["results"][0]["chunk_id"] == body["entry"]["chunk_id"]

    # And the assistant answers from it, with a verified citation.
    chat = client.post(f"{PREFIX}/chat", json={"message": question}).json()
    assert chat["answer_type"] == "grounded"
    assert body["entry"]["chunk_id"] in [s["chunk_id"] for s in chat["sources"]]
    assert chat["verification"]["ok"] is True


def test_creating_grows_the_indexed_corpus_by_one(client, admin, cleanup):
    before = client.get(f"{PREFIX}/kb/overview").json()["indexed_chunks"]
    body = client.post(f"{PREFIX}/kb/faqs", headers=admin, json={
        "question": "Do you offer gift wrapping at checkout?",
        "answer": "Yes, gift wrapping is available at checkout for a flat fee of INR 79.",
        "category": "payments_billing",
    }).json()
    cleanup.append(body["entry"]["id"])
    assert body["indexed_chunks"] == before + 1
    assert client.get(f"{PREFIX}/kb/overview").json()["indexed_chunks"] == before + 1


def test_the_chunk_id_is_readable_and_derived_from_the_question(client, admin, cleanup):
    body = client.post(f"{PREFIX}/kb/faqs", headers=admin, json={
        "question": "How do I redeem a promotional voucher?",
        "answer": "Add the voucher in Wallet, then it applies automatically at checkout.",
        "category": "payments_billing",
    }).json()
    cleanup.append(body["entry"]["id"])
    assert body["entry"]["chunk_id"].startswith("KB-how-do-i")


def test_an_unknown_category_is_rejected(client, admin):
    r = client.post(f"{PREFIX}/kb/faqs", headers=admin, json={
        "question": "Where does this belong?", "category": "not_a_category",
        "answer": "This category does not exist in the knowledge base taxonomy.",
    })
    assert r.status_code == 422


def test_too_short_content_is_rejected(client, admin):
    r = client.post(f"{PREFIX}/kb/faqs", headers=admin,
                    json={"question": "hi", "answer": "no", "category": "shipping"})
    assert r.status_code == 422


# ────────────────────────────── update ──────────────────────────────

def test_updating_an_answer_changes_what_the_assistant_says(client, admin, cleanup):
    created = client.post(f"{PREFIX}/kb/faqs", headers=admin, json={
        "question": "What warranty do refurbished tablets carry?",
        "answer": "Refurbished tablets carry a 6-month warranty from the delivery date.",
        "category": "returns_refunds",
    }).json()
    cleanup.append(created["entry"]["id"])

    first = client.post(f"{PREFIX}/chat", json={
        "message": "what warranty do refurbished tablets carry?"}).json()
    assert "6-month" in first["answer"]

    client.put(f"{PREFIX}/kb/faqs/{created['entry']['id']}", headers=admin, json={
        "answer": "Refurbished tablets carry a 24-month warranty from the delivery date.",
    })
    second = client.post(f"{PREFIX}/chat", json={
        "message": "what warranty do refurbished tablets carry?"}).json()
    assert "24-month" in second["answer"]
    assert "6-month" not in second["answer"]
    # The verifier must accept the new value, since it is now in the sources.
    assert second["verification"]["ok"] is True


def test_disabling_an_entry_removes_it_from_the_index(client, admin, cleanup):
    created = client.post(f"{PREFIX}/kb/faqs", headers=admin, json={
        "question": "Is there a loyalty tier above Plus?",
        "answer": "There is currently no membership tier above ShopSphere Plus.",
        "category": "subscription_pricing",
    }).json()
    entry_id, chunk_id = created["entry"]["id"], created["entry"]["chunk_id"]
    cleanup.append(entry_id)
    assert chunk_id in [r["chunk_id"] for r in _search(client, "tier above Plus")["results"]]

    client.put(f"{PREFIX}/kb/faqs/{entry_id}", headers=admin, json={"status": "disabled"})
    assert chunk_id not in [r["chunk_id"] for r in _search(client, "tier above Plus")["results"]]


def test_updating_an_unknown_entry_is_a_404(client, admin):
    r = client.put(f"{PREFIX}/kb/faqs/kb_does_not_exist", headers=admin,
                   json={"answer": "x" * 30})
    assert r.status_code == 404


# ────────────────────────────── override an authored entry ──────────────────────────────

def test_an_override_replaces_the_authored_answer(client, admin, cleanup):
    """Editing an authored FAQ without touching the file it came from."""
    original = client.post(f"{PREFIX}/chat", json={
        "message": "what is your return policy?"}).json()
    assert "30 days" in original["answer"]

    body = client.post(f"{PREFIX}/kb/faqs", headers=admin, json={
        "question": "What is your return policy?",
        "answer": "Our return window is 45 days for every category, with no exceptions.",
        "category": "returns_refunds", "chunk_id": "FAQ-009",
    }).json()
    cleanup.append(body["entry"]["id"])
    assert body["entry"]["origin"] == "override"

    overridden = client.post(f"{PREFIX}/chat", json={
        "message": "what is your return policy?"}).json()
    assert "45 days" in overridden["answer"]


def test_deleting_an_override_restores_the_authored_entry(client, admin):
    body = client.post(f"{PREFIX}/kb/faqs", headers=admin, json={
        "question": "What is your return policy?",
        "answer": "Our return window is 45 days for every category, with no exceptions.",
        "category": "returns_refunds", "chunk_id": "FAQ-009",
    }).json()
    assert "45 days" in client.post(f"{PREFIX}/chat", json={
        "message": "what is your return policy?"}).json()["answer"]

    deleted = client.delete(f"{PREFIX}/kb/faqs/{body['entry']['id']}", headers=admin).json()
    assert deleted["deleted_chunk_id"] == "FAQ-009"

    restored = client.post(f"{PREFIX}/chat", json={
        "message": "what is your return policy?"}).json()
    assert "30 days" in restored["answer"]
    assert "45 days" not in restored["answer"]


def test_two_overrides_of_the_same_chunk_conflict(client, admin, cleanup):
    first = client.post(f"{PREFIX}/kb/faqs", headers=admin, json={
        "question": "How do I start a return?",
        "answer": "Go to My Orders, choose Return, and pick a pickup slot.",
        "category": "returns_refunds", "chunk_id": "FAQ-010",
    }).json()
    cleanup.append(first["entry"]["id"])
    duplicate = client.post(f"{PREFIX}/kb/faqs", headers=admin, json={
        "question": "How do I start a return?",
        "answer": "A different override for the very same authored chunk id.",
        "category": "returns_refunds", "chunk_id": "FAQ-010",
    })
    assert duplicate.status_code == 409


# ────────────────────────────── retire an authored entry ──────────────────────────────

def test_retiring_an_authored_chunk_needs_no_file_edit(client, admin):
    chunk_id = "FAQ-033"
    assert chunk_id in [r["chunk_id"] for r in _search(client, "how much does Plus cost")["results"]]

    body = client.post(f"{PREFIX}/kb/faqs/files/{chunk_id}/disable", headers=admin).json()
    try:
        assert chunk_id not in [
            r["chunk_id"] for r in _search(client, "how much does Plus cost")["results"]
        ]
        listed = client.get(f"{PREFIX}/kb/faqs/files").json()
        row = next(r for r in listed if r["chunk_id"] == chunk_id)
        assert row["disabled"] is True
    finally:
        client.delete(f"{PREFIX}/kb/faqs/{body['entry']['id']}", headers=admin)

    # Restored once the row is gone — the file was never touched.
    assert chunk_id in [r["chunk_id"] for r in _search(client, "how much does Plus cost")["results"]]


def test_retiring_something_that_is_not_authored_is_a_404(client, admin):
    r = client.post(f"{PREFIX}/kb/faqs/files/NOPE-999/disable", headers=admin)
    assert r.status_code == 404


# ────────────────────────────── the merge contract ──────────────────────────────

def test_the_authored_corpus_is_never_written_to(client, admin, cleanup):
    """Runtime edits must not mutate data/, so the authored corpus stays a clean diff."""
    from app.rag.store import KB_PATH

    before = KB_PATH.read_bytes()
    body = client.post(f"{PREFIX}/kb/faqs", headers=admin, json={
        "question": "Do you deliver to hotels?",
        "answer": "Yes, hotel delivery works if you add the room or reservation name.",
        "category": "shipping",
    }).json()
    cleanup.append(body["entry"]["id"])
    assert KB_PATH.read_bytes() == before


def test_overview_separates_authored_from_runtime(client, admin, cleanup):
    body = client.post(f"{PREFIX}/kb/faqs", headers=admin, json={
        "question": "Can I collect an order from a store?",
        "answer": "Store collection is available at 40 locations, chosen at checkout.",
        "category": "shipping",
    }).json()
    cleanup.append(body["entry"]["id"])
    o = client.get(f"{PREFIX}/kb/overview").json()
    assert o["file_entries"] == 86
    assert o["manual_entries"] >= 1
    assert o["indexed_chunks"] == o["file_entries"] + o["manual_entries"] - o["disabled"]


def test_the_admin_page_is_served(client):
    r = client.get("/admin")
    assert r.status_code == 200
    assert "Knowledge base" in r.text
