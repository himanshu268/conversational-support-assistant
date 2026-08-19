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


@pytest.fixture
def unretire(client, admin):
    """Bring back chunks a test retired. The database is session-scoped, so a marker row
    left behind blocks the next test that tries to override the same chunk_id."""
    chunk_ids: list[str] = []
    yield chunk_ids
    for chunk_id in chunk_ids:
        for entry in client.get(f"{PREFIX}/kb/faqs").json():
            if entry["chunk_id"] == chunk_id:
                client.delete(f"{PREFIX}/kb/faqs/{entry['id']}", headers=admin)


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


# ────────────────────────────── document upload ──────────────────────────────

# Long enough to actually split. A short document packing into one chunk is correct
# behaviour, not a bug: a 200-character fragment retrieves worse than a coherent
# 600-character chunk, so the chunker merges undersized pieces on purpose.
WARRANTY_DOC = b"""# Refurbished Device Warranty

All refurbished devices are covered for 12 months from the delivery date. Coverage
begins when the courier marks the parcel delivered, not when the order was placed.
Coverage is tied to the device serial number rather than to the purchasing account,
so it survives a gift or a resale within the warranty window.

## What is excluded

Physical damage, liquid damage and unauthorised repairs are not covered. Battery wear
below 80 percent of original capacity is treated as normal use rather than a fault.
Cosmetic marks disclosed on the product page at the time of purchase are excluded,
as is any fault caused by third-party accessories or non-certified chargers.

## Making a claim

Open Account then Warranty Claims, upload a photo of the fault, and we respond within
2 business days. Approved claims are collected by our courier at no charge, and
replacement units ship within 5 business days of approval. If an identical model is
unavailable we offer the nearest equivalent specification or a full refund.

## Out of warranty repairs

Paid repairs are always quoted before any work begins, and a quote stays valid for
14 days from the date it is issued. Devices declined for repair are returned free of
charge within 7 business days. Diagnostic fees are waived when a repair is approved.

## Data and privacy

Devices are wiped to factory settings before any repair begins, so back up anything
you need first. We cannot recover data from a device once it has entered the repair
process, and no customer data is retained after a claim is closed.
"""


@pytest.fixture()
def uploaded(client, admin):
    """A document in the index, removed afterwards."""
    r = client.post(f"{PREFIX}/kb/documents", headers=admin,
                    params={"category": "returns_refunds"},
                    files={"file": ("refurb_warranty.md", WARRANTY_DOC, "text/markdown")})
    assert r.status_code == 201, r.text
    body = r.json()
    yield body
    client.delete(f"{PREFIX}/kb/documents/{body['document']['id']}", headers=admin)


def test_uploading_a_document_requires_a_login(client):
    r = client.post(f"{PREFIX}/kb/documents", params={"category": "shipping"},
                    files={"file": ("x.md", b"# Title\n\nSome body text here.", "text/markdown")})
    assert r.status_code == 401


def test_an_uploaded_document_is_chunked_and_embedded(uploaded):
    doc = uploaded["document"]
    assert doc["chunk_count"] >= 2, "a document this long should split into several chunks"
    assert doc["char_count"] > 0
    assert uploaded["reindexed_ms"] > 0
    assert len(uploaded["chunks"]) == doc["chunk_count"]
    # Chunks carry their heading, so each one is readable on its own in a prompt.
    assert all(c["heading"] for c in uploaded["chunks"])
    # And none is a fragment too small to retrieve on its own.
    assert all(c["chars"] > 100 for c in uploaded["chunks"]), \
        [c["chars"] for c in uploaded["chunks"]]


@pytest.mark.parametrize("question", [
    "how long is the warranty on a refurbished device",
    "is liquid damage covered",
    "how do I claim a warranty repair",
])
def test_document_content_becomes_retrievable(client, uploaded, question):
    body = _search(client, question)
    assert body["grounded"] is True, question
    assert any(r["chunk_id"].startswith("DOC-") for r in body["results"]), question


def test_the_assistant_answers_from_an_uploaded_document(client, uploaded):
    chat = client.post(f"{PREFIX}/chat", json={
        "message": "is liquid damage covered on a refurbished device?"}).json()
    assert chat["answer_type"] == "grounded"
    assert any(s["chunk_id"].startswith("DOC-") for s in chat["sources"])
    assert chat["verification"]["ok"] is True


def test_deleting_a_document_removes_every_chunk_it_added(client, admin):
    # A phrase only this document contains, so the check cannot pass by matching an
    # authored FAQ on the same topic.
    unique = "are devices wiped to factory settings before a repair"
    before = client.get(f"{PREFIX}/kb/overview").json()["indexed_chunks"]
    assert not _search(client, unique)["grounded"]

    created = client.post(f"{PREFIX}/kb/documents", headers=admin,
                          params={"category": "shipping"},
                          files={"file": ("temp_policy.md", WARRANTY_DOC, "text/markdown")}).json()
    doc_id = created["document"]["id"]
    assert client.get(f"{PREFIX}/kb/overview").json()["indexed_chunks"] > before
    assert _search(client, unique)["grounded"] is True

    client.delete(f"{PREFIX}/kb/documents/{doc_id}", headers=admin)
    after = client.get(f"{PREFIX}/kb/overview").json()
    assert after["indexed_chunks"] == before
    assert all(d["id"] != doc_id for d in client.get(f"{PREFIX}/kb/documents").json())
    assert not _search(client, unique)["grounded"]


def test_documents_are_listed_with_their_metadata(client, uploaded):
    docs = client.get(f"{PREFIX}/kb/documents").json()
    row = next(d for d in docs if d["id"] == uploaded["document"]["id"])
    assert row["filename"] == "refurb_warranty.md"
    assert row["chunk_count"] >= 2
    assert row["size_bytes"] == len(WARRANTY_DOC)


@pytest.mark.parametrize("filename,blob,expected", [
    ("virus.exe", b"MZ\x90\x00", "not supported"),
    ("blank.txt", b"    \n  ", "no readable text"),
])
def test_bad_uploads_are_refused_with_a_reason(client, admin, filename, blob, expected):
    r = client.post(f"{PREFIX}/kb/documents", headers=admin,
                    params={"category": "shipping"},
                    files={"file": (filename, blob, "application/octet-stream")})
    assert r.status_code == 422
    assert expected in r.json()["detail"]


def test_an_oversize_upload_is_refused(client, admin):
    from app.services.kb_admin import MAX_UPLOAD_BYTES

    big = b"This is a sentence of filler text used to exceed the upload limit. " * 40_000
    assert len(big) > MAX_UPLOAD_BYTES
    r = client.post(f"{PREFIX}/kb/documents", headers=admin,
                    params={"category": "shipping"},
                    files={"file": ("huge.txt", big, "text/plain")})
    assert r.status_code == 422
    assert "limit" in r.json()["detail"]


# ────────────────────────────── what the admin screen shows ──────────────────────────────

def test_authored_entries_expose_their_stored_answer(client):
    """The screen has to show what is actually indexed, not just a title."""
    rows = client.get(f"{PREFIX}/kb/faqs/files").json()
    entry = next(r for r in rows if r["chunk_id"] == "FAQ-009")
    assert entry["answer"], "the stored answer must be returned"
    assert "30 days" in entry["answer"]
    # The Q:/Category: framing is internal to embedding and should not leak to the UI.
    assert not entry["answer"].startswith("Q:")


def test_chunking_respects_document_structure():
    """Fixed-width splitting produces chunks that start mid-sentence and retrieve badly."""
    from app.rag.ingest import parse_document

    chunks = parse_document("doc.md", WARRANTY_DOC)
    assert len(chunks) >= 2
    assert all(c.text.strip() for c in chunks)
    # No chunk begins mid-sentence.
    assert not any(c.text.lstrip()[:1].islower() for c in chunks), \
        [c.text[:40] for c in chunks]
    # Every chunk knows which section it came from, so it reads standalone in a prompt.
    assert all(c.heading for c in chunks)


def test_a_short_document_is_kept_as_one_chunk():
    """Merging undersized pieces is deliberate: a fragment retrieves worse than a
    coherent chunk, so the chunker packs rather than splitting on a fixed width."""
    from app.rag.ingest import parse_document

    short = b"# Tiny Policy\n\nGift cards are valid for 24 months from the issue date.\n"
    chunks = parse_document("tiny.md", short)
    assert len(chunks) == 1
    assert "24 months" in chunks[0].text


@pytest.mark.parametrize("filename,blob,needle", [
    ("a.html", b"<h2>Heading</h2><p>Body &amp; more</p><script>bad()</script>", "Body & more"),
    ("a.csv", b"question,answer\nWhat is X?,X is a thing.", "X is a thing"),
    ("a.txt", b"Plain text content for the index.", "Plain text"),
])
def test_supported_formats_extract_text(filename, blob, needle):
    from app.rag.ingest import extract_text

    text = extract_text(filename, blob)
    assert needle in text
    assert "<script" not in text and "bad()" not in text


# ────────────────────────────── the sign-in affordances ──────────────────────────────

def test_the_password_field_has_a_reveal_toggle(client):
    """Typing a password blind into a demo you are evaluating is needless friction."""
    page = client.get("/admin").text
    assert 'id="pwToggle"' in page
    assert 'aria-label="Show password"' in page
    assert 'aria-pressed="false"' in page, "the toggle must expose its state, not just act"
    # The input reserves room for the button so revealed text cannot run underneath it.
    assert "padding-right:44px" in page


def test_the_page_offers_a_way_out_when_no_user_exists(client):
    """A fresh database has no users, so the pre-filled demo login fails. Sending
    someone to a terminal at that point is the wrong answer."""
    page = client.get("/admin").text
    assert 'id="registerBtn"' in page
    assert "Create this login" in page
    assert "fresh database has no users" in page


def test_registering_from_the_page_returns_a_usable_token(client):
    """What the Create this login button does, end to end."""
    import uuid

    name = f"fresh_{uuid.uuid4().hex[:8]}"
    created = client.post(f"{PREFIX}/auth/register", json={
        "username": name, "email": f"{name}@example.com",
        "password": "Sup3rSecret!", "customer_id": "CUST-10001",
    })
    assert created.status_code == 201
    headers = {"Authorization": f"Bearer {created.json()['access_token']}"}

    # The token must actually permit a knowledge-base write.
    body = client.post(f"{PREFIX}/kb/faqs", headers=headers, json={
        "question": "Can a freshly registered operator edit the knowledge base?",
        "answer": "Yes — any authenticated account may edit it in this build.",
        "category": "account_security",
    })
    assert body.status_code == 201
    client.delete(f"{PREFIX}/kb/faqs/{body.json()['entry']['id']}", headers=headers)


def test_a_wrong_password_is_distinguishable_from_a_missing_user(client):
    """Both are 401 from the API, so the page tells them apart by attempting a
    register: 409 means the account exists and the password is what is wrong."""
    import uuid

    name = f"exists_{uuid.uuid4().hex[:8]}"
    client.post(f"{PREFIX}/auth/register", json={
        "username": name, "email": f"{name}@example.com", "password": "Sup3rSecret!"})

    assert client.post(f"{PREFIX}/auth/login", json={
        "username": name, "password": "wrong-password"}).status_code == 401
    # Re-registering an existing username conflicts — that is the signal.
    assert client.post(f"{PREFIX}/auth/register", json={
        "username": name, "email": f"{name}@example.com",
        "password": "Sup3rSecret!"}).status_code == 409
    # A username that does not exist registers cleanly instead.
    other = f"absent_{uuid.uuid4().hex[:8]}"
    assert client.post(f"{PREFIX}/auth/register", json={
        "username": other, "email": f"{other}@example.com",
        "password": "Sup3rSecret!"}).status_code == 201


# ────────────────────────── what "retire" actually means ──────────────────────────

def test_retiring_leaves_a_row_because_the_row_IS_the_retirement(client, admin):
    """The obvious question — "why wasn't it deleted?" — has a mechanical answer.

    An authored FAQ lives in data/cleaned/knowledge_base.jsonl, which is version
    controlled and baked into the container image. There is no row to delete, so
    retiring writes a marker row that masks it during the merge. Delete that row and
    the FAQ comes back, which is why the button says Un-retire rather than Delete.
    """
    from app.rag.store import read_file_chunks

    chunk_id = "FAQ-033"
    authored = {c.chunk_id for c in read_file_chunks()}
    assert chunk_id in authored

    body = client.post(f"{PREFIX}/kb/faqs/files/{chunk_id}/disable", headers=admin).json()
    entry = body["entry"]
    try:
        # A row now exists, and it is a marker rather than content.
        assert entry["status"] == "disabled"
        assert entry["origin"] == "override"
        # The authored text is untouched on disk...
        assert chunk_id in {c.chunk_id for c in read_file_chunks()}
        # ...but it is no longer in the index.
        assert chunk_id not in [r["chunk_id"] for r in _search(client, "how much does Plus cost")["results"]]
    finally:
        restored = client.delete(f"{PREFIX}/kb/faqs/{entry['id']}", headers=admin).json()

    # Deleting the marker restores the authored entry — the opposite of deleting a FAQ.
    assert restored["deleted_chunk_id"] == chunk_id
    assert chunk_id in [r["chunk_id"] for r in _search(client, "how much does Plus cost")["results"]]


def test_a_runtime_entry_by_contrast_is_deleted_outright(client, admin, db):
    """Nothing masks it, so there is nothing to restore — it is simply gone."""
    from app.db import KBEntry

    created = client.post(f"{PREFIX}/kb/faqs", headers=admin, json={
        "question": "Do you gift wrap orders?",
        "answer": "Gift wrapping is available at checkout for a flat fee of INR 79.",
        "category": "payments_billing",
    }).json()["entry"]

    query = "do you gift wrap orders"
    assert created["chunk_id"] in [r["chunk_id"] for r in _search(client, query)["results"]]

    client.delete(f"{PREFIX}/kb/faqs/{created['id']}", headers=admin)
    db.expire_all()
    assert db.get(KBEntry, created["id"]) is None
    # Assert the chunk is gone, not that the query stops matching anything: "gift" still
    # hits the authored gift-card FAQ, so the query remains grounded on other content.
    assert created["chunk_id"] not in [r["chunk_id"] for r in _search(client, query)["results"]]


def test_the_ui_labels_the_action_by_what_it_does_not_by_the_verb(client):
    """A retired row's button previously said "Delete" while restoring the entry."""
    page = client.get("/admin").text
    assert "Un-retire" in page
    assert "Revert to authored" in page
    assert "the text still exists in <code>data/</code>" in page
    # And the authored-table confirm explains why a file entry cannot just be removed.
    assert "version-controlled" in page and "baked into the image" in page


# ────────────── retiring removes a chunk, not a fact ──────────────

def test_a_retired_chunk_is_never_used_to_generate_an_answer(client, admin):
    """The guarantee: a retired entry cannot reach the model's context."""
    body = client.post(f"{PREFIX}/kb/faqs/files/FAQ-033/disable", headers=admin).json()
    try:
        assert body["still_answered_by"]["retired_chunk_excluded"] is True

        # Not retrievable...
        found = _search(client, "how much does Plus cost per year")
        assert "FAQ-033" not in [r["chunk_id"] for r in found["results"]]

        # ...and not cited by a live answer.
        chat = client.post(f"{PREFIX}/chat", json={
            "message": "how much does Plus cost per year?"}).json()
        assert "FAQ-033" not in [s["chunk_id"] for s in chat["sources"]]
    finally:
        client.delete(f"{PREFIX}/kb/faqs/{body['entry']['id']}", headers=admin)


def test_retiring_reports_what_still_answers_the_question(client, admin):
    """FAQ-033 and the membership policy both state the annual price, so retiring the
    FAQ leaves the question answerable. That looks like a failed retirement unless the
    response says so — which is the whole point of this field."""
    body = client.post(f"{PREFIX}/kb/faqs/files/FAQ-033/disable", headers=admin).json()
    try:
        survived = body["still_answered_by"]
        assert survived["still_answered"] is True
        assert survived["by"], "the surviving chunks must be named, not just counted"
        assert all(b["score"] >= 0.3 for b in survived["by"])
        assert "FAQ-033" not in [b["chunk_id"] for b in survived["by"]]
    finally:
        client.delete(f"{PREFIX}/kb/faqs/{body['entry']['id']}", headers=admin)


def test_the_fact_only_disappears_once_every_chunk_stating_it_is_retired(client, admin):
    """Retiring the FAQ and the policy section together does remove the figure."""
    from app.rag.store import read_file_chunks

    needle = "1,499"
    stating = [c.chunk_id for c in read_file_chunks() if needle in c.text]
    assert len(stating) > 1, "this test only means something if the fact is duplicated"

    created = []
    try:
        for chunk_id in stating:
            created.append(client.post(
                f"{PREFIX}/kb/faqs/files/{chunk_id}/disable", headers=admin
            ).json()["entry"]["id"])

        chat = client.post(f"{PREFIX}/chat", json={
            "message": "how much does Plus cost per year?"}).json()
        assert needle not in chat["answer"]
        assert not any(c in [s["chunk_id"] for s in chat["sources"]] for c in stating)
    finally:
        for entry_id in created:
            client.delete(f"{PREFIX}/kb/faqs/{entry_id}", headers=admin)


def test_a_stale_index_still_cannot_serve_a_retired_chunk(client, admin, db):
    """Defence in depth: the retirement takes effect even if the index is not rebuilt.

    The vector store still holds the vector until the next reindex, so a search can
    return its id — but the merged chunk list no longer knows it, and the retriever
    drops any id it cannot resolve before scoring it.
    """
    from app.rag.retriever import get_retriever
    from app.rag.store import clear_caches
    from app.services import kb_admin

    entry = kb_admin.disable_file_entry(db, "FAQ-033", note="stale-index probe")
    try:
        clear_caches()                     # forget the merged list, keep the old index
        get_retriever.cache_clear()
        retriever = get_retriever()
        assert "FAQ-033" not in retriever.by_id
        results = retriever.retrieve("how much does Plus cost per year", top_k=6)
        assert "FAQ-033" not in [r.chunk_id for r in results]
    finally:
        kb_admin.delete_entry(db, entry.id)
        kb_admin.reindex()


def test_retiring_invalidates_the_retrieval_node_cache(client, admin, db):
    """A retired chunk must not survive in a cached retrieval result.

    The `retrieve` node carries CachePolicy(ttl=300) keyed on intent + query. Before
    reindex() cleared it, the index and the retriever were both correct and the node
    simply never ran to consult them — so asking the same question again returned the
    pre-retirement chunks, and a retired FAQ kept reaching the model for five minutes.

    This test only means something if the first call populates that cache, which is why
    it asks the identical question twice.
    """
    from app.services import kb_admin

    question = "how much does Plus cost per year?"
    first = client.post(f"{PREFIX}/chat", json={"message": question}).json()
    assert "FAQ-033" in [s["chunk_id"] for s in first["sources"]], \
        "precondition: this question should retrieve FAQ-033 and cache that result"

    entry = kb_admin.disable_file_entry(db, "FAQ-033", note="cache invalidation test")
    kb_admin.reindex()
    try:
        second = client.post(f"{PREFIX}/chat", json={"message": question}).json()
        assert "FAQ-033" not in [s["chunk_id"] for s in second["sources"]], \
            "a retired chunk was served from the node cache"
    finally:
        kb_admin.delete_entry(db, entry.id)
        kb_admin.reindex()

    # And it comes back once un-retired, rather than being cached out of existence.
    third = client.post(f"{PREFIX}/chat", json={"message": question}).json()
    assert "FAQ-033" in [s["chunk_id"] for s in third["sources"]]


def test_adding_a_faq_also_invalidates_the_cache(client, admin):
    """Same failure in the other direction: a question asked before an entry existed
    would keep returning the cached miss."""
    question = "do you deliver to hotels and serviced apartments?"
    before = client.post(f"{PREFIX}/chat", json={"message": question}).json()

    created = client.post(f"{PREFIX}/kb/faqs", headers=admin, json={
        "question": "Do you deliver to hotels and serviced apartments?",
        "answer": ("Yes. Add the room number or reservation name to the address line and "
                   "the courier will hold the parcel at reception if you are out."),
        "category": "shipping",
    }).json()
    try:
        after = client.post(f"{PREFIX}/chat", json={"message": question}).json()
        assert created["entry"]["chunk_id"] in [s["chunk_id"] for s in after["sources"]]
        assert after["sources"] != before["sources"]
    finally:
        client.delete(f"{PREFIX}/kb/faqs/{created['entry']['id']}", headers=admin)


# ────────────── an edit must win over the chunk it duplicates ──────────────

def test_the_context_tells_the_model_when_each_source_was_updated(client, admin):
    """Without this the model has only each document's own version string to go on, and
    a FAQ edited today reads as "an older FAQ" beside a policy stamped v4.2."""
    from app.rag.retriever import format_context, get_retriever

    retriever = get_retriever()
    block = format_context(retriever.retrieve("what is your return policy", top_k=4))
    assert "updated=" in block


def test_every_source_date_is_the_same_comparable_format(client):
    """A FAQ carries an ISO date and the policy documents write theirs in prose. Asking
    the model to compare two formats to decide which is newer is a way to get it wrong."""
    import re

    from app.rag.store import read_file_chunks

    dated = [c for c in read_file_chunks() if c.last_updated]
    assert dated
    for chunk in dated:
        assert re.fullmatch(r"20\d\d-\d{2}-\d{2}", chunk.last_updated), \
            f"{chunk.chunk_id} has a non-ISO date: {chunk.last_updated!r}"


def test_the_prompt_has_a_rule_for_two_sources_disagreeing(client):
    from app.agent.prompts import build_system_prompt

    prompt = build_system_prompt("ShopSphere", "Aria")
    assert "the later `updated`" in prompt
    assert "updated" in prompt
    # The date decides it, and nothing about how official a source sounds does.
    assert "sounds more official" in prompt.lower()


def test_editing_a_faq_reports_the_duplicate_it_does_not_silence(client, admin, cleanup):
    """FAQ-009 and the returns policy both state the return window, so editing the FAQ
    leaves the policy saying something else. The response names it."""
    override = client.post(f"{PREFIX}/kb/faqs", headers=admin, json={
        "question": "What is your return policy?",
        "answer": ("Most items can be returned within 5 days of delivery. Electronics "
                   "have a 1-day window."),
        "category": "returns_refunds", "chunk_id": "FAQ-009",
    }).json()
    cleanup.append(override["entry"]["id"])

    others = override["still_answered_by"]
    assert others is not None, "an edit that duplicates a policy section must say so"
    assert others["still_answered"] is True
    assert any(b["chunk_id"].startswith("POL-RETURNS") for b in others["by"])
    # The dates are reported too, since that is what decides which source wins.
    assert all(b["last_updated"] for b in others["by"])


def test_the_edited_answer_is_the_one_retrieved(client, admin, cleanup):
    """The edit must actually reach the model's context, whatever it then says about the
    conflict."""
    override = client.post(f"{PREFIX}/kb/faqs", headers=admin, json={
        "question": "What is your return policy?",
        "answer": ("Most items can be returned within 5 days of delivery. Electronics "
                   "have a 1-day window."),
        "category": "returns_refunds", "chunk_id": "FAQ-009",
    }).json()
    cleanup.append(override["entry"]["id"])

    from app.rag.retriever import get_retriever

    retriever = get_retriever()
    hit = next(r for r in retriever.retrieve("what is your return policy", top_k=6)
               if r.chunk_id == "FAQ-009")
    assert "5 days" in hit.text
    assert "30 days" not in hit.text
    # And the edited chunk is dated more recently than the policy it contradicts.
    policy = next(r for r in retriever.retrieve("return window", top_k=6)
                  if r.chunk_id.startswith("POL-RETURNS"))
    assert hit.last_updated > policy.last_updated


# ─────────── superseding: an edit cannot fix what another document says ───────────

def test_editing_one_entry_cannot_change_what_another_document_says(client, admin, cleanup):
    """The premise behind supersede, asserted so it cannot quietly stop being true."""
    override = client.post(f"{PREFIX}/kb/faqs", headers=admin, json={
        "question": "What is your return policy?",
        "answer": "Most items can be returned within 5 days of delivery.",
        "category": "returns_refunds", "chunk_id": "FAQ-009",
    }).json()
    cleanup.append(override["entry"]["id"])

    from app.rag.store import load_chunks

    policy = next(c for c in load_chunks() if c.chunk_id == "POL-RETURNS-S02")
    assert "30 calendar days" in policy.text, "the stale figure is still retrievable"


def test_supersede_retires_the_stale_chunk_and_proves_it(client, admin, unretire):
    unretire.append("POL-RETURNS-S02")
    r = client.post(f"{PREFIX}/kb/faqs/supersede", headers=admin, json={
        "keep": "FAQ-009", "retire": ["POL-RETURNS-S02"],
        "verify_question": "what is your return policy?",
    })
    assert r.status_code == 200
    d = r.json()
    assert d["retired"] == ["POL-RETURNS-S02"]
    assert d["still_reachable"] == [], "a retired chunk must not be retrievable"
    assert d["indexed_chunks"] and d["reindexed_ms"] is not None

    from app.rag.store import load_chunks

    assert not any(c.chunk_id == "POL-RETURNS-S02" for c in load_chunks())


def test_supersede_refuses_to_retire_the_entry_it_is_promoting(client, admin, unretire):
    """A caller that passes `keep` in `retire` would otherwise delete its own answer."""
    unretire.append("POL-RETURNS-S02")
    d = client.post(f"{PREFIX}/kb/faqs/supersede", headers=admin, json={
        "keep": "FAQ-009", "retire": ["FAQ-009", "POL-RETURNS-S02"],
    }).json()
    assert "FAQ-009" not in d["retired"]
    assert d["retired"] == ["POL-RETURNS-S02"]

    from app.rag.store import load_chunks

    assert any(c.chunk_id == "FAQ-009" for c in load_chunks())


def test_supersede_reports_what_it_actually_checked(client, admin, unretire):
    """The probe rows are the evidence; a bare success claim would be worth nothing."""
    unretire.append("POL-RETURNS-S02")
    d = client.post(f"{PREFIX}/kb/faqs/supersede", headers=admin, json={
        "keep": "FAQ-009", "retire": ["POL-RETURNS-S02"],
        "verify_question": "how long do I have to return an item?",
    }).json()
    probed = {p["question"] for p in d["probes"]}
    assert "how long do I have to return an item?" in probed
    # The retired chunk's own question is probed too, not only the one supplied.
    assert len(d["probes"]) >= 2
    for row in d["probes"]:
        assert set(row) >= {"question", "keep_in_top_k", "answered_by"}


def test_supersede_404s_on_an_unknown_keep(client, admin):
    r = client.post(f"{PREFIX}/kb/faqs/supersede", headers=admin, json={
        "keep": "NO-SUCH-CHUNK", "retire": ["POL-RETURNS-S02"],
    })
    assert r.status_code == 404


def test_supersede_requires_auth(client):
    r = client.post(f"{PREFIX}/kb/faqs/supersede", json={
        "keep": "FAQ-009", "retire": ["POL-RETURNS-S02"],
    })
    assert r.status_code in (401, 403)


def test_supersede_records_why_the_chunk_was_retired(client, admin, unretire):
    unretire.append("POL-RETURNS-S02")
    client.post(f"{PREFIX}/kb/faqs/supersede", headers=admin, json={
        "keep": "FAQ-009", "retire": ["POL-RETURNS-S02"],
    })
    row = next(e for e in client.get(f"{PREFIX}/kb/faqs").json()
               if e["chunk_id"] == "POL-RETURNS-S02")
    assert row["status"] == "disabled"
    assert "superseded by FAQ-009" in (row.get("note") or "")


def test_editing_a_policy_section_keeps_it_a_policy_section(client, admin, cleanup):
    """Overriding POL-RETURNS-S02 used to relabel it "FAQ POL-RETURNS-S02 - ...", so a
    corrected policy section was cited to the customer as though it were a FAQ."""
    r = client.post(f"{PREFIX}/kb/faqs", headers=admin, json={
        "question": "Return window",
        "answer": "Most products may be returned within 5 days of the delivery timestamp.",
        "category": "returns_refunds", "chunk_id": "POL-RETURNS-S02",
    }).json()
    cleanup.append(r["entry"]["id"])

    from app.rag.store import load_chunks

    chunk = next(c for c in load_chunks() if c.chunk_id == "POL-RETURNS-S02")
    assert chunk.doc_type == "policy"
    assert chunk.citation == "Return & Refund Policy v4.2, section 1: Return window"
    assert not chunk.citation.startswith("FAQ ")
    assert "5 days" in chunk.text
    assert not chunk.text.startswith("Q: "), "policy prose must not be rewrapped as Q/A"
    # The header line survives; only the body is replaced.
    assert chunk.text.startswith("Return & Refund Policy (v4.2) - Return window")
    # And the edit date is the one thing it does take from the edit.
    assert chunk.last_updated


def test_editing_a_faq_is_unchanged_by_that_fix(client, admin, cleanup):
    """A FAQ override already reproduced the cleaner's citation exactly, so inheriting
    metadata must be a no-op there."""
    from app.rag.store import read_file_chunks

    authored = next(c for c in read_file_chunks() if c.chunk_id == "FAQ-009")
    r = client.post(f"{PREFIX}/kb/faqs", headers=admin, json={
        "question": authored.title,
        "answer": "Most items can be returned within 5 days of delivery.",
        "category": "returns_refunds", "chunk_id": "FAQ-009",
    }).json()
    cleanup.append(r["entry"]["id"])

    from app.rag.store import load_chunks

    chunk = next(c for c in load_chunks() if c.chunk_id == "FAQ-009")
    assert chunk.doc_type == "faq"
    assert chunk.citation == authored.citation
    assert chunk.text.startswith("Q: ")


def test_the_prompt_forbids_mentioning_the_superseded_figure(client):
    from app.agent.prompts import build_system_prompt

    prompt = build_system_prompt("ShopSphere", "Aria").lower()
    assert "do not mention it" in prompt
    assert "earlier version" in prompt          # named as a phrase to avoid
    # And it must still refuse to invent a winner when recency cannot decide.
    assert "same" in prompt and "unresolvable" in prompt


# ── the figure scan: retrieval cannot find a fact stated in another context ──

def test_the_figure_scan_finds_what_retrieval_cannot(client):
    """The membership terms promise Plus members a 45-day return window. Neither the
    FAQ's question nor its new answer retrieves that chunk at a usable rank, so the
    retrieval-based conflict report misses it entirely."""
    from app.rag.retriever import get_retriever
    from app.services.kb_admin import competing_figures

    answer = ("Most items can be returned within 5 days of delivery if unused. "
              "Electronics have a 1-day window.")
    retrieved = {
        r.chunk_id
        for q in ["What is your return policy?", answer]
        for r in get_retriever().retrieve(q, top_k=6)
    }
    assert "POL-MEMBERSHIP-S03" not in retrieved, "premise: retrieval does not find it"

    found = {h["chunk_id"] for h in
             competing_figures("What is your return policy?", answer, "FAQ-009")}
    assert "POL-MEMBERSHIP-S03" in found


def test_the_figure_scan_ignores_the_same_number_about_something_else(client):
    """The membership terms also say members are notified 30 days before a price change.
    Same number, same unit, different fact — and reporting it would train an operator to
    ignore the report."""
    from app.services.kb_admin import competing_figures

    found = {h["chunk_id"] for h in competing_figures(
        "What is your return policy?",
        "Most items can be returned within 5 days of delivery.",
        "FAQ-009",
    )}
    assert "POL-MEMBERSHIP-S09" not in found
    # Delivery-attempt and account-deletion windows are not return windows either.
    assert "POL-SHIPPING-S04" not in found
    assert "FAQ-045" not in found


def test_the_figure_scan_requires_the_topic_to_govern_the_number(client):
    """Co-occurrence in the same chunk is not enough - it produced 7 hits where 3 were
    real. The topic word has to sit within a clause of the figure."""
    from app.services import kb_admin

    text = "Account -> Privacy -> Delete Account. Data is purged after 30 days."
    assert kb_admin._figures(text) == {("30", "day")}
    found = {h["chunk_id"] for h in kb_admin.competing_figures(
        "What is your return policy?",
        "Most items can be returned within 5 days.",
        "FAQ-009",
    )}
    assert len(found) <= 4, f"the scan has gone imprecise again: {found}"


def test_an_edit_reports_both_kinds_of_conflict(client, admin, cleanup):
    """They find different things, so a write reports them separately."""
    r = client.post(f"{PREFIX}/kb/faqs", headers=admin, json={
        "question": "What is your return policy?",
        "answer": ("Most items can be returned within 5 days of delivery if unused. "
                   "Electronics have a 1-day window."),
        "category": "returns_refunds", "chunk_id": "FAQ-009",
    }).json()
    cleanup.append(r["entry"]["id"])

    same_question = {b["chunk_id"] for b in r["still_answered_by"]["by"]}
    other_context = {h["chunk_id"] for h in r["competing_figures"]}
    assert same_question, "retrieval-based report should fire"
    assert other_context, "figure-scan report should fire"
    assert other_context - same_question, "the scan must add something retrieval missed"
    for hit in r["competing_figures"]:
        assert hit["figures"], "each hit names the number that clashes"


def test_a_figureless_answer_reports_no_competing_figures(client, admin, cleanup):
    """No numbers in the edit means nothing to clash with - and no noise."""
    r = client.post(f"{PREFIX}/kb/faqs", headers=admin, json={
        "question": "Do you have a physical store I can visit?",
        "answer": "ShopSphere is online only and does not operate physical stores.",
        "category": "shipping",
    }).json()
    cleanup.append(r["entry"]["id"])
    assert r["competing_figures"] is None
