"""Knowledge-base editing: create, update, disable and delete FAQs at runtime.

The knowledge base has two layers, and keeping them separate is the whole design:

* **Authored baseline** - `data/raw/` cleaned into `data/cleaned/knowledge_base.jsonl`,
  committed to git and reviewable as a diff.
* **Runtime edits** - the `kb_entries` table, which adds new entries, overrides
  file-based ones by `chunk_id`, or disables them.

A write here re-embeds the corpus, because a knowledge base you cannot search is not a
knowledge base. At 86 chunks a full rebuild takes about two seconds, which is why it is
synchronous and unconditional rather than a queued job - see `reindex()` for what would
change at a corpus size where that stops being true.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import KBDocument, KBEntry, new_id
from app.services.mock_crm import _iso  # noqa: F401  (kept for date helpers parity)

logger = logging.getLogger(__name__)

# Mirrors the categories in the authored corpus; an entry outside them would never be
# reachable by the intent-to-category boost.
CATEGORIES: tuple[str, ...] = (
    "order_tracking", "returns_refunds", "shipping", "technical_support",
    "subscription_pricing", "payments_billing", "account_security",
)

CATEGORY_LABELS = {
    "order_tracking": "Order Tracking & Delivery Status",
    "returns_refunds": "Returns, Refunds & Cancellation",
    "shipping": "Shipping & Delivery",
    "technical_support": "Technical Support",
    "subscription_pricing": "Subscription & Pricing",
    "payments_billing": "Payments & Billing",
    "account_security": "Account & Security",
}


class KBEntryNotFound(LookupError):
    pass


class DuplicateChunkId(ValueError):
    pass


def _slug(question: str) -> str:
    words = re.findall(r"[a-z0-9]+", (question or "").lower())[:4]
    return "-".join(words) or "entry"


def next_chunk_id(db: Session, question: str) -> str:
    """A readable, stable id: KB-how-do-i-track. Suffixed if it collides."""
    base = f"KB-{_slug(question)}"[:40]
    existing = {
        row for (row,) in db.execute(
            select(KBEntry.chunk_id).where(KBEntry.chunk_id.like(f"{base}%"))
        ).all()
    }
    if base not in existing:
        return base
    for n in range(2, 100):
        candidate = f"{base}-{n}"
        if candidate not in existing:
            return candidate
    return f"KB-{new_id('x').split('_')[1]}"


# ------------------------------------------------------------------ reads

def list_entries(
    db: Session, *, status: Optional[str] = None, category: Optional[str] = None
) -> list[KBEntry]:
    stmt = select(KBEntry).order_by(KBEntry.updated_at.desc())
    if status:
        stmt = stmt.where(KBEntry.status == status)
    if category:
        stmt = stmt.where(KBEntry.category == category)
    return list(db.execute(stmt).scalars().all())


def get_entry(db: Session, entry_id: str) -> KBEntry:
    row = db.get(KBEntry, entry_id)
    if row is None:
        row = db.execute(
            select(KBEntry).where(KBEntry.chunk_id == entry_id)
        ).scalar_one_or_none()
    if row is None:
        raise KBEntryNotFound(entry_id)
    return row


def file_chunks() -> list[dict[str, Any]]:
    """The authored baseline, as plain dicts, without DB overrides applied."""
    from app.rag.store import read_file_chunks

    return [
        {
            "chunk_id": c.chunk_id, "question": c.title, "category": c.category,
            "category_label": c.category_label, "doc_type": c.doc_type,
            "citation": c.citation, "tags": c.tags, "text": c.text,
        }
        for c in read_file_chunks()
    ]


def overview(db: Session) -> dict[str, Any]:
    """What the admin screen needs in one call."""
    from app.rag.store import load_chunks

    rows = list_entries(db)
    files = file_chunks()
    effective = load_chunks()
    docs = list_documents(db)
    return {
        "documents": len(docs),
        "document_chunks": sum(1 for r in rows if r.origin == "document"),
        "file_entries": len(files),
        "file_faqs": sum(1 for c in files if c["doc_type"] == "faq"),
        "file_policy_sections": sum(1 for c in files if c["doc_type"] == "policy"),
        "manual_entries": sum(1 for r in rows if r.origin == "manual"),
        "overrides": sum(1 for r in rows if r.origin == "override"),
        "disabled": sum(1 for r in rows if r.status == "disabled"),
        "indexed_chunks": len(effective),
        "categories": list(CATEGORIES),
    }


# ------------------------------------------------------------------ writes

def create_entry(
    db: Session,
    *,
    question: str,
    answer: str,
    category: str,
    tags: Optional[list[str]] = None,
    chunk_id: Optional[str] = None,
    note: Optional[str] = None,
    author_id: Optional[str] = None,
) -> KBEntry:
    """Add a new FAQ, or override a file-based one by supplying its chunk_id."""
    if category not in CATEGORIES:
        raise ValueError(f"category must be one of {', '.join(CATEGORIES)}")

    file_ids = {c["chunk_id"] for c in file_chunks()}
    if chunk_id:
        if db.execute(
            select(KBEntry.id).where(KBEntry.chunk_id == chunk_id)
        ).first() is not None:
            raise DuplicateChunkId(chunk_id)
        origin = "override" if chunk_id in file_ids else "manual"
    else:
        chunk_id = next_chunk_id(db, question)
        origin = "manual"

    row = KBEntry(
        chunk_id=chunk_id, question=question.strip(), answer=answer.strip(),
        category=category, tags=sorted({t.strip().lower() for t in (tags or []) if t.strip()}),
        status="active", origin=origin, note=note, author_id=author_id,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    logger.info("kb entry created chunk_id=%s origin=%s", row.chunk_id, row.origin)
    return row


def update_entry(
    db: Session,
    entry_id: str,
    *,
    question: Optional[str] = None,
    answer: Optional[str] = None,
    category: Optional[str] = None,
    tags: Optional[list[str]] = None,
    status: Optional[str] = None,
    note: Optional[str] = None,
) -> KBEntry:
    row = get_entry(db, entry_id)
    if category is not None:
        if category not in CATEGORIES:
            raise ValueError(f"category must be one of {', '.join(CATEGORIES)}")
        row.category = category
    if question is not None:
        row.question = question.strip()
    if answer is not None:
        row.answer = answer.strip()
    if tags is not None:
        row.tags = sorted({t.strip().lower() for t in tags if t.strip()})
    if status is not None:
        if status not in {"active", "disabled"}:
            raise ValueError("status must be active or disabled")
        row.status = status
    if note is not None:
        row.note = note
    db.commit()
    db.refresh(row)
    logger.info("kb entry updated chunk_id=%s status=%s", row.chunk_id, row.status)
    return row


def disable_file_entry(
    db: Session, chunk_id: str, *, note: Optional[str] = None,
    author_id: Optional[str] = None,
) -> KBEntry:
    """Retire an authored chunk without editing the file it came from."""
    files = {c["chunk_id"]: c for c in file_chunks()}
    if chunk_id not in files:
        raise KBEntryNotFound(chunk_id)
    existing = db.execute(
        select(KBEntry).where(KBEntry.chunk_id == chunk_id)
    ).scalar_one_or_none()
    if existing is not None:
        existing.status = "disabled"
        if note:
            # Without this the audit trail loses why an already-overridden chunk was
            # retired - which is the whole point of recording "superseded by X".
            existing.note = note
        db.commit()
        db.refresh(existing)
        return existing

    source = files[chunk_id]
    row = KBEntry(
        chunk_id=chunk_id, question=source["question"],
        answer=source["text"], category=source["category"],
        tags=list(source["tags"]), status="disabled", origin="override",
        note=note or "disabled from the admin UI", author_id=author_id,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


_FIGURE = re.compile(r"(\d+)[\s-]*(day|days|hour|hours|week|weeks|month|months|%)\b", re.I)
_UNIT_ALIAS = {"days": "day", "hours": "hour", "weeks": "week", "months": "month"}
# How close a topic word must sit to a figure for it to govern it. 40 characters is about
# one clause - enough for "returned within 45 days", short of a separate sentence.
_FIGURE_NEAR = 40
# Words that make a figure be *about* the same thing. "notified 30 days before a price
# change" and "returns within 30 days" are both "30 days"; only the topic separates them.
# Deliberately excludes deliver/ship/dispatch. Those say when a clock *starts* ("within 5
# days of delivery"), not what the figure governs, so including them made every shipping
# estimate look like a competing return window.
_TOPIC_WORDS = re.compile(
    r"\b(return|returns|refund|refunds|cancel|cancellation|exchange|replace|replacement|"
    r"warranty|guarantee)\w*\b", re.I
)


def _figures(text: str) -> set[tuple[str, str]]:
    return {
        (n, _UNIT_ALIAS.get(u.lower(), u.lower())) for n, u in _FIGURE.findall(text)
    }


def competing_figures(question: str, answer: str, own_chunk_id: str) -> list[dict]:
    """Other chunks stating a *different* number, in the same unit, about the same topic.

    Retrieval cannot find these. Correct the return window in FAQ-009 and the membership
    terms still promise Plus members a 45-day return window - but that chunk is phrased as
    a member benefit, so neither the FAQ's question nor its new answer retrieves it at any
    usable rank. It only surfaces if you go looking for the figure itself.

    So this is deliberately lexical, not semantic, and deliberately narrow: same unit,
    different value, and at least one shared topic word. That last condition is what keeps
    "existing members are notified 30 days before any price change" out of a report about
    return windows - it is the same number and the same unit, and it is not the same fact.
    """
    from app.rag.store import load_chunks

    mine = _figures(answer)
    if not mine:
        return []
    my_units = {u for _, u in mine}
    my_topics = {w.lower()[:6] for w in _TOPIC_WORDS.findall(f"{question} {answer}")}
    if not my_topics:
        return []

    found = []
    for chunk in load_chunks():
        if chunk.chunk_id == own_chunk_id:
            continue
        # Proximity, not co-occurrence. "Account -> Delete Account, purged after 30 days"
        # and "45-day return window" both contain a topic word and a day figure; only the
        # distance between them says which figure the topic actually governs.
        topics = [
            (m.start(), m.group(0).lower()[:6])
            for m in _TOPIC_WORDS.finditer(chunk.text)
        ]
        clashing = sorted({
            (m.group(1), _UNIT_ALIAS.get(m.group(2).lower(), m.group(2).lower()))
            for m in _FIGURE.finditer(chunk.text)
            if _UNIT_ALIAS.get(m.group(2).lower(), m.group(2).lower()) in my_units
            and any(
                word in my_topics and abs(pos - m.start()) <= _FIGURE_NEAR
                for pos, word in topics
            )
        } - mine)
        if clashing:
            found.append({
                "chunk_id": chunk.chunk_id,
                "citation": chunk.citation,
                "last_updated": chunk.last_updated,
                "figures": [f"{n} {u}" for n, u in clashing],
            })
    return found


def supersede(
    db: Session, *, keep: str, retire: list[str], author_id: Optional[str] = None,
) -> dict[str, Any]:
    """Make one chunk the only answer to a question by retiring the ones it replaces.

    Editing a FAQ cannot, on its own, change what a *different* document says. Correct
    FAQ-009's return window to 5 days and POL-RETURNS-S02 still says 30 calendar days -
    and for a query like "give me all the return policy data" the FAQ does not even reach
    the top 4, so the model never sees the new figure and no prompt rule can help. The
    stale text has to stop being retrievable; that is the only mechanism that works.

    Retiring rather than rewriting is deliberate. Rewriting another document's prose to
    match means either an LLM editing policy text unattended, or string surgery on
    numbers - and "30 days before any price change" in the membership terms is a number
    that must not be touched. Retiring is exact, reversible (it writes a marker row) and
    leaves an audit trail naming what superseded what.

    `keep` is never retired even if it appears in `retire`, so a bad call cannot delete
    the very answer it was meant to promote.
    """
    keep = keep.strip()
    targets = [c for c in dict.fromkeys(retire) if c and c != keep]
    known = {c["chunk_id"] for c in file_chunks()}
    db_rows = {
        r.chunk_id: r for r in db.execute(select(KBEntry)).scalars().all()
    }
    if keep not in known and keep not in db_rows:
        raise KBEntryNotFound(keep)

    # Captured before retiring: the caller re-runs these through retrieval afterwards to
    # find out whether `keep` actually covers what was removed. A policy section titled
    # "Return window" answers "how long do I have to return an item?" and a FAQ about the
    # return policy may not rank for that phrasing at all.
    by_id = {c["chunk_id"]: c for c in file_chunks()}
    questions: list[str] = []

    retired, skipped = [], []
    for chunk_id in targets:
        if chunk_id in known:
            source = by_id[chunk_id]
            questions.append(source.get("question") or source.get("title") or chunk_id)
            disable_file_entry(
                db, chunk_id, author_id=author_id,
                note=f"superseded by {keep}",
            )
            retired.append(chunk_id)
        elif chunk_id in db_rows:
            row = db_rows[chunk_id]
            questions.append(row.question)
            row.status = "disabled"
            row.note = f"superseded by {keep}"
            db.commit()
            retired.append(chunk_id)
        else:
            skipped.append(chunk_id)

    stats = reindex() if retired else {}
    logger.info("superseded %s by %s", retired, keep)
    return {
        "keep": keep, "retired": retired, "not_found": skipped, "index": stats,
        "questions_retired": [q for q in dict.fromkeys(questions) if q],
    }


def delete_entry(db: Session, entry_id: str) -> str:
    """Remove a row. For an override this restores the original file entry."""
    row = get_entry(db, entry_id)
    chunk_id, origin = row.chunk_id, row.origin
    db.delete(row)
    db.commit()
    logger.info("kb entry deleted chunk_id=%s (origin=%s)", chunk_id, origin)
    return chunk_id


# ------------------------------------------------------------------ documents

MAX_UPLOAD_BYTES = 2_000_000        # 2 MB: a support policy document, not a corpus


def _document_title(filename: str) -> str:
    stem = filename.rsplit(".", 1)[0].replace("_", " ").replace("-", " ").strip()
    return (stem[:1].upper() + stem[1:])[:200] or filename


def list_documents(db: Session) -> list[KBDocument]:
    return list(db.execute(
        select(KBDocument).order_by(KBDocument.created_at.desc())
    ).scalars().all())


def get_document(db: Session, document_id: str) -> KBDocument:
    row = db.get(KBDocument, document_id)
    if row is None:
        raise KBEntryNotFound(document_id)
    return row


def add_document(
    db: Session,
    *,
    filename: str,
    raw: bytes,
    category: str,
    title: Optional[str] = None,
    content_type: Optional[str] = None,
    author_id: Optional[str] = None,
) -> KBDocument:
    """Parse, chunk and store an uploaded document as retrievable entries.

    Each chunk becomes a KBEntry, so uploaded content goes through exactly the same
    merge and embedding path as a hand-written FAQ. Nothing downstream needs to know a
    chunk came from a file rather than a form.

    NOTE: the original bytes are NOT retained. Only the extracted text is stored, in
    `kb_entries.answer`, with the vector store holding embeddings derived from it. That
    keeps the database small and avoids holding customer binaries, at the cost of not
    being able to re-chunk an already-ingested document if the strategy changes - see
    docs/SYSTEM_GUIDE.md for the trade-off and the fix.
    """
    from app.rag.ingest import parse_document

    if category not in CATEGORIES:
        raise ValueError(f"category must be one of {', '.join(CATEGORIES)}")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError(
            f"{filename} is {len(raw) // 1000} KB; the limit is "
            f"{MAX_UPLOAD_BYTES // 1000} KB"
        )

    chunks = parse_document(filename, raw)
    resolved_title = (title or _document_title(filename)).strip()

    doc = KBDocument(
        filename=filename, title=resolved_title, category=category,
        content_type=content_type, size_bytes=len(raw), chunk_count=len(chunks),
        char_count=sum(len(c.text) for c in chunks), author_id=author_id,
    )
    db.add(doc)
    db.flush()                                     # need doc.id for the chunk ids

    base = f"DOC-{_slug(resolved_title)}"[:36]
    for chunk in chunks:
        heading = chunk.heading or resolved_title
        # The question line is what makes paraphrase retrieval work, so a document
        # chunk gets a synthetic one from its heading rather than being embedded as
        # bare prose.
        db.add(KBEntry(
            chunk_id=f"{base}-{doc.id.split('_')[1][:6]}-{chunk.index:02d}",
            question=f"{resolved_title} - {heading}" if heading != resolved_title
                     else resolved_title,
            answer=chunk.text, category=category,
            tags=["document", resolved_title.lower()[:40]],
            status="active", origin="document", document_id=doc.id,
            note=f"chunk {chunk.index + 1} of {len(chunks)} from {filename}",
            author_id=author_id,
        ))
    db.commit()
    db.refresh(doc)
    logger.info("document ingested %s -> %d chunks", filename, len(chunks))
    return doc


def delete_document(db: Session, document_id: str) -> tuple[str, int]:
    """Remove a document and every chunk it produced."""
    doc = get_document(db, document_id)
    filename, count = doc.filename, doc.chunk_count
    db.delete(doc)                                 # cascade removes the KBEntry rows
    db.commit()
    logger.info("document deleted %s (%d chunks)", filename, count)
    return filename, count


# ------------------------------------------------------------------ embedding

def reindex() -> dict[str, Any]:
    """Re-embed the merged corpus, reopen the vector store, and drop every stale cache.

    Deliberately synchronous and total. At this size a full rebuild is ~2 s, and doing
    it inline means an edit is searchable by the time the HTTP call returns - no queue,
    no "eventually consistent knowledge base" to reason about.

    The graph's cache clear is not optional. The `retrieve` node carries
    CachePolicy(ttl=300) keyed on intent + query, so without invalidating it a retired
    FAQ kept being handed to the model for up to five minutes after being retired: the
    index and the retriever were correct, and the node never ran to consult them.
    Reproduced, then pinned by
    tests/test_kb_admin.py::test_retiring_invalidates_the_retrieval_node_cache.

    At a corpus where a full rebuild stops being cheap, the change is to upsert just the
    touched chunk - both backends support it (`FAISS.add_documents`, Chroma `upsert`) -
    and app/rag/vector_store.py is where it would go. The cache clear still applies.
    """
    from app.rag.retriever import get_retriever
    from app.rag.store import build_index, clear_caches

    started = time.perf_counter()
    clear_caches()
    manifest = build_index(force=True)
    clear_caches()
    get_retriever.cache_clear()
    _clear_graph_cache()
    stats = get_retriever().stats()
    elapsed = int((time.perf_counter() - started) * 1000)
    logger.info("reindexed in %d ms: %s chunks", elapsed, stats.get("chunks"))
    return {"reindexed_ms": elapsed, "manifest": manifest, "index": stats}


def _clear_graph_cache() -> None:
    """Invalidate cached node results that were computed against the old corpus.

    Clearing the whole cache rather than selected keys: knowledge-base writes are rare,
    the cache only holds retrieval results, and reasoning about which cached intent and
    query combinations a single edit could have invalidated is a good way to leave one
    behind.
    """
    try:
        from app.agent.graph import get_app

        get_app().clear_cache()
    except Exception as exc:                        # pragma: no cover - never block a write
        logger.warning("could not clear the graph node cache: %s", exc)
