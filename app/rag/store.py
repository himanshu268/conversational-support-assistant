"""Knowledge-base loading and FAISS index build/load.

The index is built once by `scripts/build_index.py` and memoised at runtime, so
the embedding model is loaded exactly once per process.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.llm import get_embeddings
from app.rag import vector_store

logger = logging.getLogger(__name__)
settings = get_settings()

KB_PATH = settings.data_dir / "cleaned" / "knowledge_base.jsonl"
# Backend-specific locations live in app/rag/vector_store.py; this stays only
# because a few call sites and docs still refer to the default index directory.
FAISS_DIR = settings.index_dir / "faiss"
MANIFEST_PATH = settings.index_dir / "manifest.json"


@dataclass(slots=True)
class KBChunk:
    """One retrievable unit of the knowledge base."""

    chunk_id: str
    doc_id: str
    doc_type: str
    title: str
    category: str
    category_label: str
    citation: str
    text: str
    tags: list[str] = field(default_factory=list)
    last_updated: str = ""

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "KBChunk":
        return cls(
            chunk_id=d["chunk_id"], doc_id=d["doc_id"], doc_type=d["doc_type"],
            title=d["title"], category=d["category"], category_label=d["category_label"],
            citation=d["citation"], text=d["text"],
            tags=list(d.get("tags") or []), last_updated=d.get("last_updated", ""),
        )

    def to_metadata(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id, "doc_id": self.doc_id, "doc_type": self.doc_type,
            "title": self.title, "category": self.category,
            "category_label": self.category_label, "citation": self.citation,
            "tags": ", ".join(self.tags), "last_updated": self.last_updated,
        }


class KnowledgeBaseMissingError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def read_file_chunks() -> list[KBChunk]:
    """The authored baseline from data/cleaned/, with no runtime edits applied."""
    if not KB_PATH.exists():
        raise KnowledgeBaseMissingError(
            f"{KB_PATH} not found. Run: python scripts/clean_data.py"
        )
    with KB_PATH.open(encoding="utf-8") as fh:
        return [KBChunk.from_dict(json.loads(line)) for line in fh if line.strip()]


def _db_chunks() -> tuple[dict[str, KBChunk], set[str]]:
    """Runtime edits from the kb_entries table: (overrides/additions, disabled ids).

    Imported lazily and guarded: the index has to be buildable before the database
    exists (the Docker build does exactly that), so a missing table means "no runtime
    edits", not a failure.
    """
    try:
        from sqlalchemy import select

        from app.db import KBEntry, session_scope
    except Exception:                                          # pragma: no cover
        return {}, set()

    try:
        with session_scope() as db:
            rows = list(db.execute(select(KBEntry)).scalars().all())
    except Exception as exc:                                   # pragma: no cover
        logger.debug("no runtime knowledge-base edits available: %s", exc)
        return {}, set()

    from app.services.kb_admin import CATEGORY_LABELS

    active: dict[str, KBChunk] = {}
    disabled: set[str] = set()
    for row in rows:
        if row.status == "disabled":
            disabled.add(row.chunk_id)
            continue
        label = CATEGORY_LABELS.get(row.category, row.category.replace("_", " ").title())
        active[row.chunk_id] = KBChunk(
            chunk_id=row.chunk_id, doc_id=row.chunk_id, doc_type="faq",
            title=row.question, category=row.category, category_label=label,
            citation=f"FAQ {row.chunk_id} - {row.question}",
            # Same shape the cleaner produces, so retrieval treats it identically:
            # the question line is what makes paraphrase matching work.
            text=f"Q: {row.question}\nCategory: {label}\nA: {row.answer}",
            tags=list(row.tags or []),
            last_updated=row.updated_at.date().isoformat() if row.updated_at else "",
        )
    return active, disabled


def _keep_original_identity(edit: KBChunk, original: KBChunk) -> KBChunk:
    """Editing a chunk changes what it says, not what it is.

    Every runtime edit is stored as a question and an answer, because that is the shape
    the admin form has. For a FAQ that is exactly right — `_db_chunks` reproduces the
    citation the cleaner would have written, character for character. For a policy
    section it is wrong twice over: the citation became "FAQ POL-RETURNS-S02 - Return
    window" instead of "Return & Refund Policy v4.2, section 1: Return window", and the
    body was rewrapped into `Q:/A:` form. So correcting the return window in the policy
    document made the assistant cite a policy section as though it were a FAQ.

    The fix is to let the edit supply the text and keep everything the original chunk
    said about its own provenance. `updated` still comes from the edit — that is the one
    piece of metadata the edit genuinely changes, and the answer's recency rule needs it.
    """
    if original.doc_type == "faq":
        return edit
    # The first line of an authored policy chunk is its "Document (vX) - Section" header.
    header = original.text.split("\n", 1)[0]
    body = edit.text.split("\nA: ", 1)[-1]
    return KBChunk(
        chunk_id=original.chunk_id, doc_id=original.doc_id, doc_type=original.doc_type,
        title=original.title, category=edit.category,
        category_label=edit.category_label, citation=original.citation,
        text=f"{header}\n{body}", tags=edit.tags or list(original.tags),
        last_updated=edit.last_updated,
    )


@lru_cache(maxsize=1)
def load_chunks() -> list[KBChunk]:
    """The corpus that actually gets embedded: authored files + runtime edits.

    Merge rules, in one place so retrieval and the admin UI cannot disagree:
      * a DB row with a file chunk's id  -> replaces it, keeping its doc_type/citation
      * a DB row with a new id           -> is added
      * a DB row marked disabled         -> removes that chunk from the index
    """
    chunks = list(read_file_chunks())
    overrides, disabled = _db_chunks()

    merged: list[KBChunk] = []
    replaced = 0
    for chunk in chunks:
        if chunk.chunk_id in disabled:
            continue
        if chunk.chunk_id in overrides:
            merged.append(_keep_original_identity(overrides.pop(chunk.chunk_id), chunk))
            replaced += 1
        else:
            merged.append(chunk)
    added = list(overrides.values())
    merged.extend(added)

    if replaced or added or disabled:
        logger.info(
            "knowledge base: %d chunks (%d from files, %d overridden, %d added, "
            "%d disabled)", len(merged), len(chunks), replaced, len(added), len(disabled),
        )
    else:
        logger.info("loaded %d knowledge-base chunks", len(merged))
    return merged


def build_index(force: bool = False) -> dict[str, Any]:
    """Embed every chunk into the configured vector store, and write a manifest."""
    chunks = load_chunks()
    if vector_store.exists() and not force:
        logger.info("index already present (use --force to rebuild)")
        return read_manifest()

    embeddings = get_embeddings()
    location = vector_store.build(chunks, embeddings)

    manifest = {
        "chunks": len(chunks),
        "faq_chunks": sum(1 for c in chunks if c.doc_type == "faq"),
        "policy_chunks": sum(1 for c in chunks if c.doc_type == "policy"),
        "categories": sorted({c.category for c in chunks}),
        "embedding_backend": settings.embedding_backend,
        "embedding_model": (
            settings.local_embedding_model
            if settings.embedding_backend == "local"
            else settings.openai_embedding_model
        ),
        "dimensions": len(embeddings.embed_query("dimension probe")),
        **location,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("built vector index: %s", manifest)
    return manifest


def clear_caches() -> None:
    """Drop every memoised layer so the next read reflects the files on disk.

    `build_index()` alone is not enough: the file chunks, the merged chunk list and
    the loaded vector store are all memoised, so a reindex would rebuild on disk and
    then keep serving the old in-memory index.
    """
    read_file_chunks.cache_clear()
    load_chunks.cache_clear()
    load_vectorstore.cache_clear()


def read_manifest() -> dict[str, Any]:
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {}


@lru_cache(maxsize=1)
def load_vectorstore() -> vector_store.VectorStoreAdapter:
    """Open the configured vector store, building it on first use if missing."""
    if not vector_store.exists():
        logger.warning("vector index missing - building now (first run)")
        build_index(force=True)
    adapter = vector_store.load(get_embeddings())
    logger.info("vector store ready: %s backend, %d vectors",
                adapter.backend, adapter.count())
    return adapter
