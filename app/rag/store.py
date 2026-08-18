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
def load_chunks() -> list[KBChunk]:
    if not KB_PATH.exists():
        raise KnowledgeBaseMissingError(
            f"{KB_PATH} not found. Run: python scripts/clean_data.py"
        )
    with KB_PATH.open(encoding="utf-8") as fh:
        chunks = [KBChunk.from_dict(json.loads(line)) for line in fh if line.strip()]
    logger.info("loaded %d knowledge-base chunks", len(chunks))
    return chunks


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

    `build_index()` alone is not enough: the chunk list and the loaded FAISS store
    are both memoised, so a reindex would rebuild the files and then keep serving
    the old in-memory index.
    """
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
