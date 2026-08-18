"""Vector-store adapters: FAISS (embedded) and Chroma (a real vector database).

Why an adapter at all. The retriever needs two things from whatever holds the
vectors, and only two:

    search(query, k)     -> candidate chunk ids, ranked
    embedding_matrix()   -> the full normalised matrix + a chunk_id -> row map

The second one is the interesting requirement. Scoring is done on *exact* cosine
rather than whatever distance the store reports, because the grounding threshold
depends on a calibrated, comparable number — and a top-k search cannot score a chunk
that only BM25 surfaced. Before this module the retriever reached straight into FAISS
internals (`index.reconstruct_n`, `index_to_docstore_id`, `docstore.search`) to get
it, which meant "swap the vector store" was a rewrite rather than a setting.

Two backends, same contract:

* **FAISS** (default) - an in-process index, no server, no container. Correct choice
  for 86 chunks: an exact flat index is faster than any approximation and loses no
  recall. This is a vector *index*, not a vector *database*.
* **Chroma** - an actual vector database. Runs embedded against a local directory, or
  against a Chroma server over HTTP (`docker compose --profile chroma up`). Use this
  to show the retrieval layer is not welded to one store, or when the corpus outgrows
  a single process.

Select with `VECTOR_STORE=faiss|chroma`.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Protocol

from app.config import get_settings

if TYPE_CHECKING:                                          # pragma: no cover
    import numpy as np

logger = logging.getLogger(__name__)
settings = get_settings()

COLLECTION_NAME = "shopsphere_kb"


class VectorStoreAdapter(Protocol):
    """The whole surface the retriever depends on."""

    backend: str

    def search(self, query: str, k: int) -> list[str]:
        """Ranked candidate chunk ids for a query."""

    def embedding_matrix(self) -> tuple["np.ndarray", dict[str, int]]:
        """Row-normalised vectors, plus chunk_id -> row index."""

    def count(self) -> int:
        ...


def _normalise(matrix: "np.ndarray") -> "np.ndarray":
    import numpy as np

    matrix = np.ascontiguousarray(matrix, dtype="float32")
    # errstate: torch leaves FP exception flags set on some platforms, which numpy
    # then reports against this (perfectly finite) division.
    with np.errstate(all="ignore"):
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.clip(norms, 1e-9, None)


# ------------------------------------------------------------------ FAISS

class FaissAdapter:
    """Embedded FAISS index, loaded from storage/index/faiss."""

    backend = "faiss"

    def __init__(self, store: Any) -> None:
        self._store = store

    def search(self, query: str, k: int) -> list[str]:
        hits = self._store.similarity_search_with_score(query, k=k)
        ids: list[str] = []
        for doc, _distance in hits:
            cid = doc.metadata.get("chunk_id") or doc.id
            if cid and cid not in ids:
                ids.append(cid)
        return ids

    def embedding_matrix(self) -> tuple["np.ndarray", dict[str, int]]:
        index = self._store.index
        matrix = _normalise(index.reconstruct_n(0, index.ntotal))
        rows: dict[str, int] = {}
        for row, doc_id in self._store.index_to_docstore_id.items():
            doc = self._store.docstore.search(doc_id)
            cid = getattr(doc, "metadata", {}).get("chunk_id", doc_id)
            rows[cid] = int(row)
        return matrix, rows

    def count(self) -> int:
        return int(self._store.index.ntotal)


# ------------------------------------------------------------------ Chroma

class ChromaAdapter:
    """Chroma, embedded against a directory or connected to a server."""

    backend = "chroma"

    def __init__(self, store: Any) -> None:
        self._store = store

    def search(self, query: str, k: int) -> list[str]:
        hits = self._store.similarity_search_with_score(query, k=k)
        ids: list[str] = []
        for doc, _distance in hits:
            cid = doc.metadata.get("chunk_id") or doc.id
            if cid and cid not in ids:
                ids.append(cid)
        return ids

    def embedding_matrix(self) -> tuple["np.ndarray", dict[str, int]]:
        import numpy as np

        # Chroma returns ids and embeddings in matching order.
        payload = self._store._collection.get(include=["embeddings", "metadatas"])
        ids = payload.get("ids") or []
        embeddings = payload.get("embeddings")
        if embeddings is None or len(embeddings) == 0:
            return np.zeros((0, 1), dtype="float32"), {}

        metadatas = payload.get("metadatas") or [{}] * len(ids)
        matrix = _normalise(np.asarray(embeddings, dtype="float32"))
        rows: dict[str, int] = {}
        for row, (doc_id, meta) in enumerate(zip(ids, metadatas)):
            rows[(meta or {}).get("chunk_id") or doc_id] = row
        return matrix, rows

    def count(self) -> int:
        return int(self._store._collection.count())


# ------------------------------------------------------------------ factory

def chroma_client_kwargs() -> dict[str, Any]:
    """Embedded (a local directory) or client/server, from settings."""
    if settings.chroma_host:
        import chromadb

        logger.info("connecting to Chroma server at %s:%s",
                    settings.chroma_host, settings.chroma_port)
        return {"client": chromadb.HttpClient(host=settings.chroma_host,
                                              port=settings.chroma_port)}
    path = str(settings.index_dir / "chroma")
    logger.info("using embedded Chroma at %s", path)
    return {"persist_directory": path}


def build(chunks: list[Any], embeddings: Any) -> dict[str, Any]:
    """Create and persist the configured store from scratch. Returns manifest bits."""
    from langchain_core.documents import Document

    docs = [
        Document(page_content=c.text, metadata=c.to_metadata(), id=c.chunk_id)
        for c in chunks
    ]

    if settings.vector_store == "chroma":
        from langchain_chroma import Chroma

        kwargs = chroma_client_kwargs()
        # Rebuild means rebuild: drop the old collection rather than appending to it.
        store = Chroma(collection_name=COLLECTION_NAME, embedding_function=embeddings,
                       **kwargs)
        try:
            store.delete_collection()
        except Exception:                                  # pragma: no cover
            pass
        store = Chroma.from_documents(
            docs, embeddings, collection_name=COLLECTION_NAME,
            ids=[c.chunk_id for c in chunks], **kwargs,
        )
        return {"backend": "chroma", "location": kwargs.get("persist_directory")
                or f"{settings.chroma_host}:{settings.chroma_port}"}

    # FAISS still lives in langchain-community: langchain-classic only re-exports
    # this same class, so there is no newer home to migrate to yet.
    from langchain_community.vectorstores import FAISS

    store = FAISS.from_documents(docs, embeddings)
    target = settings.index_dir / "faiss"
    target.parent.mkdir(parents=True, exist_ok=True)
    store.save_local(str(target))
    return {"backend": "faiss", "location": str(target)}


def load(embeddings: Any) -> VectorStoreAdapter:
    """Open the configured store and wrap it in an adapter."""
    if settings.vector_store == "chroma":
        from langchain_chroma import Chroma

        store = Chroma(collection_name=COLLECTION_NAME,
                       embedding_function=embeddings, **chroma_client_kwargs())
        return ChromaAdapter(store)

    from langchain_community.vectorstores import FAISS

    path = settings.index_dir / "faiss"
    # Safe: this pickle is produced by our own build step, never user input.
    store = FAISS.load_local(str(path), embeddings,
                             allow_dangerous_deserialization=True)
    return FaissAdapter(store)


def exists() -> bool:
    """Is there an index to load, without loading it?"""
    if settings.vector_store == "chroma":
        if settings.chroma_host:
            try:
                import chromadb

                client = chromadb.HttpClient(host=settings.chroma_host,
                                             port=settings.chroma_port)
                return any(c.name == COLLECTION_NAME
                           for c in client.list_collections())
            except Exception:                              # pragma: no cover
                return False
        return (settings.index_dir / "chroma" / "chroma.sqlite3").exists()
    return (settings.index_dir / "faiss" / "index.faiss").exists()
