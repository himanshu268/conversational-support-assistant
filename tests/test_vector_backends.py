"""Vector-store backends: FAISS (embedded index) and Chroma (a vector database).

The point of the adapter is that swapping the store is a setting, not a rewrite. The
parity test below is what makes that claim checkable: the same queries must produce
the same chunks *and the same scores* on either backend, because scoring is exact
cosine computed from the embedding matrix rather than whatever distance metric the
store happens to report.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

QUERIES = [
    "how long does a refund take",
    "how much is Plus per year",
    "my app keeps crashing after the update",
    "someone accessed my account",
    "how do I get my money back",
    "do you ship to Dubai",
    "I was charged twice",
    "write me a python function to reverse a string",   # out of scope
]


def _retriever_for(backend: str, tmp: Path):
    """Build a fresh index on `backend` in an isolated directory and return a retriever."""
    import app.config as config_module

    previous = {k: os.environ.get(k) for k in ("VECTOR_STORE", "INDEX_DIR")}
    os.environ["VECTOR_STORE"] = backend
    os.environ["INDEX_DIR"] = str(tmp / backend)
    try:
        config_module.get_settings.cache_clear()
        fresh = config_module.get_settings()

        # The rag modules bind `settings` at import time, so point them at this config.
        from app.rag import retriever as retriever_module
        from app.rag import store as store_module
        from app.rag import vector_store as vs_module

        originals = [(m, m.settings) for m in (store_module, retriever_module, vs_module)]
        store_module.settings = retriever_module.settings = vs_module.settings = fresh
        store_module.MANIFEST_PATH = fresh.index_dir / "manifest.json"
        fresh.index_dir.mkdir(parents=True, exist_ok=True)
        try:
            store_module.clear_caches()
            manifest = store_module.build_index(force=True)
            retriever_module.get_retriever.cache_clear()
            return retriever_module.HybridRetriever(), manifest
        finally:
            for module, original in originals:
                module.settings = original
            store_module.MANIFEST_PATH = original.index_dir / "manifest.json"
            store_module.clear_caches()
            retriever_module.get_retriever.cache_clear()
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        config_module.get_settings.cache_clear()


@pytest.fixture(scope="module")
def both_backends():
    chromadb = pytest.importorskip("chromadb", reason="Chroma backend not installed")
    assert chromadb
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        faiss_r, faiss_m = _retriever_for("faiss", tmp)
        chroma_r, chroma_m = _retriever_for("chroma", tmp)
        yield {"faiss": (faiss_r, faiss_m), "chroma": (chroma_r, chroma_m)}


def test_both_backends_index_the_same_corpus(both_backends):
    faiss_r, faiss_m = both_backends["faiss"]
    chroma_r, chroma_m = both_backends["chroma"]
    assert faiss_m["chunks"] == chroma_m["chunks"] == 86
    assert faiss_m["dimensions"] == chroma_m["dimensions"] == 384
    assert faiss_m["backend"] == "faiss"
    assert chroma_m["backend"] == "chroma"
    assert faiss_r.vectorstore.count() == chroma_r.vectorstore.count() == 86


@pytest.mark.parametrize("query", QUERIES)
def test_backends_return_the_same_top_chunk(both_backends, query):
    faiss_r, _ = both_backends["faiss"]
    chroma_r, _ = both_backends["chroma"]
    a = faiss_r.retrieve(query, top_k=3)
    b = chroma_r.retrieve(query, top_k=3)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b], query


@pytest.mark.parametrize("query", QUERIES)
def test_backends_agree_on_the_grounding_score(both_backends, query):
    """Scores must match, not merely correlate: the refusal threshold reads this
    number, so a backend swap that shifted it would silently change what the
    assistant refuses to answer."""
    faiss_r, _ = both_backends["faiss"]
    chroma_r, _ = both_backends["chroma"]
    a = faiss_r.top_score(faiss_r.retrieve(query))
    b = chroma_r.top_score(chroma_r.retrieve(query))
    assert a == pytest.approx(b, abs=1e-3), f"{query}: faiss {a} vs chroma {b}"


def test_backends_agree_on_what_is_out_of_scope(both_backends):
    faiss_r, _ = both_backends["faiss"]
    chroma_r, _ = both_backends["chroma"]
    for query in QUERIES:
        assert faiss_r.is_grounded(faiss_r.retrieve(query)) == \
               chroma_r.is_grounded(chroma_r.retrieve(query)), query


def test_the_adapter_is_the_only_faiss_coupling():
    """Nothing outside vector_store.py may touch a backend-specific API.

    The retriever used to call index.reconstruct_n and index_to_docstore_id directly,
    which is what made the backend a rewrite instead of a setting.
    """
    import inspect

    from app.rag import retriever, store

    for module in (retriever, store):
        source = inspect.getsource(module)
        for leak in ("reconstruct_n", "index_to_docstore_id", "docstore.search",
                     "similarity_search_with_score", "from_documents", "load_local"):
            assert leak not in source, f"{module.__name__} still calls {leak}"


def test_health_reports_the_active_backend(client):
    body = client.get("/api/v1/health").json()
    assert body["index"]["vector_store"] in {"faiss", "chroma"}
    assert body["index"]["vectors"] == body["index"]["chunks"]
    assert body["provider"]["configured"]["vector_store"] == body["index"]["vector_store"]
