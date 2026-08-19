"""Hybrid retrieval: dense vectors + BM25 keyword scores, fused.

Why hybrid: dense search handles paraphrase ("money back" -> refund timelines),
BM25 handles exact tokens users actually type (order IDs, "COD", "AWB", "Plus").
Either alone loses cases the other catches, and the fused score doubles as the
grounding signal that decides answer vs. refuse-and-escalate.

Scores are deliberately ABSOLUTE, not min-max normalised across the candidate
pool. Relative normalisation always pushes the best candidate to ~1.0, so an
out-of-scope question ("who won the World Cup?") would look perfectly grounded
just because something had to rank first. Absolute cosine + saturated BM25 keeps
a real gap between "in the knowledge base" (~0.45-0.80) and "not in it" (<0.10).
"""
from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any, Iterable, Optional

from app.config import get_settings
from app.rag.store import KBChunk, load_chunks, load_vectorstore

logger = logging.getLogger(__name__)
settings = get_settings()

TOKEN_RE = re.compile(r"[a-z0-9]+")

# Light domain-aware query expansion: customers rarely use our policy vocabulary.
SYNONYMS: dict[str, tuple[str, ...]] = {
    "money": ("refund", "payment"),
    "cash": ("refund", "cod"),
    "back": ("refund", "return"),
    "parcel": ("order", "shipment", "package"),
    "package": ("order", "shipment", "parcel"),
    "cancel": ("cancellation", "refund"),
    "late": ("delay", "delayed", "eta"),
    "delayed": ("delay", "eta", "tracking"),
    "broken": ("damaged", "defective"),
    "faulty": ("defective", "damaged"),
    "membership": ("plus", "subscription"),
    "subscription": ("plus", "membership", "renew"),
    "plan": ("pricing", "plus", "subscription"),
    "price": ("pricing", "cost", "fee"),
    "charge": ("fee", "billing", "payment"),
    "bill": ("invoice", "billing", "gst"),
    "login": ("log", "signin", "account", "password"),
    "signin": ("login", "account"),
    "app": ("application", "mobile", "crash"),
    "otp": ("verification", "code"),
    "coupon": ("promo", "discount", "code"),
    "hacked": ("compromised", "fraud", "security"),
    "eta": ("delivery", "days", "time"),
}

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "do", "does", "did",
    "i", "my", "me", "you", "your", "we", "it", "its", "to", "of", "in", "on", "for",
    "and", "or", "but", "if", "so", "how", "what", "when", "where", "why", "who",
    "can", "could", "would", "should", "will", "shall", "please", "hi", "hello",
    "this", "that", "there", "have", "has", "had", "not", "no", "yes", "get", "got",
}


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


def expand_query(query: str) -> str:
    """Append synonyms so BM25 can hit our policy wording, not just the user's."""
    tokens = tokenize(query)
    extra: list[str] = []
    for t in tokens:
        extra.extend(SYNONYMS.get(t, ()))
    return " ".join([*tokens, *dict.fromkeys(extra)]) if extra else " ".join(tokens)


@dataclass(slots=True)
class RetrievedChunk:
    chunk_id: str
    title: str
    citation: str
    doc_type: str
    category: str
    text: str
    score: float          # absolute fused confidence, 0..1
    dense_score: float    # exact cosine similarity
    sparse_score: float   # raw BM25
    last_updated: str = ""
    rerank_score: float = 0.0   # cross-encoder, 0 when reranking is off

    def as_source(self) -> dict[str, Any]:
        """Compact form stored in logs and returned to the client."""
        d = asdict(self)
        d.pop("text")
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


# BM25 is unbounded; squash it into 0..1 so it can be mixed with cosine.
# k=8 is roughly a mid-strength keyword match on this corpus.
BM25_SATURATION_K = 8.0


def saturate(bm25_score: float, k: float = BM25_SATURATION_K) -> float:
    """Map an unbounded BM25 score to 0..1 with diminishing returns."""
    if bm25_score <= 0:
        return 0.0
    return bm25_score / (bm25_score + k)


class HybridRetriever:
    """Dense + sparse retrieval with min-max fusion over a shared candidate pool."""

    def __init__(self) -> None:
        from rank_bm25 import BM25Okapi

        self.chunks: list[KBChunk] = load_chunks()
        self.by_id: dict[str, KBChunk] = {c.chunk_id: c for c in self.chunks}
        # BM25 corpus includes title + tags so keyword hits on the question phrasing count.
        corpus = [
            tokenize(f"{c.title} {' '.join(c.tags)} {c.category_label} {c.text}")
            for c in self.chunks
        ]
        self.bm25 = BM25Okapi(corpus)
        self.vectorstore = load_vectorstore()
        self._build_dense_matrix()
        logger.info("hybrid retriever ready over %d chunks (%s backend)",
                    len(self.chunks), self.vectorstore.backend)

    # ------------------------------------------------------------------ scoring
    def _build_dense_matrix(self) -> None:
        """Pull the full normalised embedding matrix once, for exact cosine.

        The vector store does the candidate search, but a top-k search cannot score
        a chunk that only BM25 surfaced - and the grounding threshold needs an exact,
        comparable number rather than whatever distance the store happens to report.
        With a corpus this size the matrix is a few hundred KB, so exact cosine for
        every pool member costs one numpy matmul.

        This comes from the adapter (app/rag/vector_store.py) rather than from FAISS
        internals, which is what makes the backend a setting instead of a rewrite.
        """
        self.matrix, self.row_of = self.vectorstore.embedding_matrix()

    def _query_vector(self, query: str):
        import numpy as np

        from app.llm import get_embeddings

        vec = np.asarray(get_embeddings().embed_query(query), dtype="float32")
        return vec / max(float(np.linalg.norm(vec)), 1e-9)

    def _dense_candidates(self, query: str, k: int) -> list[str]:
        """Vector-store search -> candidate chunk ids (ranking only; scoring is exact)."""
        return self.vectorstore.search(query, k)

    def _cosine_for(self, query_vec, chunk_ids: list[str]) -> dict[str, float]:
        import numpy as np

        rows = [(cid, self.row_of[cid]) for cid in chunk_ids if cid in self.row_of]
        if not rows:
            return {}
        # errstate: torch leaves FP exception flags set on some platforms, which
        # numpy then reports against this (perfectly finite) matmul.
        with np.errstate(all="ignore"):
            sims = self.matrix[np.array([r for _, r in rows], dtype="int64")] @ query_vec
        sims = np.nan_to_num(sims, nan=0.0, posinf=1.0, neginf=0.0)
        return {cid: float(sim) for (cid, _), sim in zip(rows, sims)}

    def _sparse(self, query: str, k: int) -> dict[str, float]:
        scores = self.bm25.get_scores(tokenize(expand_query(query)))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return {self.chunks[i].chunk_id: float(scores[i]) for i in ranked if scores[i] > 0}

    def retrieve(
        self,
        query: str,
        *,
        top_k: Optional[int] = None,
        candidates: Optional[int] = None,
        categories: Optional[Iterable[str]] = None,
        boost_categories: Optional[Iterable[str]] = None,
        rerank: Optional[bool] = None,
    ) -> list[RetrievedChunk]:
        """Retrieve and fuse.

        `categories` hard-filters (used by the debug/search endpoint).
        `boost_categories` only nudges the expected categories up, which is what
        the agent uses: a hard filter on a predicted intent can lock out the one
        chunk that holds the answer when the prediction - or the chunk's own
        tagging - is slightly off. A boost keeps the shortlist honest while still
        preferring the likely topic.
        """
        top_k = top_k or settings.retrieval_top_k
        use_rerank = settings.reranker_enabled if rerank is None else rerank
        candidates = candidates or (
            max(settings.retrieval_candidates, settings.reranker_candidates)
            if use_rerank else settings.retrieval_candidates
        )
        if not query.strip():
            return []

        dense_ids = self._dense_candidates(query, candidates)
        sparse = self._sparse(query, candidates)
        pool = list(dict.fromkeys([*dense_ids, *sparse]))
        if not pool:
            return []

        cosine = self._cosine_for(self._query_vector(query), pool)
        w = settings.hybrid_dense_weight
        cat_filter = set(categories) if categories else None
        cat_boost = set(boost_categories) if boost_categories else None

        results: list[RetrievedChunk] = []
        for cid in pool:
            chunk = self.by_id.get(cid)
            if chunk is None or (cat_filter and chunk.category not in cat_filter):
                continue
            cos = max(0.0, cosine.get(cid, 0.0))
            bm25 = sparse.get(cid, 0.0)
            fused = w * cos + (1 - w) * saturate(bm25)
            if cid in dense_ids and cid in sparse:
                fused = min(1.0, fused * 1.10)      # both channels agree
            if cat_boost and chunk.category in cat_boost:
                fused = min(1.0, fused * settings.category_boost)
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id, title=chunk.title, citation=chunk.citation,
                    doc_type=chunk.doc_type, category=chunk.category, text=chunk.text,
                    score=round(fused, 4),
                    dense_score=round(cos, 4),
                    sparse_score=round(bm25, 4),
                    last_updated=chunk.last_updated,
                )
            )
        results.sort(key=lambda r: r.score, reverse=True)

        if use_rerank:
            from app.rag.rerank import rerank as cross_encode

            return cross_encode(query, results[: settings.reranker_candidates],
                                top_k=top_k)
        return results[:top_k]

    def is_grounded(self, results: list[RetrievedChunk]) -> bool:
        """Enough evidence to answer at all? Drives refuse/escalate."""
        return bool(results) and results[0].score >= settings.relevance_threshold

    @staticmethod
    def top_score(results: list[RetrievedChunk]) -> float:
        return results[0].score if results else 0.0

    def categories(self) -> list[str]:
        return sorted({c.category for c in self.chunks})

    def stats(self) -> dict[str, Any]:
        return {
            "vector_store": self.vectorstore.backend,
            "vectors": self.vectorstore.count(),
            "chunks": len(self.chunks),
            "faq": sum(1 for c in self.chunks if c.doc_type == "faq"),
            "policy": sum(1 for c in self.chunks if c.doc_type == "policy"),
            "categories": self.categories(),
        }


@lru_cache(maxsize=1)
def get_retriever() -> HybridRetriever:
    return HybridRetriever()


def format_context(results: list[RetrievedChunk]) -> str:
    """Numbered, citable context block - the only facts the LLM may use.

    `updated` is included deliberately. Two chunks can state the same policy with
    different numbers - a FAQ edited today and the policy section it duplicates - and
    without a date the model has nothing to prefer but each document's own version
    string, which made a freshly edited FAQ read as "an older FAQ". The date is the only
    thing that actually distinguishes them.
    """
    if not results:
        return "NO RELEVANT KNOWLEDGE BASE ENTRIES FOUND."
    blocks = []
    for i, r in enumerate(results, start=1):
        updated = f" | updated={r.last_updated}" if r.last_updated else ""
        blocks.append(
            f"[{i}] source_id={r.chunk_id} | {r.citation}{updated} "
            f"| relevance={r.score:.2f}\n{r.text}"
        )
    return "\n\n".join(blocks)
