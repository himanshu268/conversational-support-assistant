"""Optional cross-encoder reranking.

Bi-encoder retrieval (FAISS) scores a query and a chunk independently, so it can
only measure "are these two texts about the same thing". A cross-encoder reads the
pair together and scores actual relevance, which is what separates "the FAQ that
answers this" from "an FAQ on the same topic".

It is a second model and a second forward pass per candidate, so it is **off by
default**: a reviewer running `./run.sh` should not have to download another model.
Turn it on with RERANKER_ENABLED=true. `scripts/evaluate.py --compare-rerank`
reports what it actually buys on this corpus before you pay for it.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import TYPE_CHECKING, Optional

from app.config import get_settings

if TYPE_CHECKING:                                     # pragma: no cover
    from app.rag.retriever import RetrievedChunk

logger = logging.getLogger(__name__)
settings = get_settings()


class RerankerUnavailable(RuntimeError):
    pass


@lru_cache(maxsize=1)
def get_reranker():
    """Load the cross-encoder once per process."""
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:                        # pragma: no cover
        raise RerankerUnavailable("sentence-transformers is not installed") from exc

    logger.info("loading reranker %s", settings.reranker_model)
    return CrossEncoder(settings.reranker_model, max_length=512)


def rerank(
    query: str,
    candidates: list["RetrievedChunk"],
    *,
    top_k: Optional[int] = None,
) -> list["RetrievedChunk"]:
    """Reorder candidates with the cross-encoder. Does NOT touch `score`.

    This separation is the whole design, and it was arrived at the hard way. The
    first version blended the cross-encoder score into `score`, which improved MRR
    on the eval set and looked like a clear win - and then quietly broke grounding:

        "how do I get my money back"   0.544 -> 0.282   (below threshold: refused)
        "someone accessed my account"  0.575 -> 0.291   (below threshold: refused)

    `ms-marco-MiniLM-L-6-v2` is calibrated for MS MARCO passage ranking, so on this
    corpus its logits are only meaningful *relative to each other*. Queries phrased
    close to an FAQ title score near 1.0, and equally correct paraphrases score near
    0 - which is fine for ordering and useless as a confidence. The evaluation set
    missed it because its phrasings sit close to the FAQ titles; the test suite,
    which paraphrases deliberately, caught it.

    So: the cross-encoder decides the order, and the hybrid score - which *is*
    calibrated, and which the refusal threshold depends on - is left alone.
    """
    if not candidates:
        return candidates
    top_k = top_k or settings.retrieval_top_k

    try:
        model = get_reranker()
        raw = model.predict([(query, c.text) for c in candidates], show_progress_bar=False)
    except Exception as exc:                          # noqa: BLE001
        logger.warning("reranking failed, keeping hybrid order: %s", exc)
        return candidates[:top_k]

    import math

    for chunk, score in zip(candidates, raw):
        chunk.rerank_score = round(1.0 / (1.0 + math.exp(-float(score))), 4)

    # Order by the cross-encoder, tie-break on the calibrated hybrid score.
    candidates.sort(key=lambda c: (c.rerank_score, c.score), reverse=True)
    return candidates[:top_k]
