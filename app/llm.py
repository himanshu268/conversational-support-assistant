"""LLM factory: OpenAI, any OpenAI-compatible endpoint, or offline.

`init_chat_model(..., model_provider="openai", base_url=...)` is the LangChain 1.x
way to reach any OpenAI-compatible endpoint, so `LLM_BASE_URL` points the same code
path at a self-hosted vLLM, an Ollama server or a gateway without a code change.

`offline` is a deterministic, retrieval-only mode used when no key is configured. It
answers extractively from the knowledge base, which keeps the whole project runnable
(and the test suite green) without network access.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any, TypeVar

from pydantic import BaseModel

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMUnavailableError(RuntimeError):
    """Raised when generation is attempted with no configured provider."""


@lru_cache(maxsize=4)
def get_chat_model(temperature: float | None = None, max_tokens: int | None = None):
    """Return a configured chat model, cached per (temperature, max_tokens)."""
    s: Settings = get_settings()
    if not s.llm_available:
        raise LLMUnavailableError(
            "No LLM provider configured. Set OPENAI_API_KEY in .env, or use the "
            "offline retrieval-only mode."
        )

    from langchain.chat_models import init_chat_model

    # Answer budget. Reasoning tokens come out of the same allowance, so they get
    # their own headroom on top - otherwise reasoning can eat the whole budget and
    # the model returns empty content.
    budget = max_tokens or s.llm_max_tokens
    if s.reasoning_enabled and max_tokens is None:
        budget = s.effective_max_tokens
    elif s.reasoning_enabled:
        budget = max_tokens + s.llm_reasoning_token_headroom

    kwargs: dict[str, Any] = {
        "model": s.chat_model,
        "model_provider": "openai",
        "base_url": s.base_url,
        "api_key": s.api_key,
        "max_tokens": budget,
        "timeout": s.llm_timeout,
        "max_retries": s.llm_max_retries,
    }

    if s.is_reasoning_model:
        kwargs["reasoning_effort"] = s.llm_reasoning_effort

    if s.temperature_applies:
        kwargs["temperature"] = s.llm_temperature if temperature is None else temperature
    # else: deliberately omitted. A reasoning model permits only temperature=1, and
    # langchain-openai *silently drops* anything else - so sending it would just be a
    # lie in the code about what the provider honours. Repeatability comes from the
    # answer contract and the verification pass instead.

    model = init_chat_model(**kwargs)
    logger.info(
        "chat model ready model=%s effort=%s temperature=%s max_output_tokens=%s",
        s.chat_model, getattr(model, "reasoning_effort", None),
        getattr(model, "temperature", None), budget,
    )
    if not s.temperature_applies:
        logger.info(
            "reasoning is on, so temperature is not in force; repeatability rests on "
            "the answer contract and the grounding verification pass"
        )
    return model


def get_structured_model(schema: type[T], *, temperature: float = 0.0):
    """Chat model that returns a validated Pydantic object.

    The extraction method comes from settings, so a compatible endpoint that lacks
    native json_schema can be switched to function calling without touching callers.
    """
    s = get_settings()
    model = get_chat_model(temperature=temperature)
    try:
        return model.with_structured_output(schema, method=s.structured_output_method)
    except (TypeError, NotImplementedError, ValueError):
        # Older/exotic endpoints may not accept an explicit method.
        return model.with_structured_output(schema)


@lru_cache(maxsize=1)
def get_embeddings():
    """Embeddings for the RAG index.

    Local sentence-transformers by default: it costs nothing, is deterministic, and
    keeps retrieval independent of the chat provider - so pointing LLM_BASE_URL at an
    endpoint with no embeddings route changes nothing here.
    """
    s = get_settings()
    if s.embedding_backend == "openai":
        if not s.openai_api_key:
            raise LLMUnavailableError(
                "EMBEDDING_BACKEND=openai needs OPENAI_API_KEY; use 'local' instead."
            )
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=s.openai_embedding_model, api_key=s.openai_api_key)

    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=s.local_embedding_model,
        encode_kwargs={"normalize_embeddings": True},   # cosine == dot product
    )


def provider_health() -> dict[str, Any]:
    s = get_settings()
    info: dict[str, Any] = {"configured": s.describe(), "reachable": None, "error": None}
    if not s.llm_available:
        info["error"] = "no api key configured (offline mode)"
        return info
    try:
        get_chat_model().invoke("ping")
        info["reachable"] = True
    except Exception as exc:                                  # pragma: no cover
        info["reachable"] = False
        info["error"] = f"{type(exc).__name__}: {exc}"[:300]
    return info
