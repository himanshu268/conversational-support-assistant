"""Central configuration.

Everything provider- and model-specific lives here so the rest of the codebase never
asks "which model are we on?" - it just asks for a model. That includes the awkward
bits, like whether the configured model is a reasoning model that needs its own
parameter handling.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]

# Shipped in .env.example so the project runs out of the box; refused in production.
DEFAULT_JWT_SECRET = "change-me-in-production-please-32chars-min"

Provider = Literal["openai", "offline"]
# The values OpenAI accepts. A Literal so a typo fails at startup rather than on the
# first customer message.
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
VectorStore = Literal["faiss", "chroma"]
EmbeddingBackend = Literal["local", "openai"]

PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "chat_model": "gpt-5-mini",
        "structured_output_method": "json_schema",
    },
}

# Models that are reasoning models unless told otherwise. They reject
# `temperature` (only 1 is allowed) *unless* reasoning is explicitly switched off,
# and langchain-openai silently drops the parameter rather than erroring - which
# would quietly cost us the determinism the whole grounding story depends on.
REASONING_MODEL_PREFIXES = ("gpt-5", "o1", "o3", "o4")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT / ".env"), env_file_encoding="utf-8", extra="ignore"
    )

    @model_validator(mode="before")
    @classmethod
    def _explain_unknown_provider(cls, values: Any) -> Any:
        """Turn a stale LLM_PROVIDER into a sentence rather than a literal_error.

        DeepSeek used to be supported, so an existing .env can still name it. A raw
        pydantic validation error at import time is a poor way to learn that.
        """
        if not isinstance(values, dict):
            return values
        provider = values.get("llm_provider") or values.get("LLM_PROVIDER")
        allowed = ("openai", "offline")
        if isinstance(provider, str) and provider.lower() not in allowed:
            extra = (
                " DeepSeek support was removed; it was an OpenAI-compatible endpoint, "
                "so set LLM_PROVIDER=openai plus LLM_BASE_URL=https://api.deepseek.com/v1 "
                "if you still want it."
                if provider.lower() == "deepseek" else ""
            )
            raise ValueError(
                f"LLM_PROVIDER={provider!r} is not supported. "
                f"Use one of: {', '.join(allowed)}.{extra}"
            )
        return values

    # ---------------------------------------------------------------- app
    app_name: str = "ShopSphere Support Assistant"
    company_name: str = "ShopSphere"
    environment: str = "development"
    log_level: str = "INFO"
    cors_origins: str = "*"

    # ---------------------------------------------------------------- llm
    # `offline` is a deterministic, retrieval-only fallback so the project still
    # runs (and tests still pass) with no API key present.
    llm_provider: Provider = "openai"
    openai_api_key: str | None = None
    llm_model: str | None = None          # overrides the provider default
    # Point at any OpenAI-compatible endpoint (self-hosted vLLM/Ollama, a gateway,
    # a proxy, or a local mock) without touching code.
    llm_base_url: str | None = None
    llm_temperature: float = 0.0

    # Reasoning is ON. Note the trade-off, because it is not optional: a gpt-5 model
    # accepts temperature ONLY when reasoning is off, so with any effort above "none"
    # `llm_temperature` no longer applies and sampling is on. Repeatability therefore
    # comes from the answer contract in the prompt and, decisively, from the
    # post-generation verification in app/agent/verify.py - which is checked, not
    # hoped for. Set "none" if you need temperature control back instead.
    llm_reasoning_effort: ReasoningEffort = "low"

    # Reasoning tokens are billed as OUTPUT tokens and count against the same budget
    # as the answer. With only `llm_max_tokens` available, reasoning can consume the
    # whole allowance and the model returns empty content - which would silently
    # degrade every answer to the extractive fallback. This headroom is added on top
    # of the answer budget whenever reasoning is enabled.
    llm_reasoning_token_headroom: int = 2500
    llm_max_tokens: int = 700
    llm_timeout: int = 45
    llm_max_retries: int = 3

    # ---------------------------------------------------------------- embeddings
    # Local sentence-transformers by default: it keeps the whole RAG path independent
    # of the chat provider, including endpoints with no embeddings route.
    embedding_backend: EmbeddingBackend = "local"
    local_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    openai_embedding_model: str = "text-embedding-3-small"

    # ---------------------------------------------------------------- vector store
    # faiss  = embedded index, no server, default (86 chunks: exact and fastest)
    # chroma = a real vector database, embedded on disk or over HTTP
    vector_store: VectorStore = "faiss"
    chroma_host: str | None = None          # set to talk to a Chroma server
    chroma_port: int = 8000

    # ---------------------------------------------------------------- retrieval
    retrieval_top_k: int = 4
    retrieval_candidates: int = 12
    # Hybrid score = dense * w + sparse * (1 - w)
    hybrid_dense_weight: float = 0.6
    # Below this fused score we treat the KB as silent and refuse / escalate.
    relevance_threshold: float = 0.30
    # Far below threshold means the question is not about us at all (measured:
    # in-scope questions score >=0.40, out-of-scope ones <=0.22). Above this but
    # below relevance_threshold means "ours, but the KB does not cover it" -> ticket.
    out_of_scope_score_ceiling: float = 0.25
    # Soft preference for the categories the predicted intent implies. Deliberately
    # small: it should reorder near-ties, never override a clearly better chunk.
    category_boost: float = 1.12
    # Verify every generated answer against its own sources before returning it.
    # Off only for measuring the unguarded baseline.
    verify_grounding: bool = True

    # Cross-encoder reranking: implemented, measured, and OFF by default. On this
    # corpus it buys +0.015 MRR (one case out of 45 moving from rank 2 to rank 1)
    # for 3.3x retrieval latency and a ~90 MB download - and recall@4 is already
    # 100%, so the chunk it promotes was already in the prompt. It earns its place
    # on a corpus where recall is the bottleneck, not this one. Reproduce the
    # numbers with: python scripts/evaluate.py --compare-rerank
    reranker_enabled: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_candidates: int = 12          # how many hybrid hits to reorder

    # ---------------------------------------------------------------- agent
    max_history_messages: int = 20         # rolling window kept in the LLM prompt
    summarize_after_messages: int = 12     # older turns get compressed into a summary
    frustration_escalation_threshold: int = 3
    repeat_question_threshold: int = 3

    # ---------------------------------------------------------------- auth
    jwt_secret: str = DEFAULT_JWT_SECRET
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60 * 12
    allow_anonymous_chat: bool = True      # demo/eval friendliness

    # ---------------------------------------------------------------- paths
    data_dir: Path = ROOT / "data"
    index_dir: Path = ROOT / "storage" / "index"
    db_path: Path = ROOT / "storage" / "shopsphere.db"
    checkpoint_db_path: Path = ROOT / "storage" / "checkpoints.db"

    # LangSmith tracing. Enabling this exports full prompts and completions to an
    # external service, so it is opt-in and requires a key to do anything.
    tracing_enabled: bool = Field(default=False, description="LangSmith tracing")
    langsmith_api_key: str | None = None
    langsmith_project: str = "shopsphere-support"

    # ---------------------------------------------------------------- derived
    @model_validator(mode="after")
    def _reject_insecure_production(self) -> "Settings":
        """Fail loudly rather than sign tokens with a public secret."""
        if self.environment.lower() in {"production", "prod"}:
            if self.jwt_secret == DEFAULT_JWT_SECRET:
                raise ValueError(
                    "JWT_SECRET is still the example value from .env.example. "
                    "Set a real secret (32+ random chars) before running with "
                    "ENVIRONMENT=production."
                )
            if len(self.jwt_secret) < 32:
                raise ValueError("JWT_SECRET must be at least 32 characters in production.")
        return self

    @model_validator(mode="after")
    def _resolve_provider(self) -> "Settings":
        if self.llm_provider != "offline" and not self.api_key:
            # No key for the requested provider: fall back instead of crashing.
            object.__setattr__(self, "llm_provider", "offline")
        for p in (self.index_dir, self.db_path.parent, self.checkpoint_db_path.parent):
            Path(p).mkdir(parents=True, exist_ok=True)
        return self

    def apply_tracing(self) -> bool:
        """Export the env vars LangChain reads. Returns whether tracing is live."""
        import os

        if not (self.tracing_enabled and self.langsmith_api_key):
            os.environ.pop("LANGSMITH_TRACING", None)
            os.environ.pop("LANGCHAIN_TRACING_V2", None)
            return False
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGCHAIN_TRACING_V2"] = "true"          # older readers
        os.environ["LANGSMITH_API_KEY"] = self.langsmith_api_key
        os.environ["LANGSMITH_PROJECT"] = self.langsmith_project
        return True

    @property
    def api_key(self) -> str | None:
        return self.openai_api_key if self.llm_provider == "openai" else None

    @property
    def is_reasoning_model(self) -> bool:
        return self.chat_model.lower().startswith(REASONING_MODEL_PREFIXES)

    @property
    def reasoning_enabled(self) -> bool:
        """A reasoning model actually doing reasoning."""
        return self.is_reasoning_model and self.llm_reasoning_effort != "none"

    @property
    def effective_max_tokens(self) -> int:
        """Answer budget, plus headroom for reasoning tokens when they apply."""
        if self.reasoning_enabled:
            return self.llm_max_tokens + self.llm_reasoning_token_headroom
        return self.llm_max_tokens

    @property
    def temperature_applies(self) -> bool:
        """False when the provider will ignore temperature (reasoning models)."""
        return not self.reasoning_enabled

    @property
    def provider_defaults(self) -> dict[str, str]:
        return PROVIDER_DEFAULTS.get(self.llm_provider, PROVIDER_DEFAULTS["openai"])

    @property
    def chat_model(self) -> str:
        return self.llm_model or self.provider_defaults["chat_model"]

    @property
    def base_url(self) -> str:
        return self.llm_base_url or self.provider_defaults["base_url"]

    @property
    def structured_output_method(self) -> str:
        return self.provider_defaults["structured_output_method"]

    @property
    def llm_available(self) -> bool:
        return self.llm_provider != "offline"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def describe(self) -> dict[str, object]:
        return {
            "provider": self.llm_provider,
            "chat_model": self.chat_model if self.llm_available else None,
            "base_url": self.base_url if self.llm_available else None,
            "vector_store": self.vector_store,
            "embedding_backend": self.embedding_backend,
            "embedding_model": (
                self.local_embedding_model
                if self.embedding_backend == "local"
                else self.openai_embedding_model
            ),
            # Report the temperature the provider will actually honour, not the one
            # we asked for - a reasoning model silently ignores it.
            "temperature": self.llm_temperature if self.temperature_applies else None,
            "temperature_applies": self.temperature_applies,
            # Only meaningful when a model is configured; offline mode reports None
            # here for the same reason it reports no chat_model.
            "reasoning_effort": (
                self.llm_reasoning_effort
                if self.llm_available and self.is_reasoning_model
                else None
            ),
            "max_output_tokens": self.effective_max_tokens if self.llm_available else None,
            # What repeatability rests on, given the above.
            "determinism": (
                "prompt contract + post-generation verification"
                if self.llm_available and not self.temperature_applies
                else "temperature=0 + post-generation verification"
            ),
            "llm_available": self.llm_available,
            "retrieval_top_k": self.retrieval_top_k,
            "relevance_threshold": self.relevance_threshold,
        }


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
