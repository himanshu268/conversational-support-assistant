"""FastAPI application entry point.

Run:  uvicorn app.main:app --reload
Docs: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse

from app import __version__
from app.api import (
    routes_admin,
    routes_auth,
    routes_chat,
    routes_crm,
    routes_feedback,
    routes_kb,
    routes_stream,
)
from app.config import get_settings
from app.db import init_db

settings = get_settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
)
logger = logging.getLogger("app")

API_PREFIX = "/api/v1"
WEB_DIR = Path(__file__).resolve().parents[1] / "ui" / "web"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Warm everything up at boot so the first customer message is not slow."""
    init_db()
    logger.info("provider config: %s", settings.describe())
    if settings.apply_tracing():
        logger.info("LangSmith tracing enabled, project=%s", settings.langsmith_project)
    elif settings.tracing_enabled:
        logger.warning("TRACING_ENABLED is set but LANGSMITH_API_KEY is missing - "
                       "tracing is off")
    try:
        from app.rag.retriever import get_retriever

        logger.info("knowledge base: %s", get_retriever().stats())
    except Exception as exc:                                  # pragma: no cover
        logger.error("retriever unavailable: %s", exc)
    try:
        from app.agent.graph import get_app

        get_app()
    except Exception as exc:                                  # pragma: no cover
        logger.error("graph could not be compiled: %s", exc)
    if not settings.llm_available:
        logger.warning(
            "No LLM provider configured - running in offline extractive mode. "
            "Set OPENAI_API_KEY in .env for generated answers."
        )
    yield


app = FastAPI(
    title=settings.app_name,
    version=__version__,
    description=(
        "Multi-turn conversational AI assistant for e-commerce customer service.\n\n"
        "- Retrieval-augmented answers grounded in a 50-FAQ + 4-policy knowledge base\n"
        "- Hybrid retrieval (FAISS dense + BM25 sparse) with an explicit grounding threshold\n"
        "- LangGraph state machine with SQLite checkpointing for per-session memory\n"
        "- Sentiment and frustration detection, and real human handoff via graph interrupt\n"
        "- OpenAI (or any OpenAI-compatible endpoint); extractive offline fallback\n"
    ),
    lifespan=lifespan,
)

# Starlette does not send a literal "*" when credentials are enabled - it echoes
# the caller's Origin back, which would let *any* site make credentialed requests.
# Auth here is a Bearer token in a header, which needs no credentials flag, so the
# flag is only enabled when an explicit origin list is configured.
_wildcard_cors = "*" in settings.cors_origin_list
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=not _wildcard_cors,
    allow_methods=["*"],
    allow_headers=["*"],
)
if _wildcard_cors and settings.environment == "production":
    logger.warning(
        "CORS_ORIGINS is '*' in production. Set an explicit origin list; "
        "cookie-based credentials are disabled while it is a wildcard."
    )

app.include_router(routes_auth.router, prefix=API_PREFIX)
app.include_router(routes_chat.router, prefix=API_PREFIX)
app.include_router(routes_stream.router, prefix=API_PREFIX)
app.include_router(routes_feedback.router, prefix=API_PREFIX)
app.include_router(routes_crm.router, prefix=API_PREFIX)
app.include_router(routes_kb.router, prefix=API_PREFIX)
app.include_router(routes_admin.router, prefix=API_PREFIX)


@app.get("/", include_in_schema=False)
def root():
    """Serve the chat UI if present, otherwise send the caller to the docs."""
    index = WEB_DIR / "index.html"
    if index.exists():
        return FileResponse(index)
    return RedirectResponse("/docs")


@app.get("/admin", include_in_schema=False)
def admin_ui():
    """The knowledge-base editor. Reads are open; every write needs a login."""
    page = WEB_DIR / "admin.html"
    if page.exists():
        return FileResponse(page)
    return RedirectResponse("/docs")


@app.get("/healthz", include_in_schema=False)
def healthz() -> dict:
    return {"status": "ok", "version": __version__}
