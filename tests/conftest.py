"""Test fixtures.

Every test run gets its own SQLite files (app DB + LangGraph checkpoints) so
tests never see each other's sessions and never touch the demo database.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_TMP = tempfile.mkdtemp(prefix="shopsphere-tests-")
os.environ.update({
    "DB_PATH": str(Path(_TMP) / "test.db"),
    "CHECKPOINT_DB_PATH": str(Path(_TMP) / "test-checkpoints.db"),
    "LLM_PROVIDER": "offline",          # deterministic: no network in tests
    "OPENAI_API_KEY": "",
    "DEEPSEEK_API_KEY": "",
})


@pytest.fixture(scope="session", autouse=True)
def _bootstrap():
    from app.config import get_settings

    get_settings.cache_clear()
    from app.db import init_db

    init_db()
    yield


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture()
def db():
    from app.db import SessionLocal

    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture(scope="session")
def retriever():
    from app.rag.retriever import get_retriever

    return get_retriever()
