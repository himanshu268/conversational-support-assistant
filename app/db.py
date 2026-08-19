"""SQLite persistence for users, sessions, message logs, feedback and escalations.

SQLAlchemy 2.0 typed ORM. Deliberately separate from the LangGraph checkpoint DB:
checkpoints are agent working memory, this is the audit/analytics record.
"""
from __future__ import annotations

import logging
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    create_engine,
    event,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

from app.config import get_settings

logger = logging.getLogger(__name__)

settings = get_settings()


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: new_id("usr"))
    username: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    email: Mapped[str] = mapped_column(String(160), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(200))
    full_name: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    # Links a login to the (mock) CRM profile used for personalised answers.
    customer_id: Mapped[Optional[str]] = mapped_column(String(40), nullable=True, index=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    sessions: Mapped[list["ChatSession"]] = relationship(back_populates="user")


class ChatSession(Base):
    __tablename__ = "chat_sessions"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: new_id("ses"))
    user_id: Mapped[Optional[str]] = mapped_column(ForeignKey("users.id"), nullable=True, index=True)
    customer_id: Mapped[Optional[str]] = mapped_column(String(40), nullable=True, index=True)
    channel: Mapped[str] = mapped_column(String(24), default="web")
    status: Mapped[str] = mapped_column(String(24), default="active")     # active|escalated|closed
    title: Mapped[Optional[str]] = mapped_column(String(160), nullable=True)
    turn_count: Mapped[int] = mapped_column(Integer, default=0)
    escalated: Mapped[bool] = mapped_column(Boolean, default=False)
    frustration_events: Mapped[int] = mapped_column(Integer, default=0)
    meta: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    last_active_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    user: Mapped[Optional[User]] = relationship(back_populates="sessions")
    messages: Mapped[list["MessageLog"]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )


class MessageLog(Base):
    """One row per user turn and per assistant turn, with full analysis metadata."""

    __tablename__ = "message_logs"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: new_id("msg"))
    session_id: Mapped[str] = mapped_column(ForeignKey("chat_sessions.id"), index=True)
    turn_index: Mapped[int] = mapped_column(Integer, default=0)
    role: Mapped[str] = mapped_column(String(16))                        # user|assistant|system
    content: Mapped[str] = mapped_column(Text)

    intent: Mapped[Optional[str]] = mapped_column(String(40), nullable=True, index=True)
    sentiment: Mapped[Optional[str]] = mapped_column(String(24), nullable=True, index=True)
    sentiment_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    frustration_level: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    answer_type: Mapped[Optional[str]] = mapped_column(String(32), nullable=True, index=True)
    grounded: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    top_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    sources: Mapped[Optional[list[Any]]] = mapped_column(JSON, nullable=True)
    # Runtime grounding-check outcome, so an audit can show every answer was verified.
    verification: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    verified: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True, index=True)
    tools_used: Mapped[Optional[list[Any]]] = mapped_column(JSON, nullable=True)
    latency_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    token_usage: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    provider: Mapped[Optional[str]] = mapped_column(String(24), nullable=True)
    model: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)

    session: Mapped[ChatSession] = relationship(back_populates="messages")
    feedback: Mapped[list["Feedback"]] = relationship(
        back_populates="message", cascade="all, delete-orphan"
    )


class Feedback(Base):
    """Thumbs up/down plus free text. Downvotes feed the prompt-refinement queue."""

    __tablename__ = "feedback"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: new_id("fb"))
    message_id: Mapped[str] = mapped_column(ForeignKey("message_logs.id"), index=True)
    session_id: Mapped[str] = mapped_column(String(40), index=True)
    rating: Mapped[str] = mapped_column(String(8), index=True)            # up|down
    comment: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    reason: Mapped[Optional[str]] = mapped_column(String(48), nullable=True, index=True)
    # Retraining / prompt-refinement workflow state.
    review_status: Mapped[str] = mapped_column(String(24), default="pending", index=True)
    reviewer_note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)

    message: Mapped[MessageLog] = relationship(back_populates="feedback")


class KBDocument(Base):
    """A document uploaded through the admin UI and embedded into the index.

    The extracted chunks are stored as `KBEntry` rows referencing this one, so a
    document rides the same merge path as a hand-written FAQ — nothing in retrieval
    needs to know where a chunk came from. Deleting the document deletes its chunks.
    """

    __tablename__ = "kb_documents"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: new_id("doc"))
    filename: Mapped[str] = mapped_column(String(200))
    title: Mapped[str] = mapped_column(String(200))
    category: Mapped[str] = mapped_column(String(40), index=True)
    content_type: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    char_count: Mapped[int] = mapped_column(Integer, default=0)
    author_id: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    entries: Mapped[list["KBEntry"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )


class KBEntry(Base):
    """A knowledge-base entry authored or overridden at runtime.

    The files in data/ stay the authored baseline; this table holds what an operator
    changes through the admin UI. Three reasons it is a table rather than a file write:

    * The container's data/ is baked into the image, so a file write would be lost on
      restart. This table lives in the mounted volume.
    * Editing a CSV from a web request has no audit trail and no concurrency story.
    * A `disabled` row can retire a *file* FAQ without editing the file, which keeps
      the authored corpus reviewable in git.

    `chunk_id` is the join to the file corpus: a row whose chunk_id matches a file
    chunk overrides it, and a new id adds a new entry.
    """

    __tablename__ = "kb_entries"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: new_id("kb"))
    chunk_id: Mapped[str] = mapped_column(String(48), unique=True, index=True)
    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    category: Mapped[str] = mapped_column(String(40), index=True)
    tags: Mapped[list[Any]] = mapped_column(JSON, default=list)
    # active   -> indexed
    # disabled -> excluded from the index (retires a file entry without a file edit)
    status: Mapped[str] = mapped_column(String(16), default="active", index=True)
    # manual   -> a new entry created here
    # override -> replaces a file-based chunk with the same chunk_id
    # document -> one chunk of an uploaded document
    origin: Mapped[str] = mapped_column(String(16), default="manual", index=True)
    document_id: Mapped[Optional[str]] = mapped_column(
        ForeignKey("kb_documents.id"), nullable=True, index=True
    )
    author_id: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )

    document: Mapped[Optional[KBDocument]] = relationship(back_populates="entries")


class Escalation(Base):
    __tablename__ = "escalations"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: new_id("esc"))
    ticket_id: Mapped[str] = mapped_column(String(24), unique=True, index=True)
    session_id: Mapped[str] = mapped_column(String(40), index=True)
    user_id: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    customer_id: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    reason: Mapped[str] = mapped_column(String(48), index=True)
    reason_detail: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    priority: Mapped[str] = mapped_column(String(16), default="P3", index=True)
    intent: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    sentiment: Mapped[Optional[str]] = mapped_column(String(24), nullable=True)
    status: Mapped[str] = mapped_column(String(24), default="open", index=True)
    queue_position: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    transcript: Mapped[Optional[list[Any]]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)

    __table_args__ = (Index("ix_esc_status_created", "status", "created_at"),)


# ------------------------------------------------------------------ engine setup

engine: Engine = create_engine(
    f"sqlite:///{settings.db_path}",
    connect_args={"check_same_thread": False},
    future=True,
)


@event.listens_for(engine, "connect")
def _sqlite_pragmas(dbapi_conn, _record):
    """WAL + FK enforcement: concurrent reads while the API writes logs."""
    cur = dbapi_conn.cursor()
    cur.execute("PRAGMA journal_mode=WAL")
    cur.execute("PRAGMA foreign_keys=ON")
    cur.execute("PRAGMA synchronous=NORMAL")
    cur.close()


SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False, future=True)


def init_db() -> None:
    """Create missing tables, then add any columns a newer model expects.

    `create_all` creates tables but never alters an existing one, so a schema change
    would silently not apply to a database that already exists — which for a reviewer
    means "it worked on a clean checkout and broke on mine". This backfills added
    columns instead of asking anyone to delete their data.

    A real deployment uses Alembic; this is deliberately the smallest thing that keeps
    a development database usable across a schema change, and it only ever ADDs.
    """
    Base.metadata.create_all(engine)
    _add_missing_columns()


def _add_missing_columns() -> None:
    from sqlalchemy import inspect as sa_inspect
    from sqlalchemy import text

    inspector = sa_inspect(engine)
    existing_tables = set(inspector.get_table_names())

    for table_name, table in Base.metadata.tables.items():
        if table_name not in existing_tables:
            continue
        present = {c["name"] for c in inspector.get_columns(table_name)}
        for column in table.columns:
            if column.name in present:
                continue
            # SQLite can only add a nullable column (or one with a constant default),
            # which is exactly what an additive model change should be anyway.
            if not column.nullable and column.default is None:
                logger.warning(
                    "cannot add non-nullable column %s.%s to an existing table; "
                    "delete storage/*.db to pick up this change",
                    table_name, column.name,
                )
                continue
            ddl = column.type.compile(engine.dialect)
            with engine.begin() as conn:
                conn.execute(text(f'ALTER TABLE "{table_name}" ADD COLUMN "{column.name}" {ddl}'))
            logger.info("added column %s.%s", table_name, column.name)


@contextmanager
def session_scope() -> Iterator[Session]:
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def get_db() -> Iterator[Session]:
    """FastAPI dependency."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
