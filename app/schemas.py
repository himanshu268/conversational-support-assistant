"""API request/response models."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, EmailStr, Field


# ------------------------------------------------------------------ auth

class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=64)
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    full_name: Optional[str] = Field(default=None, max_length=120)
    # Links the login to a mock CRM profile for personalised answers.
    customer_id: Optional[str] = Field(default=None, examples=["CUST-10001"])


class LoginRequest(BaseModel):
    username: str = Field(description="username or email")
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: "UserOut"


class UserOut(BaseModel):
    id: str
    username: str
    email: str
    full_name: Optional[str] = None
    customer_id: Optional[str] = None
    created_at: Optional[datetime] = None

    model_config = {"from_attributes": True}


# ------------------------------------------------------------------ chat

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: Optional[str] = Field(
        default=None, description="omit to start a new session"
    )
    channel: str = Field(default="web")
    # Anonymous callers may name a CRM profile to demo personalisation.
    customer_id: Optional[str] = Field(default=None, examples=["CUST-10001"])


class SourceOut(BaseModel):
    chunk_id: str
    title: str
    citation: str
    doc_type: str
    category: str
    score: float
    dense_score: float
    sparse_score: float
    last_updated: str = ""


class SentimentOut(BaseModel):
    label: str
    score: float
    frustration_level: int
    wants_human: bool
    is_urgent: bool
    signals: list[str] = Field(default_factory=list)


class EscalationOut(BaseModel):
    ticket_id: str
    reason: str
    reason_explanation: str
    priority: str
    ack_target: str
    queue_position: int
    created_at: str
    channels: list[str] = Field(default_factory=list)
    transcript_turns: int = 0


class VerificationOut(BaseModel):
    """Result of the runtime grounding check on this answer."""

    ok: bool
    has_citations: bool = False
    cited_sources: list[int] = Field(default_factory=list)
    invalid_citations: list[int] = Field(default_factory=list)
    unsupported_numbers: list[str] = Field(default_factory=list)
    unsupported_ranges: list[str] = Field(default_factory=list)
    unsupported_dates: list[str] = Field(default_factory=list)
    problems: list[str] = Field(default_factory=list)


class InjectionOut(BaseModel):
    """Set when the turn was a detected prompt-injection attempt."""

    is_attempt: bool
    kind: Optional[str] = None
    label: str = ""
    matched: str = ""


class ChatResponse(BaseModel):
    session_id: str
    message_id: str = Field(description="use this id to submit feedback")
    answer: str
    answer_type: str
    intent: str
    intent_confidence: float
    grounded: bool
    top_score: float
    sources: list[SourceOut] = Field(default_factory=list)
    sentiment: Optional[SentimentOut] = None
    verification: Optional[VerificationOut] = Field(
        default=None,
        description="runtime grounding check; ok=false answers are never returned",
    )
    injection: Optional[InjectionOut] = Field(
        default=None, description="present when an injection attempt was blocked"
    )
    escalated: bool = False
    awaiting_human: bool = False
    escalation: Optional[EscalationOut] = None
    tools_used: list[str] = Field(default_factory=list)
    turn_count: int = 0
    path: list[str] = Field(default_factory=list, description="graph nodes traversed")
    latency_ms: int = 0
    provider: str = ""
    model: str = ""
    token_usage: Optional[dict[str, Any]] = None
    created_at: datetime


class AgentReplyRequest(BaseModel):
    """A human agent taking over a suspended session."""

    message: str = Field(min_length=1, max_length=4000)
    agent_name: str = Field(default="Support agent", max_length=80)


# ------------------------------------------------------------------ sessions

class MessageOut(BaseModel):
    id: str
    role: str
    content: str
    turn_index: int
    intent: Optional[str] = None
    sentiment: Optional[str] = None
    sentiment_score: Optional[float] = None
    answer_type: Optional[str] = None
    grounded: Optional[bool] = None
    top_score: Optional[float] = None
    sources: Optional[list[Any]] = None
    verification: Optional[dict[str, Any]] = None
    tools_used: Optional[list[Any]] = None
    latency_ms: Optional[int] = None
    provider: Optional[str] = None
    model: Optional[str] = None
    created_at: datetime

    model_config = {"from_attributes": True}


class SessionOut(BaseModel):
    id: str
    user_id: Optional[str] = None
    customer_id: Optional[str] = None
    channel: str
    status: str
    title: Optional[str] = None
    turn_count: int
    escalated: bool
    frustration_events: int
    created_at: datetime
    last_active_at: datetime

    model_config = {"from_attributes": True}


class SessionDetail(SessionOut):
    messages: list[MessageOut] = Field(default_factory=list)
    summary: Optional[str] = None
    awaiting_human: bool = False


# ------------------------------------------------------------------ feedback

class FeedbackRequest(BaseModel):
    message_id: str
    rating: Literal["up", "down"]
    comment: Optional[str] = Field(default=None, max_length=2000)
    reason: Optional[str] = Field(
        default=None,
        description="wrong|incomplete|not_grounded|too_long|off_topic|rude|other",
        max_length=48,
    )


class FeedbackOut(BaseModel):
    id: str
    message_id: str
    session_id: str
    rating: str
    comment: Optional[str] = None
    reason: Optional[str] = None
    review_status: str
    created_at: datetime

    model_config = {"from_attributes": True}


class ReviewQueueItem(BaseModel):
    """A disliked answer, with everything needed to fix the prompt or the KB."""

    feedback_id: str
    created_at: datetime
    rating: str
    reason: Optional[str] = None
    comment: Optional[str] = None
    review_status: str
    session_id: str
    question: Optional[str] = None
    answer: str
    intent: Optional[str] = None
    answer_type: Optional[str] = None
    grounded: Optional[bool] = None
    top_score: Optional[float] = None
    retrieved_sources: list[Any] = Field(default_factory=list)
    suggested_action: str


class ReviewUpdateRequest(BaseModel):
    review_status: Literal["pending", "in_review", "actioned", "dismissed"]
    reviewer_note: Optional[str] = Field(default=None, max_length=2000)


# ------------------------------------------------------------------ knowledge base

class FAQCreateRequest(BaseModel):
    question: str = Field(min_length=8, max_length=300)
    answer: str = Field(min_length=20, max_length=4000)
    category: str = Field(description="one of the knowledge-base categories")
    tags: list[str] = Field(default_factory=list, max_length=12)
    # Supply an existing chunk_id to override an authored entry instead of adding one.
    chunk_id: Optional[str] = Field(default=None, max_length=48)
    note: Optional[str] = Field(default=None, max_length=500)


class FAQUpdateRequest(BaseModel):
    question: Optional[str] = Field(default=None, min_length=8, max_length=300)
    answer: Optional[str] = Field(default=None, min_length=20, max_length=4000)
    category: Optional[str] = None
    tags: Optional[list[str]] = Field(default=None, max_length=12)
    status: Optional[Literal["active", "disabled"]] = None
    note: Optional[str] = Field(default=None, max_length=500)


class FAQOut(BaseModel):
    id: str
    chunk_id: str
    question: str
    answer: str
    category: str
    tags: list[str] = Field(default_factory=list)
    status: str
    origin: str
    note: Optional[str] = None
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class FAQWriteResponse(BaseModel):
    """The entry, plus proof that the change is actually searchable."""

    entry: Optional[FAQOut] = None
    deleted_chunk_id: Optional[str] = None
    reindexed_ms: int
    indexed_chunks: int
    retrieval_check: Optional[dict[str, Any]] = Field(
        default=None,
        description="the new/updated entry's own question, run back through retrieval",
    )
    still_answered_by: Optional[dict[str, Any]] = Field(
        default=None,
        description=(
            "set when retiring: the chunks that STILL answer that question. Retiring one "
            "chunk removes that chunk, not a fact repeated in another one."
        ),
    )
    competing_figures: Optional[list[dict[str, Any]]] = Field(
        default=None,
        description=(
            "other chunks stating a DIFFERENT number in the same unit about the same "
            "topic - found lexically, because retrieval cannot: the membership terms "
            "promise a 45-day return window and no paraphrase of the FAQ retrieves them. "
            "Review these; do not retire them blind, since a chunk may hold unrelated "
            "content worth keeping."
        ),
    )


class SupersedeRequest(BaseModel):
    """Promote one chunk to be the only answer, by retiring the ones it replaces."""

    keep: str = Field(description="the chunk_id whose text is now correct")
    retire: list[str] = Field(
        default_factory=list,
        description=(
            "chunk_ids that state the superseded version of the same fact. `keep` is "
            "ignored if listed, so this cannot retire the answer it is promoting."
        ),
    )
    verify_question: Optional[str] = Field(
        default=None,
        description="question to re-run afterwards to prove the stale text is unreachable",
    )


class SupersedeResponse(BaseModel):
    keep: str
    retired: list[str]
    not_found: list[str] = Field(default_factory=list)
    indexed_chunks: Optional[int] = None
    reindexed_ms: Optional[int] = None
    still_reachable: list[str] = Field(
        default_factory=list,
        description="retired chunks that a probe query can STILL reach - must be empty",
    )
    probes: list[dict[str, Any]] = Field(
        default_factory=list,
        description=(
            "one row per question the retired chunks used to answer, re-run through the "
            "real retrieval top-k: whether the kept entry now wins it, and at what score"
        ),
    )
    coverage_gaps: list[str] = Field(
        default_factory=list,
        description=(
            "questions that now retrieve NOTHING above the grounding threshold - "
            "retiring removed an answer the kept entry does not replace. Fix by editing "
            "the retired chunk's text instead of retiring it."
        ),
    )


class KBFileEntry(BaseModel):
    chunk_id: str
    question: str
    # The stored answer, so the admin screen can show what is actually indexed rather
    # than only its title.
    answer: str = ""
    category: str
    doc_type: str
    citation: str
    tags: list[str] = Field(default_factory=list)
    overridden: bool = False
    disabled: bool = False


class KBDocumentOut(BaseModel):
    id: str
    filename: str
    title: str
    category: str
    content_type: Optional[str] = None
    size_bytes: int
    chunk_count: int
    char_count: int
    created_at: datetime

    model_config = {"from_attributes": True}


class DocumentUploadResponse(BaseModel):
    document: KBDocumentOut
    chunks: list[dict[str, Any]] = Field(
        default_factory=list, description="the chunks that were embedded"
    )
    reindexed_ms: int
    indexed_chunks: int
    retrieval_check: Optional[dict[str, Any]] = None


class KBOverview(BaseModel):
    documents: int = 0
    document_chunks: int = 0
    file_entries: int
    file_faqs: int
    file_policy_sections: int
    manual_entries: int
    overrides: int
    disabled: int
    indexed_chunks: int
    categories: list[str]


# ------------------------------------------------------------------ admin

class HealthResponse(BaseModel):
    status: str
    version: str
    provider: dict[str, Any]
    index: dict[str, Any]
    counts: dict[str, int]


class AnalyticsResponse(BaseModel):
    sessions: int
    messages: int
    user_messages: int
    assistant_messages: int
    escalations: int
    escalation_rate: float
    grounded_rate: float
    feedback_total: int
    thumbs_up: int
    thumbs_down: int
    satisfaction_rate: float
    avg_latency_ms: float
    intents: dict[str, int]
    answer_types: dict[str, int]
    sentiments: dict[str, int]
    top_sources: dict[str, int]
    knowledge_gaps: list[dict[str, Any]]


TokenResponse.model_rebuild()
