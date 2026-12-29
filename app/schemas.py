from typing import Literal
from uuid import UUID
from pydantic import BaseModel, ConfigDict, Field, field_validator
from app.security.identity import normalize_groups


class SearchFilters(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    source: str | None = Field(default=None, max_length=2048)
    file_type: Literal["pdf", "docx", "txt", "md"] | None = None


class AuthorizedSearch(BaseModel):
    """Server-created scope; not part of the HTTP request schema."""
    model_config = ConfigDict(frozen=True, extra="forbid")
    groups: tuple[str, ...]
    filters: SearchFilters | None = None

    @field_validator("groups", mode="before")
    @classmethod
    def valid_groups(cls, value):
        return normalize_groups(value)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=4000)
    filters: SearchFilters | None = None
    thread_id: UUID | None = None


class RetrievedChunk(BaseModel):
    chunk_id: str
    text: str
    source: str
    page: int | None = None
    document_id: str | None = None
    content_version: str | None = None
    source_modified_at: str | None = None
    score: float
    score_type: Literal["cosine", "rrf", "bm25"] = "cosine"
    rerank_score: float | None = None


class Claim(BaseModel):
    text: str
    citation_ids: list[str]


class GroundedAnswer(BaseModel):
    sufficient_evidence: bool
    claims: list[Claim]


class Citation(BaseModel):
    citation_id: str
    source: str
    page: int | None = None
    document_id: str | None = None
    content_version: str | None = None
    source_modified_at: str | None = None
    chunk_id: str
    excerpt: str


class RetrievalDiagnostics(BaseModel):
    attempts: int
    strategy: Literal["simple", "parallel", "sequential"] | None = None
    blocked_hop: bool = False
    stop_reason: Literal["answered", "budget_exhausted", "invalid_grade",
                         "invalid_rewrite", "repeated_query", "generation_rejected"]


class ConversationDiagnostics(BaseModel):
    contextualized: bool
    recent_turns: int
    summary_present: bool
    summary_degraded: bool


class ChatResponse(BaseModel):
    status: Literal["answered", "insufficient_evidence", "clarification_required"]
    answer: str
    citations: list[Citation]
    retrieval: RetrievalDiagnostics | None = None
    thread_id: UUID | None = None
    conversation: ConversationDiagnostics | None = None
