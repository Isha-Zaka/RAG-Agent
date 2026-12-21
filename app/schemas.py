from typing import Literal
from pydantic import BaseModel, Field


class SearchFilters(BaseModel):
    source: str | None = None
    file_type: Literal["pdf", "docx", "txt", "md"] | None = None


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    filters: SearchFilters | None = None


class RetrievedChunk(BaseModel):
    chunk_id: str
    text: str
    source: str
    page: int | None = None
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
    chunk_id: str
    excerpt: str


class RetrievalDiagnostics(BaseModel):
    attempts: int
    strategy: Literal["simple", "parallel", "sequential"] | None = None
    blocked_hop: bool = False
    stop_reason: Literal["answered", "budget_exhausted", "invalid_grade",
                         "invalid_rewrite", "repeated_query", "generation_rejected"]


class ChatResponse(BaseModel):
    status: Literal["answered", "insufficient_evidence"]
    answer: str
    citations: list[Citation]
    retrieval: RetrievalDiagnostics | None = None
