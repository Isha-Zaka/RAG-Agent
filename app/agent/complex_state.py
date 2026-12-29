import operator
from typing import Annotated, TypedDict
from pydantic import BaseModel
from app.agent.planning import RetrievalPlan, PlannedSearch, SearchJob
from app.schemas import RetrievedChunk, AuthorizedSearch, ChatResponse


class SearchResult(BaseModel):
    job: SearchJob
    chunks: list[RetrievedChunk]


class WorkerState(TypedDict):
    job: SearchJob
    filters: AuthorizedSearch | None


class ComplexState(TypedDict):
    question: str
    filters: AuthorizedSearch | None
    plan: RetrievalPlan | None
    next_step: int
    pending: list[PlannedSearch]
    jobs: list[SearchJob]
    attempts: int
    attempted: list[tuple[str, str]]
    # Workers append independent results. They never update shared counters.
    results: Annotated[list[SearchResult], operator.add]
    candidates: list[RetrievedChunk]
    evidence: list[RetrievedChunk]
    sufficient: bool
    missing_information: str
    blocked_hop: bool
    stop_reason: str
    response: ChatResponse | None
