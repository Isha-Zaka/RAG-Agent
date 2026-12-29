from typing import Annotated, TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from app.schemas import RetrievedChunk, AuthorizedSearch, ChatResponse


class AgentState(TypedDict):
    question: str
    filters: AuthorizedSearch | None
    messages: Annotated[list[AnyMessage], add_messages]
    search_query: str
    attempted_queries: list[str]
    attempts: int
    candidates: list[RetrievedChunk]
    evidence: list[RetrievedChunk]
    sufficient: bool
    missing_information: str
    stop_reason: str
    response: ChatResponse | None
