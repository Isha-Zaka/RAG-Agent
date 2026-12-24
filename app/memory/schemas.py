from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class MemoryTurn(BaseModel):
    """One completed exchange, not a retrieved evidence record."""
    model_config = ConfigDict(frozen=True)

    user: str
    standalone_question: str
    assistant: str
    status: Literal["answered", "insufficient_evidence", "clarification_required"]

    @property
    def text_chars(self) -> int:
        return len(self.user) + len(self.standalone_question) + len(self.assistant)


class ContextDecision(BaseModel):
    mode: Literal["standalone", "rewrite", "clarify"]
    standalone_question: str = Field(description="Full standalone question if mode=rewrite; otherwise empty.")
    clarification_question: str = Field(description="One focused question if mode=clarify; otherwise empty.")


class ConversationSummary(BaseModel):
    summary: str
