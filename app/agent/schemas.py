from pydantic import BaseModel, Field


class EvidenceGrade(BaseModel):
    relevant_ids: list[str]
    sufficient_evidence: bool
    missing_information: str = Field(description="What is missing, or empty if sufficient.")


class QueryRewrite(BaseModel):
    query: str = Field(description="A different targeted enterprise search query; empty if none is useful.")
