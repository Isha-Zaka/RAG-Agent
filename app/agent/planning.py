"""Structured V4 plans and deterministic scheduling policies."""
from typing import Literal
from pydantic import BaseModel, Field

SearchTool = Literal["hybrid", "keyword"]
Strategy = Literal["simple", "parallel", "sequential"]


class PlannedSearch(BaseModel):
    goal: str = Field(description="Evidence this search must find.")
    query: str = Field(description="Search query; blank for unresolved dependent hops.")
    tool: SearchTool = Field(description="Hybrid for semantic retrieval; keyword for identifiers or exact terms.")


class RetrievalPlan(BaseModel):
    strategy: Strategy
    steps: list[PlannedSearch]


class HopResolution(BaseModel):
    query: str
    tool: SearchTool
    anchor: str = Field(description="Exact entity or identifier copied from supporting retrieved text.")
    support_ids: list[str] = Field(description="IDs of earlier passages supporting the anchor.")


class CorrectiveSearch(BaseModel):
    query: str
    tool: SearchTool


class SearchJob(BaseModel):
    job_id: int
    goal: str
    query: str
    tool: SearchTool


def normalize(text: str) -> str:
    return " ".join(text.split()).casefold()


def search_key(tool: SearchTool, query: str) -> tuple[str, str]:
    return tool, normalize(query)


def validate_plan(plan: RetrievalPlan | None, question: str,
                  max_steps: int) -> RetrievalPlan:
    """Fallback to a single original-question search for an invalid plan."""
    fallback = RetrievalPlan(
        strategy="simple",
        steps=[PlannedSearch(goal=question, query=question, tool="hybrid")],
    )
    if plan is None:
        return fallback
    steps = plan.steps
    if not 1 <= len(steps) <= max_steps:
        return fallback
    if (plan.strategy == "simple") != (len(steps) == 1):
        return fallback
    keys = set()
    cleaned = []
    for i, step in enumerate(steps):
        goal, query = step.goal.strip(), step.query.strip()
        if not goal or len(goal) > 4000 or len(query) > 4000:
            return fallback
        if plan.strategy == "sequential" and i > 0:
            # A dependent query is never executed as planned; resolve it later.
            query = ""
        else:
            if not query or search_key(step.tool, query) in keys:
                return fallback
            keys.add(search_key(step.tool, query))
        cleaned.append(step.model_copy(update={"goal": goal, "query": query}))
    return plan.model_copy(update={"steps": cleaned})


def valid_hop(resolution: HopResolution | None, evidence: dict[str, str]) -> bool:
    """Verify references and require a literal evidence-derived anchor.

    This checks provenance of the anchor, not semantic entailment of the hop.
    """
    if resolution is None:
        return False
    query, anchor = resolution.query.strip(), normalize(resolution.anchor)
    if not query or len(query) > 4000 or not anchor or len(anchor) > 300:
        return False
    if not resolution.support_ids or any(i not in evidence for i in resolution.support_ids):
        return False
    if anchor not in normalize(query):
        return False
    return any(anchor in normalize(evidence[i]) for i in resolution.support_ids)


def reserve_jobs(steps: list[PlannedSearch], attempts: int,
                 attempted: list[tuple[str, str]], budget: int) -> list[SearchJob]:
    """Executed only by a serial scheduler, never by concurrent workers."""
    if not steps or attempts + len(steps) > budget:
        raise ValueError("Search budget exceeded")
    seen = set(attempted)
    jobs = []
    for offset, step in enumerate(steps, 1):
        query = step.query.strip()
        key = search_key(step.tool, query)
        if not query or len(query) > 4000 or key in seen:
            raise ValueError("Invalid or repeated scheduled search")
        seen.add(key)
        jobs.append(SearchJob(job_id=attempts + offset, goal=step.goal,
                              query=query, tool=step.tool))
    return jobs
