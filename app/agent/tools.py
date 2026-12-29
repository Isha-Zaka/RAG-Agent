from typing import Annotated
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from app.schemas import AuthorizedSearch


def make_search_tool(retriever):
    @tool(response_format="content_and_artifact")
    def search_enterprise_knowledge(
        query: str,
        filters: Annotated[AuthorizedSearch | None, InjectedState("filters")],
    ) -> tuple[str, list[dict]]:
        """Search enterprise documents for evidence using a focused query."""
        if not query.strip() or len(query) > 4000:
            raise ValueError("Invalid search query")
        chunks = retriever.retrieve(query=query, filters=filters)
        # Artifacts carry trusted application-side metadata; the model cannot
        # create or modify these chunks through its tool arguments.
        return (
            f"Retrieved {len(chunks)} evidence chunks.",
            [chunk.model_dump() for chunk in chunks],
        )

    return search_enterprise_knowledge
