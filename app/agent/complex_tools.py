"""Read-only retrieval tool registry controlled by application code."""
from app.agent.planning import SearchTool
from app.schemas import RetrievedChunk, AuthorizedSearch


def make_retrieval_tools(retriever):
    def hybrid(query: str, filters: AuthorizedSearch | None) -> list[RetrievedChunk]:
        return retriever.retrieve(query=query, filters=filters)

    def keyword(query: str, filters: AuthorizedSearch | None) -> list[RetrievedChunk]:
        return retriever.retrieve_keyword(query=query, filters=filters)

    tools = {"hybrid": hybrid, "keyword": keyword}

    def execute(name: SearchTool, query: str, filters: AuthorizedSearch | None):
        if name not in tools:
            raise ValueError("Unknown retrieval tool")
        if not query.strip() or len(query) > 4000:
            raise ValueError("Invalid search query")
        return tools[name](query, filters)

    return execute
