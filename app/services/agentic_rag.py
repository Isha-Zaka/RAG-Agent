from app.agent.graph import build_agent_graph
from app.config import settings
from app.schemas import ChatResponse, SearchFilters, RetrievalDiagnostics
from app.services.rag import RAGService


class AgenticRAGService:
    def __init__(self, retriever, model):
        self.max_attempts = settings.max_retrieval_attempts
        generator = RAGService(retriever, model)
        self.graph = build_agent_graph(
            retriever, model, generator,
            max_attempts=self.max_attempts,
            max_chunks=settings.agent_max_evidence_chunks,
            max_chars=settings.agent_max_evidence_chars,
        )

    def answer(self, question: str, filters: SearchFilters | None = None) -> ChatResponse:
        state = self.graph.invoke({
            "question": question,
            "filters": filters,
            "messages": [],
            "search_query": "",
            "attempted_queries": [],
            "attempts": 0,
            "candidates": [],
            "evidence": [],
            "sufficient": False,
            "missing_information": "",
            "stop_reason": "",
            "response": None,
        }, config={"recursion_limit": 4 * self.max_attempts + 5})
        response = state["response"]
        if response is None:
            raise RuntimeError("Agent finished without a response")
        return response.model_copy(update={"retrieval": RetrievalDiagnostics(
            attempts=state["attempts"], stop_reason=state["stop_reason"]
        )})
