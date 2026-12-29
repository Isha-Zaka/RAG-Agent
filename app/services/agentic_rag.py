from app.agent.complex_graph import build_complex_graph
from app.config import settings
from app.schemas import ChatResponse, AuthorizedSearch, RetrievalDiagnostics
from app.services.rag import RAGService


class AgenticRAGService:
    def __init__(self, retriever, model):
        self.max_searches = settings.max_total_searches
        self.max_parallel = settings.max_parallel_searches
        generator = RAGService(retriever, model)
        self.graph = build_complex_graph(
            retriever, model, generator,
            max_searches=self.max_searches,
            max_plan_steps=settings.max_plan_steps,
            max_chunks=settings.agent_max_evidence_chunks,
            max_chars=settings.agent_max_evidence_chars,
        )

    def answer(self, question: str, filters: AuthorizedSearch | None = None) -> ChatResponse:
        if not isinstance(filters, AuthorizedSearch):
            raise RuntimeError("Missing authorization scope")
        state = self.graph.invoke({
            "question": question, "filters": filters,
            "plan": None, "next_step": 0, "pending": [], "jobs": [],
            "attempts": 0, "attempted": [], "results": [], "candidates": [],
            "evidence": [], "sufficient": False, "missing_information": "",
            "blocked_hop": False, "stop_reason": "", "response": None,
        }, config={
            "recursion_limit": 6 * self.max_searches + 10,
            "max_concurrency": self.max_parallel,
        })
        response = state["response"]
        if response is None:
            raise RuntimeError("Agent finished without a response")
        return response.model_copy(update={"retrieval": RetrievalDiagnostics(
            attempts=state["attempts"], stop_reason=state["stop_reason"],
            strategy=state["plan"].strategy, blocked_hop=state["blocked_hop"],
        )})
