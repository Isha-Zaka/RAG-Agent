from langchain_google_genai import ChatGoogleGenerativeAI
from app.config import settings
from app.security.guardrails import GuardedModel
from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStore
from app.services.agentic_rag import AgenticRAGService
from app.services.conversational_rag import ConversationalRAGService
from app.memory.llm import ConversationLLM
from app.memory.store import ConversationStore
from app.retrieval.retriever import KnowledgeRetriever
from app.retrieval.reranker import RerankingService


def create_rag_service(vector_store: VectorStore, manifest) -> ConversationalRAGService:
    if not settings.google_api_key:
        raise RuntimeError("GOOGLE_API_KEY is not configured.")
    embeddings = EmbeddingService()
    reranker = RerankingService() if settings.enable_reranking else None
    retriever = KnowledgeRetriever(embeddings, vector_store, reranker, manifest=manifest)
    model = ChatGoogleGenerativeAI(
        model=settings.llm_model,
        google_api_key=settings.google_api_key,
        vertexai=False,
        temperature=0,
        max_retries=2,
        timeout=30,
    )
    model = GuardedModel(model)
    rag = AgenticRAGService(retriever, model)
    store = ConversationStore(
        ttl_seconds=settings.conversation_ttl_seconds,
        max_threads=settings.conversation_max_threads,
    )
    return ConversationalRAGService(
        rag, ConversationLLM(model), store,
        max_turns=settings.conversation_max_turns,
        history_chars=settings.conversation_history_chars,
        summary_chars=settings.conversation_summary_chars,
        answer_chars=settings.conversation_answer_chars,
    )
