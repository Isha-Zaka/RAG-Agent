from langchain_google_genai import ChatGoogleGenerativeAI
from app.config import settings
from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStore
from app.services.agentic_rag import AgenticRAGService
from app.retrieval.retriever import KnowledgeRetriever
from app.retrieval.reranker import RerankingService


def create_rag_service(vector_store: VectorStore) -> AgenticRAGService:
    if not settings.google_api_key:
        raise RuntimeError("GOOGLE_API_KEY is not configured.")
    embeddings = EmbeddingService()
    reranker = RerankingService() if settings.enable_reranking else None
    retriever = KnowledgeRetriever(embeddings, vector_store, reranker)
    model = ChatGoogleGenerativeAI(
        model=settings.llm_model,
        google_api_key=settings.google_api_key,
        vertexai=False,
        temperature=0,
        max_retries=2,
        timeout=30,
    )
    return AgenticRAGService(retriever, model)
