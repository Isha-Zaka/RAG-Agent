from app.config import settings
from app.schemas import RetrievedChunk, SearchFilters
from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStore
from app.retrieval.reranker import RerankingService
from app.retrieval.filters import build_search_filter
from app.retrieval.context_selector import select_context


class KnowledgeRetriever:
    def __init__(self, embeddings: EmbeddingService, vector_store: VectorStore,
                 reranker: RerankingService | None = None):
        self.embeddings = embeddings
        self.vector_store = vector_store
        self.reranker = reranker

    def retrieve(self, query: str, top_k: int | None = None,
                 filters: SearchFilters | None = None) -> list[RetrievedChunk]:
        limit = settings.top_k if top_k is None else top_k
        if not 0 < limit <= settings.hybrid_top_k:
            raise ValueError("top_k must be positive and no greater than hybrid_top_k")
        if not query.strip():
            raise ValueError("Query cannot be empty")
        query_filter = build_search_filter(filters)
        dense_vector = self.embeddings.embed_query(query)
        sparse_vector = self.embeddings.embed_sparse_query(query)
        results = self.vector_store.hybrid_search(
            dense_vector=dense_vector, sparse_vector=sparse_vector,
            query_filter=query_filter,
        )
        score_type = "rrf" if sparse_vector.indices else "cosine"
        chunks = []
        for result in results:
            payload = result.payload or {}
            chunks.append(RetrievedChunk(
                chunk_id=str(result.id), text=payload["text"],
                source=payload["source"], page=payload.get("page"),
                document_id=payload.get("document_id"),
                content_version=payload.get("content_version"),
                source_modified_at=payload.get("source_modified_at"),
                score=result.score, score_type=score_type,
            ))
        if self.reranker is not None:
            chunks = self.reranker.rerank(query, chunks)
        return select_context(chunks, limit, settings.max_context_chars)

    def retrieve_keyword(self, query: str,
                         filters: SearchFilters | None = None) -> list[RetrievedChunk]:
        """BM25-only retrieval for policy identifiers and lexical matching."""
        if not query.strip():
            raise ValueError("Query cannot be empty")
        sparse_vector = self.embeddings.embed_sparse_query(query)
        results = self.vector_store.keyword_search(
            sparse_vector, settings.sparse_top_k, build_search_filter(filters)
        )
        chunks = []
        for result in results:
            payload = result.payload or {}
            chunks.append(RetrievedChunk(
                chunk_id=str(result.id), text=payload["text"],
                source=payload["source"], page=payload.get("page"),
                document_id=payload.get("document_id"),
                content_version=payload.get("content_version"),
                source_modified_at=payload.get("source_modified_at"),
                score=result.score, score_type="bm25",
            ))
        # Retain lexical ordering; hybrid search remains cross-encoder reranked.
        return select_context(chunks, settings.top_k, settings.max_context_chars)
