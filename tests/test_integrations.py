from app.schemas import SearchFilters, RetrievedChunk
from app.retrieval.filters import build_search_filter
from app.retrieval.reranker import RerankingService
from app.config import settings
from app.services.vector_store import VectorStore
from qdrant_client import models


def test_metadata_filter():
    result = build_search_filter(SearchFilters(source="security.pdf", file_type="pdf"))
    assert [condition.key for condition in result.must] == ["source", "file_type"]
    assert build_search_filter(None) is None


def test_reranking_order(monkeypatch):
    class FakeCrossEncoder:
        def rerank(self, query, texts):
            return [1.0, 9.0, 4.0]
    monkeypatch.setattr("app.retrieval.reranker.TextCrossEncoder", lambda **kwargs: FakeCrossEncoder())
    chunks = [RetrievedChunk(chunk_id=str(i), text=f"Passage {i}", source="test.pdf", score=0.5)
              for i in range(1, 4)]
    ranked = RerankingService().rerank("Example query", chunks)
    assert [chunk.chunk_id for chunk in ranked] == ["2", "3", "1"]


def test_hybrid_search_respects_filters(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "qdrant_path", tmp_path)
    monkeypatch.setattr(settings, "qdrant_collection", "test_hybrid")
    store = VectorStore()
    try:
        store.create_collection(dimension=2)
        store.upsert([
            models.PointStruct(id=1, vector={"dense": [1.0, 0.0], "sparse": models.SparseVector(indices=[10], values=[1.0])},
                               payload={"source": "restricted.pdf", "text": "Restricted document."}),
            models.PointStruct(id=2, vector={"dense": [0.8, 0.2], "sparse": models.SparseVector(indices=[10], values=[0.5])},
                               payload={"source": "allowed.pdf", "text": "Allowed document."}),
        ])
        results = store.hybrid_search([1.0, 0.0], models.SparseVector(indices=[10], values=[1.0]),
                                      build_search_filter(SearchFilters(source="allowed.pdf")))
        assert [result.id for result in results] == [2]
        dense_only = store.hybrid_search([1.0, 0.0], models.SparseVector(indices=[], values=[]),
                                         build_search_filter(SearchFilters(source="allowed.pdf")))
        assert [result.id for result in dense_only] == [2]
        keyword_only = store.keyword_search(
            models.SparseVector(indices=[10], values=[1.0]), 10,
            build_search_filter(SearchFilters(source="allowed.pdf"))
        )
        assert [result.id for result in keyword_only] == [2]
        assert store.keyword_search(models.SparseVector(indices=[], values=[]), 10) == []
    finally:
        store.close()
