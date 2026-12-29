from app.schemas import SearchFilters, RetrievedChunk, AuthorizedSearch
from app.security.acl import ACLPolicy
from app.retrieval.filters import build_search_filter
from app.retrieval.reranker import RerankingService
from app.config import settings
from app.services.vector_store import VectorStore
from qdrant_client import models


def test_metadata_filter():
    result = build_search_filter(AuthorizedSearch(groups=("employee",), filters=SearchFilters(source="security.pdf", file_type="pdf")))
    assert [condition.key for condition in result.must] == ["allowed_groups", "source", "file_type"]
    assert result.must[0].match.any == ["employee"]
    try:
        build_search_filter(None)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Missing authorization scope must fail closed")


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
                               payload={"source": "restricted.pdf", "text": "Restricted document.", "allowed_groups": ["hr"]}),
            models.PointStruct(id=2, vector={"dense": [0.8, 0.2], "sparse": models.SparseVector(indices=[10], values=[0.5])},
                               payload={"source": "allowed.pdf", "text": "Allowed document.", "allowed_groups": ["employee"]}),
        ])
        results = store.hybrid_search([1.0, 0.0], models.SparseVector(indices=[10], values=[1.0]),
                                      build_search_filter(AuthorizedSearch(groups=("employee",))))
        assert [result.id for result in results] == [2]
        dense_only = store.hybrid_search([1.0, 0.0], models.SparseVector(indices=[], values=[]),
                                         build_search_filter(AuthorizedSearch(groups=("employee",))))
        assert [result.id for result in dense_only] == [2]
        keyword_only = store.keyword_search(
            models.SparseVector(indices=[10], values=[1.0]), 10,
            build_search_filter(AuthorizedSearch(groups=("employee",)))
        )
        assert [result.id for result in keyword_only] == [2]
        assert store.keyword_search(models.SparseVector(indices=[], values=[]), 10) == []
        denied = store.hybrid_search([1.0, 0.0], models.SparseVector(indices=[10], values=[1.0]),
                                     build_search_filter(AuthorizedSearch(groups=("employee",), filters=SearchFilters(source="restricted.pdf"))))
        assert denied == []
    finally:
        store.close()


def test_sync_replaces_qdrant_points(tmp_path, monkeypatch):
    from app.ingestion.indexer import DocumentIndexer
    from app.sync.sources import LocalDirectorySource
    from app.sync.manifest import ManifestStore, document_id
    from app.sync.service import SyncService, require_ready

    class FakeEmbeddings:
        dimension = 2
        def embed_query(self, query):
            return [1.0, 0.0]
        def embed_sparse_query(self, query):
            return models.SparseVector(indices=[10], values=[1.0])
        def embed_documents(self, texts):
            return [[1.0, 0.0] for _ in texts]
        def embed_sparse_documents(self, texts):
            return [models.SparseVector(indices=[10], values=[1.0]) for _ in texts]

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "policy.md").write_text("Old policy statement. " * 100)
    (docs / "other.md").write_text("Other policy.")
    monkeypatch.setattr(settings, "qdrant_path", tmp_path / "qdrant")
    monkeypatch.setattr(settings, "qdrant_collection", "test_sync")
    source = LocalDirectorySource(docs, 100_000)
    manifest = ManifestStore(tmp_path / "manifest.json")
    store = VectorStore()
    try:
        index = DocumentIndexer(FakeEmbeddings(), store)
        policy = ACLPolicy.from_mapping({"policy.md": ["employee"], "other.md": ["hr"]})
        sync = SyncService(source, index, manifest, "test", lambda: policy)
        sync.run()
        old_version = manifest.load().records["policy.md"].content_version
        (docs / "policy.md").write_text("Current policy statement.")
        sync.run()
        rows, _ = store.client.scroll(store.collection, limit=100, with_payload=True)
        doc_points = [row for row in rows if row.payload["document_id"] ==
                      document_id(source.identity, "policy.md")]
        assert len(doc_points) == 1
        assert doc_points[0].payload["content_version"] != old_version
        assert doc_points[0].payload["text"] == "Current policy statement."
        policy = ACLPolicy.from_mapping({"policy.md": ["hr"], "other.md": ["hr"]})
        assert sync.run().acl_changed == 1
        assert store.hybrid_search([1.0, 0.0], models.SparseVector(indices=[10], values=[1.0]),
                                   build_search_filter(AuthorizedSearch(groups=("employee",)))) == []
        from app.retrieval.retriever import KnowledgeRetriever
        retriever = KnowledgeRetriever(FakeEmbeddings(), store, manifest=manifest.load())
        employee_scope = AuthorizedSearch(groups=("employee",))
        hr_scope = AuthorizedSearch(groups=("hr",))
        assert retriever.retrieve("policy", filters=employee_scope) == []
        assert retriever.retrieve_keyword("policy", filters=employee_scope) == []
        assert {c.source for c in retriever.retrieve("policy", filters=hr_scope)} == {"policy.md", "other.md"}
        assert {c.source for c in retriever.retrieve_keyword("policy", filters=hr_scope)} == {"policy.md", "other.md"}
        (docs / "other.md").unlink()
        sync.run(delete_missing=True)
        assert store.count() == 1
        require_ready(manifest.load(), store, "test", policy)
    finally:
        store.close()
