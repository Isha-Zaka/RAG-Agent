from threading import Lock
from fastembed import TextEmbedding, SparseTextEmbedding
from qdrant_client.models import SparseVector
from app.config import settings


class EmbeddingService:
    def __init__(self):
        self.dense_model = TextEmbedding(model_name=settings.embedding_model)
        self.sparse_model = SparseTextEmbedding(model_name=settings.sparse_model)
        self.lock = Lock()
        self.dimension = len(self.embed_query("dimension check"))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        with self.lock:
            return [v.tolist() for v in self.dense_model.passage_embed(texts)]

    def embed_query(self, query: str) -> list[float]:
        with self.lock:
            return next(iter(self.dense_model.query_embed(query))).tolist()

    def embed_sparse_documents(self, texts: list[str]) -> list[SparseVector]:
        with self.lock:
            return [SparseVector(indices=v.indices.tolist(), values=v.values.tolist())
                    for v in self.sparse_model.embed(texts)]

    def embed_sparse_query(self, query: str) -> SparseVector:
        with self.lock:
            vector = next(iter(self.sparse_model.query_embed(query)))
            return SparseVector(indices=vector.indices.tolist(), values=vector.values.tolist())
