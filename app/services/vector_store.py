from threading import Lock
from qdrant_client import QdrantClient, models
from app.config import settings


class VectorStore:
    def __init__(self):
        settings.qdrant_path.mkdir(parents=True, exist_ok=True)
        self.client = QdrantClient(
            path=str(settings.qdrant_path), force_disable_check_same_thread=True
        )
        self.collection = settings.qdrant_collection
        self.lock = Lock()

    def exists(self) -> bool:
        return self.client.collection_exists(self.collection)

    def create_collection(self, dimension: int):
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config={"dense": models.VectorParams(
                size=dimension, distance=models.Distance.COSINE
            )},
            sparse_vectors_config={"sparse": models.SparseVectorParams(
                modifier=models.Modifier.IDF
            )},
        )

    def delete_collection(self):
        self.client.delete_collection(collection_name=self.collection)

    def count(self) -> int:
        with self.lock:
            return self.client.count(collection_name=self.collection, exact=True).count

    def delete_document(self, document_id: str):
        with self.lock:
            self.client.delete(
                collection_name=self.collection,
                points_selector=models.FilterSelector(filter=models.Filter(
                    must=[models.FieldCondition(key="document_id",
                                                 match=models.MatchValue(value=document_id))]
                )),
                wait=True,
            )

    def upsert(self, points: list[models.PointStruct]):
        with self.lock:
            self.client.upsert(collection_name=self.collection, points=points, wait=True)

    def search(self, vector: list[float], limit: int,
               query_filter: models.Filter | None = None):
        with self.lock:
            return self.client.query_points(
                collection_name=self.collection, query=vector, using="dense",
                query_filter=query_filter, limit=limit,
                with_payload=True, with_vectors=False,
            ).points

    def keyword_search(self, sparse_vector: models.SparseVector, limit: int,
                       query_filter: models.Filter | None = None):
        if not sparse_vector.indices:
            return []
        with self.lock:
            return self.client.query_points(
                collection_name=self.collection, query=sparse_vector, using="sparse",
                query_filter=query_filter, limit=limit,
                with_payload=True, with_vectors=False,
            ).points

    def hybrid_search(self, dense_vector: list[float], sparse_vector: models.SparseVector,
                      query_filter: models.Filter | None = None):
        if not sparse_vector.indices:
            return self.search(dense_vector, settings.hybrid_top_k, query_filter)
        with self.lock:
            return self.client.query_points(
                collection_name=self.collection,
                prefetch=[
                    models.Prefetch(query=dense_vector, using="dense",
                                    filter=query_filter, limit=settings.dense_top_k),
                    models.Prefetch(query=sparse_vector, using="sparse",
                                    filter=query_filter, limit=settings.sparse_top_k),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                query_filter=query_filter,
                limit=settings.hybrid_top_k,
                with_payload=True, with_vectors=False,
            ).points

    def close(self):
        self.client.close()
