import logging
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5
from qdrant_client.models import PointStruct
from app.ingestion.loaders import load_documents
from app.ingestion.chunking import chunk_documents
from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)


class IndexingService:
    def __init__(self, embeddings: EmbeddingService, vector_store: VectorStore):
        self.embeddings = embeddings
        self.vector_store = vector_store

    def ingest(self, directory: Path, replace: bool = False) -> int:
        if self.vector_store.exists() and not replace:
            raise ValueError("Collection already exists. Use --replace for a full rebuild.")
        chunks = chunk_documents(load_documents(directory))
        if not chunks:
            raise ValueError("No extractable document content found.")
        if self.vector_store.exists():
            self.vector_store.delete_collection()
        self.vector_store.create_collection(dimension=self.embeddings.dimension)
        try:
            for start in range(0, len(chunks), 64):
                batch = chunks[start:start + 64]
                texts = [chunk.page_content for chunk in batch]
                dense_vectors = self.embeddings.embed_documents(texts)
                sparse_vectors = self.embeddings.embed_sparse_documents(texts)
                points = []
                for chunk, dense, sparse in zip(batch, dense_vectors, sparse_vectors, strict=True):
                    metadata = chunk.metadata
                    identity = f"{metadata['source']}:{metadata.get('page', 0)}:{metadata['chunk_index']}"
                    vectors = {"dense": dense}
                    if sparse.indices:
                        vectors["sparse"] = sparse
                    points.append(PointStruct(
                        id=str(uuid5(NAMESPACE_URL, identity)),
                        vector=vectors,
                        payload={**metadata, "text": chunk.page_content},
                    ))
                self.vector_store.upsert(points)
                logger.info("Indexed %s/%s chunks", start + len(batch), len(chunks))
        except Exception:
            try:
                self.vector_store.delete_collection()
            except Exception:
                logger.exception("Could not remove incomplete collection")
            raise
        return len(chunks)
