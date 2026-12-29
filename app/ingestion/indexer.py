"""Qdrant adapter for the offline incremental synchronization service."""
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from qdrant_client.models import PointStruct

from app.ingestion.loaders import load_pdf, load_docx, load_text
from app.ingestion.chunking import chunk_documents
from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStore
from app.sync.manifest import chunk_id
from app.sync.sources import SourceRef, supported
from app.security.guardrails import check_sensitive


def parse_content(ref: SourceRef, data: bytes):
    # The source can be S3; write only to a temporary filename we control.
    suffix = PurePosixPath(ref.key).suffix.lower()
    if not supported(ref.key):
        raise ValueError("Unsupported document type")
    with TemporaryDirectory() as temp:
        path = Path(temp) / ("document" + suffix)
        path.write_bytes(data)
        loader = {".pdf": load_pdf, ".docx": load_docx}.get(suffix, load_text)
        docs = loader(path, ref.key)
    return [doc for doc in docs if doc.page_content.strip()]


class DocumentIndexer:
    def __init__(self, embeddings: EmbeddingService, vector_store: VectorStore):
        self.embeddings = embeddings
        self.vector_store = vector_store

    def exists(self):
        return self.vector_store.exists()

    def initialize(self):
        self.vector_store.create_collection(self.embeddings.dimension)

    def count(self):
        return self.vector_store.count()

    def delete(self, doc_id: str):
        self.vector_store.delete_document(doc_id)

    def replace(self, ref: SourceRef, data: bytes, doc_id: str, version: str,
                indexed_at: str, allowed_groups: tuple[str, ...]) -> int:
        documents = parse_content(ref, data)
        check_sensitive(ref.key)
        # Check extracted text before splitting and writing vectors. This is
        # intentionally limited pattern-based screening, not a complete DLP system.
        for document in documents:
            check_sensitive(document.page_content)
        chunks = chunk_documents(documents)
        if not chunks:
            raise ValueError(f"No extractable document content: {ref.key}")
        # Local Qdrant is exclusively opened by the sync process. The durable
        # pending marker has already been committed. Remove ALL old/partial
        # chunks of just this document, then index the current revision.
        self.delete(doc_id)
        for start in range(0, len(chunks), 64):
            batch = chunks[start:start + 64]
            texts = [chunk.page_content for chunk in batch]
            dense = self.embeddings.embed_documents(texts)
            sparse = self.embeddings.embed_sparse_documents(texts)
            points = []
            for chunk, dv, sv in zip(batch, dense, sparse, strict=True):
                vectors = {"dense": dv}
                if sv.indices:
                    vectors["sparse"] = sv
                points.append(PointStruct(
                    id=chunk_id(doc_id, version, chunk.metadata["chunk_index"]),
                    vector=vectors,
                    payload={
                        **chunk.metadata, "text": chunk.page_content,
                        "document_id": doc_id, "content_version": version,
                        "source_uri": ref.uri, "source_modified_at": ref.modified_at,
                        "indexed_at": indexed_at, "allowed_groups": list(allowed_groups),
                    },
                ))
            self.vector_store.upsert(points)
        return len(chunks)
