"""Fingerprint settings that affect stored chunks/vectors, not query behavior."""
import hashlib
import json
from importlib.metadata import version

from app.config import settings
from app.sync.manifest import ManifestStore


def pipeline_signature() -> str:
    config = {
        "pipeline_revision": 1,
        "embedding_model": settings.embedding_model,
        "sparse_model": settings.sparse_model,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "packages": {name: version(name) for name in (
            "fastembed", "pymupdf", "python-docx",
            "langchain-text-splitters", "langchain-core", "qdrant-client",
        )},
    }
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def manifest_store() -> ManifestStore:
    return ManifestStore(settings.qdrant_path / f"sync-{settings.qdrant_collection}.json")
