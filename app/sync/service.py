"""Deterministic synchronization; no LLM in the ingestion lifecycle."""
from dataclasses import dataclass
from typing import Protocol

from app.sync.manifest import (
    DocumentRecord, Manifest, ManifestStore, content_version, document_id, utc_now,
)
from app.sync.sources import Source, SourceRef


class Index(Protocol):
    def exists(self) -> bool: ...
    def initialize(self) -> None: ...
    def count(self) -> int: ...
    def replace(self, ref: SourceRef, data: bytes, doc_id: str, version: str,
                indexed_at: str) -> int: ...
    def delete(self, doc_id: str) -> None: ...


@dataclass
class SyncResult:
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    deleted: int = 0
    recovered: int = 0
    indexed_chunks: int = 0
    total_chunks: int = 0


def require_ready(manifest: Manifest | None, index, pipeline: str) -> Manifest:
    if manifest is None or not index.exists():
        raise RuntimeError("Knowledge index not initialized; run scripts.sync first")
    if manifest.pipeline != pipeline:
        raise RuntimeError("Indexing configuration changed; build a new collection")
    if manifest.dirty or manifest.pending is not None:
        raise RuntimeError("Knowledge sync incomplete; rerun scripts.sync before serving")
    if index.count() != manifest.expected_chunks:
        raise RuntimeError("Index count differs from manifest; investigate or build a new collection")
    return manifest


class SyncService:
    def __init__(self, source: Source, index: Index, store: ManifestStore, pipeline: str):
        self.source, self.index, self.store, self.pipeline = source, index, store, pipeline

    def run(self, *, delete_missing=False, allow_empty=False) -> SyncResult:
        manifest = self.store.load()
        if manifest is None:
            if self.index.exists():
                raise RuntimeError("Existing collection has no manifest. Use a new collection.")
            manifest = Manifest(origin=self.source.identity, pipeline=self.pipeline)
            self.store.save(manifest)
        if manifest.origin != self.source.identity or manifest.pipeline != self.pipeline:
            raise RuntimeError("Source or indexing configuration changed. Use a new collection.")
        if not self.index.exists():
            if manifest.records or manifest.pending is not None or manifest.last_successful_sync:
                raise RuntimeError("Manifest exists but collection is missing. Restore or rebuild.")
            self.index.initialize()
        # A pending operation may have partially changed exactly one document.
        if manifest.pending is None and self.index.count() != manifest.expected_chunks:
            raise RuntimeError("Index count differs from manifest; investigate or rebuild.")
        manifest.dirty = True
        self.store.save(manifest)
        refs = self.source.scan()  # complete enumeration or exception
        known = set(manifest.records)
        if manifest.pending is not None:
            known.add(manifest.pending)
        missing = known - refs.keys()
        if not refs and not (delete_missing and allow_empty):
            raise RuntimeError("Empty source refused; verify it or pass --delete-missing --allow-empty")
        if missing and not delete_missing:
            raise RuntimeError(f"{len(missing)} indexed document(s) missing; inspect source and pass --delete-missing")
        result = SyncResult()
        pending = manifest.pending
        # Never overwrite a journal entry for a different document until recovery.
        if pending is not None and pending not in refs:
            if self.source.scan() != refs:
                raise RuntimeError("Source changed during sync; retry")
            self._delete(manifest, pending)
            result.deleted += 1
            result.recovered += 1
        keys = sorted(refs)
        if pending is not None and pending in refs:
            keys.remove(pending)
            keys.insert(0, pending)
        for key in keys:
            ref = refs[key]
            data = self.source.read(ref)
            version = content_version(data)
            previous = manifest.records.get(key)
            recovering = manifest.pending == key
            if previous and previous.content_version == version and not recovering:
                result.unchanged += 1
                continue
            doc_id = document_id(manifest.origin, key)
            indexed_at = utc_now()
            manifest.pending = key
            self.store.save(manifest)  # durable BEFORE any vector mutation
            count = self.index.replace(ref, data, doc_id, version, indexed_at)
            if count <= 0:
                raise RuntimeError(f"No indexable content: {key}")
            manifest.records[key] = DocumentRecord(
                document_id=doc_id, content_version=version,
                source_uri=ref.uri, source_modified_at=ref.modified_at,
                indexed_at=indexed_at, chunk_count=count,
            )
            manifest.pending = None
            self.store.save(manifest)
            result.indexed_chunks += count
            if recovering:
                result.recovered += 1
            if previous:
                result.updated += 1
            else:
                result.added += 1
        # Detect ordinary concurrent source changes, including missing keys
        # appearing again, before removing obsolete documents.
        if self.source.scan() != refs:
            raise RuntimeError("Source changed during sync; retry with a stable source")
        for key in sorted(set(manifest.records) - refs.keys()):
            self._delete(manifest, key)
            result.deleted += 1
        if self.index.count() != manifest.expected_chunks:
            raise RuntimeError("Chunk count mismatch after sync")
        manifest.dirty = False
        manifest.last_successful_sync = utc_now()
        self.store.save(manifest)
        result.total_chunks = manifest.expected_chunks
        return result

    def _delete(self, manifest: Manifest, key: str):
        manifest.pending = key
        self.store.save(manifest)
        self.index.delete(document_id(manifest.origin, key))
        manifest.records.pop(key, None)
        manifest.pending = None
        self.store.save(manifest)
