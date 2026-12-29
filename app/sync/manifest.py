"""Atomic local manifest and a write-ahead dirty/pending marker."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from uuid import NAMESPACE_URL, uuid5

from pydantic import BaseModel, Field, field_validator
from app.security.identity import normalize_groups


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def document_id(origin: str, key: str) -> str:
    return str(uuid5(NAMESPACE_URL, json.dumps([origin, key], ensure_ascii=False)))


def content_version(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def chunk_id(doc_id: str, version: str, index: int) -> str:
    return str(uuid5(NAMESPACE_URL, f"{doc_id}:{version}:{index}"))


class DocumentRecord(BaseModel):
    document_id: str
    content_version: str
    source_uri: str
    source_modified_at: str
    indexed_at: str
    chunk_count: int = Field(gt=0)
    allowed_groups: tuple[str, ...]

    @field_validator("allowed_groups", mode="before")
    @classmethod
    def valid_groups(cls, value):
        return normalize_groups(value, allow_empty=True)


class Manifest(BaseModel):
    format_version: int = 2
    origin: str
    pipeline: str
    acl_digest: str | None = None
    dirty: bool = True
    pending: str | None = None
    records: dict[str, DocumentRecord] = Field(default_factory=dict)
    last_successful_sync: str | None = None

    @property
    def expected_chunks(self):
        return sum(record.chunk_count for record in self.records.values())


class ManifestStore:
    def __init__(self, path: Path):
        self.path = path

    def load(self) -> Manifest | None:
        if not self.path.exists():
            return None
        manifest = Manifest.model_validate_json(self.path.read_text(encoding="utf-8"))
        if manifest.format_version != 2 or (manifest.pending is not None and not manifest.dirty):
            raise RuntimeError("Invalid or unsupported sync manifest")
        for key, record in manifest.records.items():
            if record.document_id != document_id(manifest.origin, key):
                raise RuntimeError("Invalid document identity in sync manifest")
        return manifest

    def save(self, manifest: Manifest):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=".sync-", suffix=".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(manifest.model_dump_json(indent=2))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(name, self.path)
            if os.name == "posix":
                dir_fd = os.open(self.path.parent, os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
        finally:
            if os.path.exists(name):
                os.unlink(name)
