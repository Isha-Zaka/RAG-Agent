"""Read-only source adapters. Each scan must finish or raise."""
from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path, PurePosixPath
import stat
from typing import Protocol

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


@dataclass(frozen=True)
class SourceRef:
    key: str
    uri: str
    size: int
    modified_at: str
    token: tuple


class Source(Protocol):
    identity: str
    def scan(self) -> dict[str, SourceRef]: ...
    def read(self, ref: SourceRef) -> bytes: ...


def supported(key: str) -> bool:
    return PurePosixPath(key).suffix.lower() in SUPPORTED_EXTENSIONS


def _stat_token(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


class LocalDirectorySource:
    def __init__(self, root: Path, max_bytes: int):
        self.root = root.resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("Source must be a directory")
        self.identity = self.root.as_uri()
        self.max_bytes = max_bytes

    def scan(self) -> dict[str, SourceRef]:
        def raise_error(exc):
            raise exc

        refs = {}
        for root, directories, files in os.walk(self.root, onerror=raise_error, followlinks=False):
            for name in directories:
                if (Path(root) / name).is_symlink():
                    raise ValueError("Symlinked source directories are not supported")
            for name in files:
                path = Path(root) / name
                key = path.relative_to(self.root).as_posix()
                if not supported(key):
                    continue
                info = path.lstat()
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError(f"Source is not a regular file: {key}")
                if info.st_size > self.max_bytes:
                    raise ValueError(f"Document exceeds size limit: {key}")
                refs[key] = SourceRef(
                    key, path.as_uri(), info.st_size,
                    datetime.fromtimestamp(info.st_mtime, timezone.utc).isoformat(),
                    _stat_token(info),
                )
        return refs

    def read(self, ref: SourceRef) -> bytes:
        path = self.root / ref.key
        # The source directory is trusted; reject a replaced file or changed stat.
        if _stat_token(path.lstat()) != ref.token:
            raise RuntimeError(f"Source changed during sync: {ref.key}")
        with path.open("rb") as handle:
            if _stat_token(os.fstat(handle.fileno())) != ref.token:
                raise RuntimeError(f"Source changed during sync: {ref.key}")
            data = handle.read(self.max_bytes + 1)
            if (_stat_token(os.fstat(handle.fileno())) != ref.token
                    or len(data) != ref.size or len(data) > self.max_bytes):
                raise RuntimeError(f"Source changed during sync: {ref.key}")
        return data


class S3Source:
    """General-purpose S3 bucket, exact bucket and prefix, no write access."""
    def __init__(self, client, bucket: str, prefix: str, max_bytes: int):
        if not bucket or "/" in bucket or (prefix and not prefix.endswith("/")):
            raise ValueError("Supply a bucket name and an empty or slash-terminated prefix")
        self.client, self.bucket, self.prefix = client, bucket, prefix
        self.identity = f"s3://{bucket}/{prefix}"
        self.max_bytes = max_bytes

    def scan(self) -> dict[str, SourceRef]:
        refs = {}
        pager = self.client.get_paginator("list_objects_v2")
        for page in pager.paginate(Bucket=self.bucket, Prefix=self.prefix):
            for item in page.get("Contents", []):
                full_key = item["Key"]
                if not full_key.startswith(self.prefix):
                    raise RuntimeError("Unexpected object outside configured prefix")
                key = full_key[len(self.prefix):]
                if not supported(key):
                    continue
                size = item["Size"]
                if size > self.max_bytes:
                    raise ValueError(f"Document exceeds size limit: {key}")
                if key in refs:
                    raise RuntimeError("Duplicate source key during listing")
                refs[key] = SourceRef(
                    key, f"s3://{self.bucket}/{full_key}", size,
                    item["LastModified"].isoformat(),
                    (item["ETag"],),
                )
        return refs

    def read(self, ref: SourceRef) -> bytes:
        result = self.client.get_object(
            Bucket=self.bucket, Key=self.prefix + ref.key, IfMatch=ref.token[0]
        )
        body = result["Body"]
        try:
            if (result["ContentLength"] != ref.size
                    or result["ETag"] != ref.token[0]
                    or result["LastModified"].isoformat() != ref.modified_at):
                raise RuntimeError(f"Source changed during sync: {ref.key}")
            data = body.read(self.max_bytes + 1)
            if len(data) != ref.size or len(data) > self.max_bytes:
                raise RuntimeError(f"Incomplete or oversized S3 read: {ref.key}")
            return data
        finally:
            body.close()
