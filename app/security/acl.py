"""Explicit, admin-managed document ACLs. No rules originate in document text."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from app.security.identity import normalize_groups


def reject_duplicates(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("Duplicate ACL key")
        result[key] = value
    return result


@dataclass(frozen=True)
class ACLPolicy:
    rules: Mapping[str, tuple[str, ...]]

    @classmethod
    def from_mapping(cls, rules):
        if not isinstance(rules, dict):
            raise ValueError("ACL must be an object mapping source keys to groups")
        normalized = {}
        for key, groups in rules.items():
            if not isinstance(key, str) or not key.strip() or len(key) > 2048:
                raise ValueError("Invalid source key")
            normalized[key] = normalize_groups(groups, allow_empty=True)
        return cls(MappingProxyType(normalized))

    @classmethod
    def load(cls, path: Path):
        return cls.from_mapping(json.loads(path.read_text(encoding="utf-8"),
                                           object_pairs_hook=reject_duplicates))

    @property
    def digest(self):
        return hashlib.sha256(json.dumps(dict(self.rules), sort_keys=True,
                                         ensure_ascii=False).encode()).hexdigest()

    def groups_for(self, key: str):
        if key not in self.rules:
            raise ValueError("Document has no explicit ACL")
        return self.rules[key]


def validate_acl_snapshot(manifest, policy: ACLPolicy):
    if manifest.acl_digest != policy.digest:
        raise RuntimeError("ACL changed; stop service and synchronize")
    for key, record in manifest.records.items():
        if record.allowed_groups != policy.groups_for(key):
            raise RuntimeError("Manifest ACL mismatch")


def validate_result(payload: dict, scope, manifest):
    """Defense in depth: a returned point must agree with authoritative registry."""
    from app.schemas import AuthorizedSearch
    if not isinstance(scope, AuthorizedSearch):
        raise RuntimeError("Missing authorization scope")
    source = payload.get("source")
    if not isinstance(source, str):
        raise RuntimeError("Unauthorized or inconsistent retrieval result")
    record = manifest.records.get(source)
    if (record is None or not isinstance(payload.get("allowed_groups"), list)
            or tuple(sorted(payload["allowed_groups"])) != record.allowed_groups
            or not set(scope.groups).intersection(record.allowed_groups)
            or payload.get("document_id") != record.document_id
            or payload.get("content_version") != record.content_version
            or (scope.filters and scope.filters.source and source != scope.filters.source)
            or (scope.filters and scope.filters.file_type
                and scope.filters.file_type != payload.get("file_type"))):
        raise RuntimeError("Unauthorized or inconsistent retrieval result")
