from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import contextmanager

from app.schemas import Claim, GroundedAnswer, RetrievedChunk
from app.services.answers import build_response
from app.sync.manifest import ManifestStore, document_id, content_version, chunk_id
from app.sync.service import SyncService, require_ready
from app.sync.sources import LocalDirectorySource, S3Source
from app.security.acl import ACLPolicy

POLICY = ACLPolicy.from_mapping({"a.md": ["employee"], "b.txt": ["claims"], "c.md": ["hr"]})

def load_policy():
    return POLICY


class FakeIndex:
    """One fake chunk per line; simulates partial replacement failure."""
    def __init__(self):
        self.created = False
        self.points = {}
        self.writes = []
        self.fail = False

    def exists(self):
        return self.created

    def initialize(self):
        self.created = True

    def count(self):
        return sum(len(points) for points in self.points.values())

    def delete(self, doc_id):
        self.points.pop(doc_id, None)

    def replace(self, ref, data, doc_id, version, indexed_at, allowed_groups):
        self.writes.append(ref.key)
        self.delete(doc_id)
        lines = data.decode().splitlines()
        self.points[doc_id] = {chunk_id(doc_id, version, i): line for i, line in enumerate(lines)}
        if self.fail:
            self.points[doc_id] = dict(list(self.points[doc_id].items())[:1])
            raise RuntimeError("interrupted write")
        return len(lines)


@contextmanager
def setup():
    with TemporaryDirectory() as directory:
        base = Path(directory)
        docs = base / "docs"
        docs.mkdir()
        (docs / "a.md").write_text("one\ntwo\n", encoding="utf-8")
        (docs / "b.txt").write_text("three\n", encoding="utf-8")
        source = LocalDirectorySource(docs, 10000)
        index = FakeIndex()
        store = ManifestStore(base / "manifest.json")
        yield docs, source, index, store, SyncService(source, index, store, "v1", load_policy)


def raises(fn, error=RuntimeError):
    try:
        fn()
    except error:
        return
    raise AssertionError("Expected exception")


def test_first_sync():
    with setup() as (_, source, index, store, service):
        result = service.run()
        manifest = require_ready(store.load(), index, "v1", POLICY)
        assert (result.added, result.indexed_chunks, result.total_chunks) == (2, 3, 3)
        assert manifest.records["a.md"].document_id == document_id(source.identity, "a.md")
        assert manifest.records["a.md"].content_version == content_version(b"one\ntwo\n")
        assert manifest.last_successful_sync


def test_unchanged_does_not_reembed():
    with setup() as (_, _, index, store, service):
        service.run()
        before = dict(store.load().records)
        index.writes.clear()
        result = service.run()
        assert result.unchanged == 2 and result.indexed_chunks == 0
        assert not index.writes and store.load().records == before


def test_changed_shorter_document_removes_old_chunks():
    with setup() as (docs, source, index, store, service):
        service.run()
        before = store.load()
        a_id = document_id(source.identity, "a.md")
        b_id = document_id(source.identity, "b.txt")
        untouched = dict(index.points[b_id])
        old_ids = set(index.points[a_id])
        (docs / "a.md").write_text("new\n", encoding="utf-8")
        index.writes.clear()
        result = service.run()
        after = store.load()
        assert (result.updated, result.unchanged, result.total_chunks) == (1, 1, 2)
        assert index.writes == ["a.md"] and index.points[b_id] == untouched
        assert not old_ids.intersection(index.points[a_id])
        assert before.records["a.md"].document_id == after.records["a.md"].document_id
        assert before.records["a.md"].content_version != after.records["a.md"].content_version


def test_new_document():
    with setup() as (docs, _, index, _, service):
        service.run()
        (docs / "c.md").write_text("four", encoding="utf-8")
        index.writes.clear()
        result = service.run()
        assert result.added == 1 and result.unchanged == 2 and index.writes == ["c.md"]


def test_missing_requires_explicit_deletion():
    with setup() as (docs, source, index, store, service):
        service.run()
        (docs / "a.md").unlink()
        raises(service.run)
        assert document_id(source.identity, "a.md") in index.points
        raises(lambda: require_ready(store.load(), index, "v1", POLICY))
        result = service.run(delete_missing=True)
        assert result.deleted == 1 and result.total_chunks == 1
        assert "a.md" not in store.load().records
        assert document_id(source.identity, "a.md") not in index.points


def test_empty_source_requires_second_flag():
    with setup() as (docs, _, index, store, service):
        service.run()
        for path in docs.iterdir():
            path.unlink()
        raises(lambda: service.run(delete_missing=True))
        assert index.count() == 3
        result = service.run(delete_missing=True, allow_empty=True)
        assert result.deleted == 2 and result.total_chunks == 0
        require_ready(store.load(), index, "v1", POLICY)


def test_failure_recovery_with_changed_source():
    with setup() as (docs, source, index, store, service):
        service.run()
        (docs / "a.md").write_text("new\nrevision\n", encoding="utf-8")
        index.fail = True
        raises(service.run)
        assert store.load().dirty and store.load().pending == "a.md"
        raises(lambda: require_ready(store.load(), index, "v1", POLICY))
        index.fail = False
        (docs / "a.md").write_text("latest\n", encoding="utf-8")
        result = service.run()
        assert result.recovered == 1 and result.total_chunks == 2
        assert list(index.points[document_id(source.identity, "a.md")].values()) == ["latest"]
        require_ready(store.load(), index, "v1", POLICY)


def test_recovery_even_if_hash_reverts():
    with setup() as (docs, _, index, store, service):
        service.run()
        (docs / "a.md").write_text("new\n", encoding="utf-8")
        index.fail = True
        raises(service.run)
        (docs / "a.md").write_text("one\ntwo\n", encoding="utf-8")
        index.fail = False
        result = service.run()
        assert result.recovered == 1 and result.total_chunks == 3
        require_ready(store.load(), index, "v1", POLICY)


def test_pending_document_deleted_from_source():
    with setup() as (docs, _, index, store, service):
        service.run()
        (docs / "a.md").write_text("new\n", encoding="utf-8")
        index.fail = True
        raises(service.run)
        (docs / "a.md").unlink()
        index.fail = False
        raises(service.run)
        result = service.run(delete_missing=True)
        assert result.recovered == 1 and result.deleted == 1 and index.count() == 1
        require_ready(store.load(), index, "v1", POLICY)


def test_scan_error_does_not_delete():
    with setup() as (_, source, index, store, service):
        service.run()
        before = dict(index.points)
        def fail():
            raise OSError("unavailable source")
        source.scan = fail
        raises(lambda: service.run(delete_missing=True), OSError)
        assert index.points == before and store.load().dirty


def test_second_scan_detects_changes_before_deletion():
    with setup() as (docs, source, index, store, service):
        service.run()
        (docs / "a.md").unlink()
        real_scan = source.scan
        count = 0
        def scan():
            nonlocal count
            count += 1
            if count == 2:
                (docs / "a.md").write_text("new", encoding="utf-8")
            return real_scan()
        source.scan = scan
        raises(lambda: service.run(delete_missing=True))
        assert document_id(source.identity, "a.md") in index.points
        assert store.load().dirty


def test_wrong_source_or_pipeline():
    with setup() as (docs, source, index, store, service):
        service.run()
        raises(lambda: SyncService(source, index, store, "v2", load_policy).run())
        other = docs / "other"
        other.mkdir()
        raises(lambda: SyncService(LocalDirectorySource(other, 10000), index, store, "v1", load_policy).run())
        assert not store.load().dirty


def test_existing_index_without_manifest_refused():
    with setup() as (_, _, index, _, service):
        index.initialize()
        raises(service.run)


def test_count_mismatch_refused():
    with setup() as (_, _, index, store, service):
        service.run()
        index.points.clear()
        raises(lambda: require_ready(store.load(), index, "v1", POLICY))
        raises(service.run)


def test_file_changed_between_scan_and_read():
    with setup() as (docs, source, _, _, _):
        ref = source.scan()["a.md"]
        (docs / "a.md").write_text("different size", encoding="utf-8")
        raises(lambda: source.read(ref))


def test_ignore_unsupported_and_size_limit():
    with setup() as (docs, source, _, _, _):
        (docs / "image.png").write_bytes(b"123")
        assert set(source.scan()) == {"a.md", "b.txt"}
        raises(lambda: LocalDirectorySource(docs, 2).scan(), ValueError)


def test_s3_paginated_listing_conditional_read():
    now = datetime.now(timezone.utc)
    class FakeS3:
        def get_paginator(self, name):
            assert name == "list_objects_v2"
            return self
        def paginate(self, **kwargs):
            assert kwargs == {"Bucket": "test-bucket", "Prefix": "policies/"}
            for filename in ("one.md", "two.txt"):
                yield {"Contents": [{"Key": "policies/" + filename, "Size": 3,
                                      "ETag": '"abc"', "LastModified": now}]}
        def get_object(self, **kwargs):
            assert kwargs == {"Bucket": "test-bucket", "Key": "policies/one.md", "IfMatch": '"abc"'}
            self.body = BytesIO(b"abc")
            return {"Body": self.body, "ContentLength": 3, "ETag": '"abc"', "LastModified": now}
    client = FakeS3()
    source = S3Source(client, "test-bucket", "policies/", 1000)
    refs = source.scan()
    assert set(refs) == {"one.md", "two.txt"}
    assert source.read(refs["one.md"]) == b"abc" and client.body.closed


def test_citation_includes_revision_metadata():
    evidence = {"S1": RetrievedChunk(chunk_id="chunk", text="policy text",
                                   source="a.md", score=.9, document_id="id",
                                   content_version="hash", source_modified_at="date")}
    response = build_response(GroundedAnswer(sufficient_evidence=True, claims=[
        Claim(text="policy text", citation_ids=["S1"])
    ]), evidence)
    citation = response.citations[0]
    assert (citation.document_id, citation.content_version, citation.source_modified_at) == ("id", "hash", "date")


def test_acl_only_update_reindexes_and_rejects_old_snapshot():
    with setup() as (_, source, index, store, service):
        service.run()
        before = store.load().records["a.md"]
        changed = ACLPolicy.from_mapping({"a.md": ["hr"], "b.txt": ["claims"], "c.md": ["hr"]})
        raises(lambda: require_ready(store.load(), index, "v1", changed))
        service.load_policy = lambda: changed
        result = service.run()
        after = require_ready(store.load(), index, "v1", changed).records["a.md"]
        assert result.acl_changed == 1 and result.updated == 1
        assert before.content_version == after.content_version and before.document_id == after.document_id
        assert after.allowed_groups == ("hr",)


def test_document_missing_acl_blocks_sync_before_vector_writes():
    with setup() as (docs, _, index, store, service):
        service.run()
        index.writes.clear()
        (docs / "unknown.md").write_text("New material")
        raises(service.run, ValueError)
        assert index.writes == [] and store.load().dirty
        raises(lambda: require_ready(store.load(), index, "v1", POLICY))


def test_acl_changed_during_sync_cannot_publish():
    with setup() as (_, _, index, store, service):
        changed = ACLPolicy.from_mapping({"a.md": ["hr"], "b.txt": ["claims"]})
        policies = iter([POLICY, changed])
        service.load_policy = lambda: next(policies)
        raises(service.run)
        assert store.load().dirty
        raises(lambda: require_ready(store.load(), index, "v1", POLICY))
