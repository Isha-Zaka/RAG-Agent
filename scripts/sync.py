"""Run while the FastAPI server is stopped. No remote source mutations."""
import argparse
from dataclasses import asdict
import json

from app.config import settings
from app.security.acl import ACLPolicy
from app.ingestion.indexer import DocumentIndexer
from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStore
from app.sync.config import manifest_store, pipeline_signature
from app.sync.service import SyncService
from app.sync.sources import LocalDirectorySource, S3Source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["local", "s3"], default="local")
    parser.add_argument("--bucket")
    parser.add_argument("--prefix", default="")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--delete-missing", action="store_true",
                        help="Authorize removal of documents absent from the complete source scan")
    parser.add_argument("--allow-empty", action="store_true",
                        help="Permit an empty source only together with --delete-missing")
    args = parser.parse_args()
    if args.allow_empty and not args.delete_missing:
        parser.error("--allow-empty requires --delete-missing")
    max_bytes = settings.sync_max_document_bytes
    if args.source == "s3":
        if not args.bucket:
            parser.error("--source s3 requires --bucket")
        try:
            import boto3
        except ImportError:
            parser.error("S3 requires: python -m pip install -r requirements-s3.txt")
        source = S3Source(boto3.client("s3", region_name=args.region),
                          args.bucket, args.prefix, max_bytes)
    else:
        if args.bucket or args.prefix:
            parser.error("--bucket and --prefix require --source s3")
        source = LocalDirectorySource(settings.documents_path, max_bytes)
    store = VectorStore()
    try:
        indexer = DocumentIndexer(EmbeddingService(), store)
        result = SyncService(source, indexer, manifest_store(), pipeline_signature(),
                             lambda: ACLPolicy.load(settings.acl_path)).run(
            delete_missing=args.delete_missing, allow_empty=args.allow_empty,
        )
        print(json.dumps(asdict(result), indent=2))
    finally:
        store.close()


if __name__ == "__main__":
    main()
