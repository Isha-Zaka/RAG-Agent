import argparse
import logging
from app.config import settings
from app.ingestion.indexer import IndexingService
from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStore


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--replace", action="store_true", help="Delete and rebuild the existing index.")
    args = parser.parse_args()
    embeddings = EmbeddingService()
    store = VectorStore()
    try:
        count = IndexingService(embeddings, store).ingest(settings.documents_path, args.replace)
        print(f"Successfully indexed {count} chunks.")
    finally:
        store.close()


if __name__ == "__main__":
    main()
