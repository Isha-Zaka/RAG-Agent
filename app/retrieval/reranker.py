from threading import Lock
from fastembed.rerank.cross_encoder import TextCrossEncoder
from app.config import settings
from app.schemas import RetrievedChunk


class RerankingService:
    def __init__(self):
        self.model = TextCrossEncoder(model_name=settings.reranker_model)
        self.lock = Lock()

    def rerank(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        if not chunks:
            return []
        with self.lock:
            scores = list(self.model.rerank(query, [chunk.text for chunk in chunks]))
        ranked = [chunk.model_copy(update={"rerank_score": float(score)})
                  for chunk, score in zip(chunks, scores, strict=True)]
        ranked.sort(key=lambda chunk: chunk.rerank_score, reverse=True)
        return ranked
