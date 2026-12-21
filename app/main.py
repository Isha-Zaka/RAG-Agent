import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, HTTPException
from app.dependencies import create_rag_service
from app.schemas import ChatRequest, ChatResponse
from app.services.vector_store import VectorStore

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    vector_store = VectorStore()
    try:
        if not vector_store.exists():
            raise RuntimeError("Knowledge collection does not exist. Run ingestion first.")
        app.state.rag_service = create_rag_service(vector_store)
        logger.info("RAG service initialized")
        yield
    finally:
        vector_store.close()


app = FastAPI(title="Enterprise Knowledge Assistant", version="4.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/api/v1/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, request: Request):
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be empty.")
    try:
        return request.app.state.rag_service.answer(question=question, filters=payload.filters)
    except Exception as exc:
        # Avoid logging request text, retrieved passages or raw provider errors.
        logger.error("RAG request failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=503, detail="The knowledge service is temporarily unable to process your request.") from exc
