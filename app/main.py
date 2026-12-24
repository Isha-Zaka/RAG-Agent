import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, HTTPException, Response
from uuid import UUID
from app.dependencies import create_rag_service
from app.schemas import ChatRequest, ChatResponse
from app.services.vector_store import VectorStore
from app.sync.config import manifest_store, pipeline_signature
from app.sync.service import require_ready
from app.memory.store import (
    ThreadNotFound, ThreadBusy, ThreadScopeConflict, ThreadCapacityExceeded,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    vector_store = VectorStore()
    try:
        app.state.knowledge_manifest = require_ready(
            manifest_store().load(), vector_store, pipeline_signature()
        )
        app.state.rag_service = create_rag_service(vector_store)
        logger.info("RAG service initialized")
        yield
    finally:
        vector_store.close()


app = FastAPI(title="Enterprise Knowledge Assistant", version="6.0.0", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    manifest = request.app.state.knowledge_manifest
    return {"status": "healthy", "last_successful_sync": manifest.last_successful_sync,
            "document_count": len(manifest.records), "chunk_count": manifest.expected_chunks}


@app.post("/api/v1/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, request: Request):
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be empty.")
    try:
        return request.app.state.rag_service.answer(
            question=question, filters=payload.filters, thread_id=payload.thread_id
        )
    except ThreadNotFound as exc:
        raise HTTPException(status_code=404, detail="Conversation not found or expired. Start a new conversation.") from exc
    except ThreadBusy as exc:
        raise HTTPException(status_code=409, detail="A request is already running on this conversation.") from exc
    except ThreadScopeConflict as exc:
        raise HTTPException(status_code=409, detail="Search filters are fixed for this conversation. Start a new conversation to change scope.") from exc
    except ThreadCapacityExceeded as exc:
        raise HTTPException(status_code=429, detail="Conversation capacity reached. Retry later or delete an inactive conversation.") from exc
    except Exception as exc:
        # Avoid logging request text, retrieved passages or raw provider errors.
        logger.error("RAG request failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=503, detail="The knowledge service is temporarily unable to process your request.") from exc



@app.delete("/api/v1/threads/{thread_id}", status_code=204, response_class=Response)
def delete_thread(thread_id: UUID, request: Request):
    try:
        request.app.state.rag_service.delete(thread_id)
    except ThreadNotFound as exc:
        raise HTTPException(status_code=404, detail="Conversation not found or expired.") from exc
    except ThreadBusy as exc:
        raise HTTPException(status_code=409, detail="A request is already running on this conversation.") from exc
    return Response(status_code=204)
