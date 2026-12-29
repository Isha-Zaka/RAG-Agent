import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, HTTPException, Response, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from uuid import UUID
from app.config import settings
from app.security.auth import TokenVerifier, AuthenticationError, AuthorizationError
from app.security.identity import Principal
from app.security.acl import ACLPolicy
from app.security.guardrails import GuardRejected
from app.schemas import ChatRequest, ChatResponse
from app.sync.config import manifest_store, pipeline_signature
from app.sync.service import require_ready
from app.memory.store import (
    ThreadNotFound, ThreadBusy, ThreadScopeConflict, ThreadCapacityExceeded,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    from app.dependencies import create_rag_service
    from app.services.vector_store import VectorStore

    vector_store = VectorStore()
    try:
        app.state.knowledge_manifest = require_ready(
            manifest_store().load(), vector_store, pipeline_signature(),
            ACLPolicy.load(settings.acl_path),
        )
        app.state.verifier = TokenVerifier(
            settings.jwt_public_key_path, settings.jwt_issuer, settings.jwt_audience,
            settings.jwt_max_ttl_seconds,
        )
        app.state.rag_service = create_rag_service(vector_store, app.state.knowledge_manifest)
        logger.info("RAG service initialized")
        yield
    finally:
        vector_store.close()


app = FastAPI(title="Enterprise Knowledge Assistant", version="7.0.0", lifespan=lifespan)


bearer = HTTPBearer(auto_error=False)


def require_current_acl(request: Request):
    try:
        if ACLPolicy.load(settings.acl_path).digest != request.app.state.knowledge_manifest.acl_digest:
            raise RuntimeError("ACL snapshot changed")
    except Exception as exc:
        logger.warning("security_event=acl_snapshot_unavailable")
        raise HTTPException(503, "Knowledge service unavailable; synchronization required.") from exc


def require_principal(request: Request,
                      credentials: HTTPAuthorizationCredentials | None = Depends(bearer)) -> Principal:
    try:
        if credentials is None:
            raise AuthenticationError()
        principal = request.app.state.verifier.verify(credentials.credentials)
    except AuthenticationError as exc:
        logger.warning("security_event=invalid_credentials")
        raise HTTPException(401, "Invalid or missing credentials.",
                            headers={"WWW-Authenticate": "Bearer"}) from exc
    except AuthorizationError as exc:
        logger.warning("security_event=scope_denied")
        raise HTTPException(403, "Access denied.") from exc
    require_current_acl(request)
    return principal


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # Do not reflect the request body or tokens in error details.
    return JSONResponse(status_code=422, content={"detail": "Invalid request."})


@app.middleware("http")
async def no_store(request: Request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/health")
def health(request: Request):
    require_current_acl(request)
    return {"status": "healthy"}


@app.post("/api/v1/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, request: Request, principal: Principal = Depends(require_principal)):
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be empty.")
    try:
        response = request.app.state.rag_service.answer(
            principal=principal, question=question, filters=payload.filters, thread_id=payload.thread_id
        )
        require_current_acl(request)
        return response
    except HTTPException:
        raise
    except GuardRejected as exc:
        # The exception contains only a safe, fixed category.
        logger.warning("security_event=guard_rejected category=%s", str(exc))
        raise HTTPException(status_code=422, detail="Request or response failed safety checks.") from exc
    except ThreadNotFound as exc:
        logger.warning("security_event=thread_not_found_or_scope_mismatch")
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
def delete_thread(thread_id: UUID, request: Request, principal: Principal = Depends(require_principal)):
    try:
        request.app.state.rag_service.delete(principal, thread_id)
    except ThreadNotFound as exc:
        logger.warning("security_event=thread_not_found_or_scope_mismatch")
        raise HTTPException(status_code=404, detail="Conversation not found or expired.") from exc
    except ThreadBusy as exc:
        raise HTTPException(status_code=409, detail="A request is already running on this conversation.") from exc
    return Response(status_code=204)
