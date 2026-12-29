from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    google_api_key: str = ""
    llm_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    reranker_model: str = "BAAI/bge-reranker-base"
    qdrant_path: Path = Path("data/qdrant")
    qdrant_collection: str = Field(default="enterprise_knowledge_v7", pattern=r"^[a-zA-Z0-9_-]{1,100}$")
    acl_path: Path = Path("config/document-acl.json")
    jwt_public_key_path: Path = Path("config/token-public.pem")
    jwt_issuer: str = "https://internal-identity.example"
    jwt_audience: str = "enterprise-knowledge-api"
    jwt_max_ttl_seconds: int = Field(default=900, ge=60, le=3600)
    documents_path: Path = Path("data/documents")
    sync_max_document_bytes: int = Field(default=25 * 1024 * 1024, gt=0)
    chunk_size: int = Field(default=800, gt=0)
    chunk_overlap: int = Field(default=120, ge=0)
    dense_top_k: int = Field(default=20, gt=0)
    sparse_top_k: int = Field(default=20, gt=0)
    hybrid_top_k: int = Field(default=20, gt=0)
    top_k: int = Field(default=6, gt=0)
    max_context_chars: int = Field(default=6000, gt=0)
    enable_reranking: bool = True
    max_retrieval_attempts: int = Field(default=3, ge=1, le=5)
    max_total_searches: int = Field(default=6, ge=1, le=12)
    max_plan_steps: int = Field(default=3, ge=1, le=6)
    max_parallel_searches: int = Field(default=3, ge=1, le=6)
    agent_max_evidence_chunks: int = Field(default=12, ge=1, le=30)
    agent_max_evidence_chars: int = Field(default=12000, ge=1, le=30000)

    conversation_max_turns: int = Field(default=6, ge=1, le=30)
    conversation_history_chars: int = Field(default=16000, ge=12000, le=100000)
    conversation_summary_chars: int = Field(default=3000, ge=500, le=10000)
    conversation_answer_chars: int = Field(default=3000, ge=500, le=4000)
    conversation_ttl_seconds: int = Field(default=1800, ge=60, le=86400)
    conversation_max_threads: int = Field(default=100, ge=1, le=1000)

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @model_validator(mode="after")
    def validate_retrieval_settings(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")
        if self.top_k > self.hybrid_top_k:
            raise ValueError("top_k cannot exceed hybrid_top_k")
        return self


settings = Settings()
