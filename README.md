
# Enterprise Knowledge Assistant

An enterprise knowledge retrieval application built with LangGraph, LangChain, Qdrant, and Gemini.

Version 3 extends hybrid retrieval with agent-driven tool calling, evidence grading, corrective retrieval, and citation-based answer generation.

## Features

- Document ingestion for PDF, DOCX, Markdown, and TXT files
- Dense and sparse hybrid retrieval
- Reciprocal Rank Fusion (RRF)
- Cross-encoder reranking
- LangGraph-based retrieval orchestration
- Structured evidence grading
- Query rewriting and corrective retrieval
- Bounded retrieval attempts
- Source citations and citation validation
- Metadata-based retrieval filtering
- REST API using FastAPI
- Retrieval diagnostics

## Technology Stack

| Component           | Technology        |
| ------------------- | ----------------- |
| Backend             | Python, FastAPI   |
| Agent orchestration | LangGraph         |
| LLM integration     | LangChain         |
| Language model      | Google Gemini     |
| Vector database     | Qdrant            |
| Dense embeddings    | BGE               |
| Sparse retrieval    | BM25              |
| Reranking           | BGE Cross-Encoder |
| Testing             | Pytest            |

## Setup

### Prerequisites

- Python 3.12
- Google Gemini API key

### Installation

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Configure `GOOGLE_API_KEY` in the `.env` file.

API keys can be obtained from https://aistudio.google.com/apikey.

The default configured model is `gemini-3.5-flash-lite`. Update `LLM_MODEL` if the model is unavailable in your API project.

### Document Ingestion

Place supported documents in `data/documents/`.

Supported formats:

- PDF with an extractable text layer
- DOCX
- Markdown
- UTF-8 TXT

Run the ingestion pipeline:

```bash
python -m scripts.ingest
```

Use documents that you are authorized to process. Retrieved passages and user queries are sent to the configured language model provider.

### Start the Application

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Swagger API documentation is available at:

http://127.0.0.1:8000/docs

Embedding and reranking models are downloaded on first use. Reranking can be disabled through the environment configuration:

```env
ENABLE_RERANKING=false
```

## Architecture

### Document Ingestion

```text
Documents
    |
Document Parsing
    |
Text Chunking
    |
Dense Embeddings + Sparse Embeddings
    |
Qdrant Vector Database
```

### Agentic Retrieval Workflow

```text
User Question
    |
FastAPI
    |
LangGraph Retrieval Planner
    |
Retrieval Tool
    |
Hybrid Search
    |
RRF Fusion
    |
Reranking
    |
Evidence Grading
    |
    +-- Sufficient Evidence --> Answer Generation
    |
    +-- Insufficient Evidence --> Query Rewriting
    |                                  |
    |                            Corrective Retrieval
    |
    +-- Retrieval Exhausted --> Fallback Response
```

## Agentic Retrieval

The retrieval workflow uses LangGraph to coordinate search planning, tool execution, evidence evaluation, and answer generation.

The retrieval planner selects a search query through tool calling. The application validates the tool call before executing the approved retriever.

Retrieved passages are collected and evaluated for relevance and sufficiency. When the available evidence is insufficient, the workflow rewrites the search query and performs corrective retrieval.

The original user question remains unchanged throughout the retrieval process.

Retrieval terminates when:

- Sufficient evidence is available.
- The maximum retrieval attempt limit is reached.
- Evidence grading returns an invalid result.
- Query rewriting returns an invalid query.
- A previously executed query is repeated.

Selected evidence is passed to the answer-generation stage, followed by citation validation.

## Configuration

| Environment Variable          | Description                     |
| ----------------------------- | ------------------------------- |
| `GOOGLE_API_KEY`            | Gemini API authentication       |
| `LLM_MODEL`                 | Configured language model       |
| `ENABLE_RERANKING`          | Enables cross-encoder reranking |
| `MAX_RETRIEVAL_ATTEMPTS`    | Maximum search attempts         |
| `AGENT_MAX_EVIDENCE_CHUNKS` | Maximum accumulated evidence    |
