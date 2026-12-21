# Enterprise Knowledge Assistant

Standalone V4 of the Enterprise Agentic RAG project. Extends V3 with structured retrieval plans, dynamic parallel fan-out/fan-in, evidence-dependent sequential retrieval, hybrid and keyword search tools, and bounded corrective retrieval.

## Setup (macOS, Python 3.12)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Set `GOOGLE_API_KEY` in `.env`. The configured Gemini model is `gemini-3.5-flash-lite`; check availability for your API project and update `LLM_MODEL` if necessary. Get a key at https://aistudio.google.com/apikey. Dependencies are constrained but not a tested lockfile.

Place public, non-sensitive PDFs (text layer), DOCX, Markdown or UTF-8 TXT in `data/documents/`. Use real public documentation, e.g. https://handbook.gitlab.com/handbook/. No corpus is bundled; the files in the tests are synthetic fixtures. Extract only material you are permitted to use. Gemini receives retrieved text and the user question.

```bash
python -m scripts.ingest
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs . First use downloads embedding and reranking models (BGE base reranker is about 1 GB). Set `ENABLE_RERANKING=false` to compare performance without reranking.

```bash
curl -X POST http://127.0.0.1:8000/api/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{"question":"What are the production access requirements?"}'
```

Optional filter (replace the source with a path that actually exists in your corpus):

```json
{"question":"What are the requirements?","filters":{"source":"security/access-control.pdf","file_type":"pdf"}}
```

## Rebuild

Stop the API first. Local Qdrant permits only one process to open its storage. Use a single Uvicorn worker; do not run ingestion simultaneously. V2 uses its own collection (`enterprise_knowledge_v2`), so an existing V1 collection is not overwritten by default. The following command destroys the selected collection and recreates it; a failure can leave it unavailable. Re-run ingestion if needed.

```bash
python -m scripts.ingest --replace
```

Changing embedding models requires rebuilding the index. Use the same model settings during ingestion and serving.

## Architecture

Ingestion: load -> parse -> chunk -> dense BGE and sparse BM25 -> Qdrant named vectors and payload.

Query: FastAPI -> LangGraph structured planner -> serial search-budget scheduler -> Send workers -> round-robin merge -> next dependent hop (if required) -> evidence grading -> corrective search or grounded generation and citation validation.

## Tests

```bash
python -m pytest tests/ -v
```

The tests do not call Gemini or download models. Integration tests exercise local Qdrant and a mocked cross-encoder. To run the dependency-light tests only:

```bash
python -m pytest tests/test_rag.py tests/test_retrieval.py -v
```

## Limitations

Local single-process development only, no authentication or ACLs, no OCR or advanced layout parsing, full rebuild only, no persistent conversations or checkpointer. Metadata filters are not access control. Character budget covers evidence text, not all model tokens. Valid citation IDs do not prove semantic grounding. Prompt injection defenses are limited. Inference locks serialize local model access for simplicity. Do not expose this service publicly or ingest confidential data. No live provider or full integration verification was performed in the build environment; see the accompanying response for validation status.

## Documentation

- https://docs.langchain.com/oss/python/langgraph/graph-api
- https://reference.langchain.com/python/langgraph.prebuilt/tool_node/ToolNode
- https://qdrant.tech/documentation/search/hybrid-queries/
- https://qdrant.github.io/fastembed/examples/Supported_Models/
- https://docs.langchain.com/oss/python/integrations/chat/google_generative_ai

## Version 4 — Query planning, parallel search and multi-hop retrieval

V4 uses the same V2/V3 collection and indexed vectors, so a compatible existing
index can be reused without re-embedding. No index or document corpus is bundled.

### What changed

- `app/agent/planning.py`: structured plan, bounded step count, query keys, literal
  anchor validation, atomic serial search-job reservation.
- `app/agent/complex_graph.py`: the active V4 LangGraph orchestrator.
- `app/agent/complex_state.py`: state and worker input schemas; append-only result
  reducer permits concurrent worker updates without shared-counter races.
- `app/agent/complex_tools.py`: allowlisted hybrid and BM25-only retrieval functions.
- `app/agent/evidence.py`: deterministic rank interleaving, deduplication and context limit.
- `app/agent/complex_prompts.py`: prompts for planning, dependent query resolution,
  evidence sufficiency and corrective search.
- `app/retrieval/retriever.py` and `app/services/vector_store.py`: add keyword-only
  retrieval over the already indexed sparse vectors. Hybrid retrieval unchanged.
- `app/services/agentic_rag.py`: invokes the new graph with per-request state,
  max_concurrency and recursion limit. V3's graph.py, state.py, tools.py, and
  related tests remain as the original comparison baseline, not the active API path.
- `app/prompts/rag.py`: cross-document comparison, dependent claims, and conflict
  instructions. Citation validation stays in Python.

Unlike V3's provider-native tool calling, V4 chooses its allowlisted retrieval
function through a structured model-generated plan. Workers execute that choice
using Python; they are not autonomous LLM agents. This makes fan-out and budget
accounting explicit. No ToolNode is necessary in the V4 worker.

### Strategies

| Strategy   | Behavior                                                                                                     |
| ---------- | ------------------------------------------------------------------------------------------------------------ |
| simple     | Schedule one search, then grade.                                                                             |
| parallel   | Schedule independent subqueries in one batch using Send; merge after all workers finish.                     |
| sequential | Search the first goal; resolve the next query from the previous search's evidence. Repeat one hop at a time. |

If a dependent step cannot be resolved, no guessed query is executed. The graph
grades the evidence it has and may run a corrective search for the missing link.
It never executes an initial planner's guessed dependent query. A hop anchor must
appear literally in cited prior evidence and in its new query. This is a
provenance check, not a guarantee of semantic correctness.

### Settings

```dotenv
MAX_TOTAL_SEARCHES=6
MAX_PLAN_STEPS=3
MAX_PARALLEL_SEARCHES=3
AGENT_MAX_EVIDENCE_CHUNKS=12
AGENT_MAX_EVIDENCE_CHARS=12000
```

The total search budget counts individual retrieval jobs, including initial
parallel jobs, dependent hops and corrective searches. The effective plan limit
is min(MAX_PLAN_STEPS, MAX_TOTAL_SEARCHES). A normalized duplicate (tool, query)
pair is blocked; an alternate retrieval tool may intentionally use the same
query. MAX_RETRIEVAL_ATTEMPTS remains for the V3 baseline but does not control V4.

Per-invocation max_concurrency bounds the worker concurrency. Local Qdrant,
FastEmbed and reranking locks inherited from V2 serialize parts of retrieval;
parallel graph execution does not imply lower latency on this local backend.
Production infrastructure and load testing are future work. Every failed
retrieval is treated as a technical failure (HTTP 503), rather than silently
dropping a worker's result.

### Try these requests using a suitable document corpus

Use actual policy names, codes and roles present in your indexed documents;
the examples below are illustrative, not assertions about a particular company.

```json
{"question":"What is the remote work policy?"}
```

```json
{"question":"Compare production access requirements for employees and contractors."}
```

```json
{"question":"Which team owns production access approval, and what is that team's escalation procedure?"}
```

```json
{"question":"What does policy SEC-104 say about exception approval?"}
```

The endpoint remains POST /api/v1/chat. Example diagnostic fields:

```json
{"retrieval":{"attempts":2,"strategy":"parallel","blocked_hop":false,"stop_reason":"answered"}}
```

Classification is model-driven; actual strategy may differ by question and
model. No full answer is returned if grading or citation validation fails.
The LLM can still select an incomplete evidence set or misjudge sufficiency.
The system cannot prove that relevant conflicting passages were all retrieved,
or that each cited passage entails its claim. Conflict handling is prompt-based;
do not treat this as verified interpretation of enterprise policy.

### Tests

Run `python -m pytest tests/ -v` locally. `test_planning.py` covers dependency-light
validation, budget scheduling, merge order and filter-preserving tool dispatch.
`test_complex_graph.py` exercises simple routing, dynamic parallel fan-out/join,
dependent retrieval, blocking unsupported hops, corrective retrieval, budget,
invalid evidence IDs and repeated-query prevention using fake dependencies.
`test_integrations.py` also checks keyword-only filtering using local Qdrant.
Fake retrievers/model results are test fixtures, not measured retrieval outcomes.

Build validation: Python syntax checks passed; the eight V2 and nine V4
dependency-light test functions passed directly. The environment did not have
LangGraph, LangChain, Qdrant or pytest installed and could not fetch dependencies,
so neither the LangGraph execution tests nor the real Qdrant/provider
integration were run. Install requirements and run tests before deployment.
