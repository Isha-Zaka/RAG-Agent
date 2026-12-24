# Enterprise Knowledge Assistant — Version 6

V6 adds offline incremental synchronization to the complete V5 Agentic RAG API.
The local directory and optional Amazon S3 adapters are read-only. New,
modified and deleted documents are handled per document, not by rebuilding
the whole collection. The V4 graph and V5 conversation logic remain unchanged.

## Setup (macOS, Python 3.12)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Set GOOGLE_API_KEY and a Gemini model actually available to your API project
in .env. Check the configured LLM_MODEL with your provider; it is inherited
from V5 and was not live-verified. Dependencies are constrained but not a
tested lockfile. Model files may download from Hugging Face on first use.

Place public, non-sensitive PDFs with text layers, DOCX, Markdown or UTF-8 TXT
in data/documents/. Use material you are permitted to index. No enterprise
corpus is bundled; test inputs are synthetic fixtures. The external Gemini
API receives user questions, conversation context and retrieved text. Do not
use confidential data until data governance and access controls are implemented.

**Migration:** V6 defaults to enterprise_knowledge_v6. V2–V5 points lack
document identity/manifest metadata. Reindex from the original source into
this new collection once. Do not point V6 at the old collection, manually
modify Qdrant contents or remove just the manifest to force a rebuild.

```bash
python -m scripts.sync
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs. Keep one API worker. Stop the API before
every synchronization: embedded Qdrant storage is exclusive to one process.
The API rejects startup on a dirty, missing or inconsistent sync manifest.

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/api/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{"question":"What are the production access requirements?"}'
```

Use real policy names/statements in your actual corpus; example questions do
not assert any particular company's policies. For follow-ups, use the returned
thread_id. Citation fields now include document_id, content_version (SHA-256)
and source_modified_at (observed when that content revision was indexed).

## Incremental synchronization

1. First sync: every supported source object is new.
2. Repeat with no changes: unchanged documents skip parsing and embedding.
3. Add/modify one document at its same relative path: only that document is
   indexed (same document_id on update, new content_version and chunk IDs).
4. Delete a source document: the default command refuses to continue. Inspect
   the source, then explicitly authorize missing document removal.

```bash
# Stop uvicorn first, then:
python -m scripts.sync
python -m scripts.sync --delete-missing
```

Do not pass --delete-missing unless the complete source is authoritative.
A completely empty source is refused unless both --delete-missing and
--allow-empty are supplied. These flags delete index points, not source files.
If a sync fails, the dirty marker blocks API startup; correct the cause and
rerun the same source/configuration, with deletion authorization if needed.
scripts.ingest remains a compatibility alias for scripts.sync; --replace
is removed to avoid destructive whole-index rebuilds.

The report includes:
added, updated, unchanged, deleted, recovered, indexed_chunks, total_chunks.
recovered is an additional count (not a mutually exclusive category);
indexed_chunks counts chunks written in this particular run.

## Optional Amazon S3 source (AWS us-east-2)

```bash
python -m pip install -r requirements-s3.txt
# Configure normal AWS SDK credentials, e.g. an IAM Identity Center profile.
# Use a separate collection from the local source:
QDRANT_COLLECTION=enterprise_s3_v6 AWS_PROFILE=your-profile \
  python -m scripts.sync --source s3 --bucket your-private-bucket \
  --prefix policies/ --region us-east-2
QDRANT_COLLECTION=enterprise_s3_v6 uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Replace bucket/profile/prefix with resources you administer. These commands
do not create AWS resources. For a general-purpose bucket, the caller needs
s3:ListBucket limited to the intended prefix and s3:GetObject limited to the
intended objects, plus any required KMS key authorization. Do not hardcode
credentials or grant source write/delete permissions. No actual cloud
credentials, bucket, or live S3 integration are required for the local path.

The S3 adapter paginates ListObjectsV2, reads with IfMatch using the listed
ETag, verifies response metadata and download size, and checks the listing
again before pruning missing documents. The ETag is NOT treated as a reliable
content hash. SHA-256 is calculated from actual bytes. Document keys are
relative to the configured prefix. The bucket/prefix constitutes a single
authoritative source bound to the collection. Repeat the same settings and
source for later syncs. An empty prefix means the whole bucket: be deliberate.

## Implementation and consistency model

- app/sync/sources.py: source adapter contract, local scan, S3 paginated scan,
  bounded reads, source change checks.
- app/sync/manifest.py: document records, stable UUIDs, content SHA-256, atomic
  JSON replacement (file and directory fsync on POSIX).
- app/sync/service.py: deterministic reconciliation, dirty/pending journal,
  targeted additions/updates/deletions, count verification, recovery.
- app/sync/config.py: per-collection manifest path and index fingerprint.
- app/ingestion/indexer.py: parse one document, chunk, remove that document's
  previous points, embed by batches of 64, upsert deterministic point IDs.
- app/services/vector_store.py: exact point count and document-ID filtered delete.
- app/schemas.py, app/retrieval/retriever.py, app/services/answers.py: carry
  revision metadata through retrieval and citation construction.
- app/main.py: fail-closed startup checks and /health synchronization metadata.
- scripts/sync.py: independent CLI job. scripts/ingest.py: compatibility alias.

**Identity:** UUIDv5(namespace, origin + key encoded as JSON). A key/path rename
is treated as a new document plus a missing old document, not a stable rename.
**Revision:** SHA-256 of the entire file bytes, not a timestamp or sequential
revision number. Identical content at different paths has distinct identities.
Same-byte changes to timestamps or external metadata are intentionally skipped;
source_modified_at is the timestamp observed for the indexed content revision,
not a real-time metadata feed. No previous versions are retained in Qdrant.

Each manifest resides at data/qdrant/sync-<collection>.json (or configured
QDRANT_PATH). It records origin, pipeline signature, each source key's stable
document ID, hash, size in chunks, source URI and timestamps, pending key,
dirty state and last successful sync. It does not contain document text.

The pipeline fingerprint includes chunk size/overlap, dense and sparse model
names, relevant installed package versions, and an explicit implementation
revision. Changing any of those requires a new collection/new manifest. Model
artifacts under an unchanged name are not fingerprinted; production must pin
their revisions too. Reranking and LLM changes do not need reindexing.

The offline sync first persists dirty=true, enumerates the full source, checks
for missing keys and reads bytes for SHA-256 comparison. It writes pending
before modifying a document's vector points; it commits the document record
and clears pending only after successful writes. After all operations, point
count must match the manifest, then dirty=false is durably saved. The FastAPI
startup opens the same exclusive Qdrant storage and refuses service while dirty.
If interrupted after deleting old points or after a partially written batch,
the pending document is processed first on retry even if its bytes match the
previously committed hash. All its points are removed and recreated from the
current content. If pending document disappeared, explicitly authorize deletion.
A previously committed record is not rolled back when another document fails.

Missing keys are removed only after a successful listing and re-list comparison
(except recovery of a pending missing key, which is confirmed before its
authorized removal). A listing or download failure does not get interpreted
as absence. A source changed during a scan is rejected on observed mismatch.
This is not a transactionally consistent snapshot of an actively changing S3
bucket or local directory; keep the source stable during a run.

This version favors simple, fail-closed offline indexing, not zero downtime.
The source remains authoritative. Do not manually edit the manifest,
reuse the location across processes, or delete individual storage files.
If manifest/index data is lost or mismatched and recovery cannot proceed,
restore a compatible backup or build a separate new collection from the source.
Exact total count is a sanity check, not a full point-by-point integrity audit.

## Tests

```bash
python -m pytest tests/ -v
```

The dependency-light tests exercise pure synchronization logic with a fake
index and fake S3 client, plus prior retrieval, planning and memory logic:

```bash
python -m pytest tests/test_rag.py tests/test_retrieval.py tests/test_planning.py tests/test_conversation.py tests/test_sync.py -v
```

18 V6 test functions and 32 inherited dependency-light test functions ran
successfully in the build environment. Syntax compilation passed. The actual
Qdrant/DocumentIndexer integration test in tests/test_integrations.py uses
real local Qdrant with fake dense/sparse embeddings (no model downloads).
LangGraph, LangChain, FastEmbed, Qdrant, Boto3 and pytest were not installed
in the build environment, so that integration, live S3 and LLM requests
remain unverified. Run installed tests and a small real-corpus smoke test locally.

## Production boundaries and next steps

Local single-process development only. No public deployment, authentication,
ACLs, OCR, durable conversation storage, task queue, distributed lock or
scheduler. A restart discards V5 conversation threads; it also prevents old
conversation summaries from persisting across sync runs. Deleted chunks are
removed from this active vector index, not from backups, old collections, logs,
S3 version history or previously returned answers. No guaranteed real-time
freshness: sync must be run again when the source changes.

Each run reads every supported file to hash its bytes; it saves embedding and
index writes, not necessarily source bandwidth. Local/s3 metadata is observed
for the indexed revision. Max document input size defaults to 25 MiB; no
sandboxing of parsers or hard decompressed-size/CPU limits, so trusted documents
only. Partial OCR and image-only PDF content are not recoverable with these
loaders. Empty extraction fails rather than silently deleting valid content.
The initial parser and retrieval limitations of V5 still apply. Metadata
filters are not access control; valid citation IDs do not prove entailment.

A production deployment can use S3 event notifications into SQS, workers with
idempotency and retry/DLQ, periodic reconciliation, a durable document registry,
a managed vector store, version-aware retrieval/atomic publication and metrics.
Implement authorization and evaluation in later versions. This is a practical
foundation, not a claim of a validated production deployment.

## Documentation

- https://qdrant.tech/documentation/manage-data/points/
- https://api.qdrant.tech/api-reference/points/delete-points
- https://docs.aws.amazon.com/boto3/latest/reference/services/s3/paginator/ListObjectsV2.html
- https://docs.aws.amazon.com/boto3/latest/reference/services/s3/client/get_object.html
- https://docs.langchain.com/oss/python/langgraph/graph-api

---

The following version 4 and 5 sections are historical notes. Use V6's setup
and sync procedure above instead of any previous indexing instructions.

## Historical: Version 4 — Query planning, parallel search and multi-hop retrieval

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

| Strategy | Behavior |
| --- | --- |
| simple | Schedule one search, then grade. |
| parallel | Schedule independent subqueries in one batch using Send; merge after all workers finish. |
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

## Historical: Version 5 — Conversational Agentic RAG

### What changed

- `app/memory/schemas.py`: bounded conversation turn and structured context/summary contracts.
- `app/memory/store.py`: thread store with per-thread reservation, fixed scope,
  TTL, capacity limit, copy-on-commit and explicit deletion.
- `app/memory/history.py`: complete-turn trimming, rolling summarization,
  removal of turn-local citation markers from remembered assistant text.
- `app/memory/llm.py` and `prompts.py`: standalone question resolution,
  ambiguity clarification and summary generation using the existing model.
- `app/services/conversational_rag.py`: surrounds V4's fresh retrieval graph
  with the conversation lifecycle.
- `app/main.py`: chat accepts an optional thread_id and exposes deletion.
- `app/dependencies.py`: initializes the conversation service once.
- `app/schemas.py`: optional response thread_id and conversation diagnostics.
  A new clarification_required response status has no retrieval or citations.
- `tests/test_conversation.py`: tests conversation behavior with fake dependencies.

No reindex or additional package/database is needed. The V4 graph is compiled
once and invoked with a fresh retrieval state for every factual question.

### Conversation API

Create a conversation (omit thread_id):

```bash
curl -X POST http://127.0.0.1:8000/api/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{"question":"What are the production access requirements for contractors?"}'
```

The server returns a generated UUID in thread_id, along with the answer,
citations, retrieval diagnostics and conversation diagnostics. Use that UUID
in the following request (replace THREAD_ID with the returned ID):

```bash
curl -X POST http://127.0.0.1:8000/api/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{"thread_id":"THREAD_ID","question":"What about employees?"}'
```

A contextualized question might be "What are the production access requirements
for employees?" The exact rewrite is model-driven. The graph retrieves fresh
evidence using the resolved question. Previous assistant responses and rolling
summaries are never added to the evidence array or treated as verified facts.

Start a different conversation by omitting thread_id. Delete a thread:

```bash
curl -X DELETE http://127.0.0.1:8000/api/v1/threads/THREAD_ID
```

The response is HTTP 204. Unknown, expired or deleted IDs return 404.
There is no history-list endpoint. This is a local development API; a UUID
is not an authorization control.

### Fixed search scope

A thread created with explicit metadata filters keeps those filters for all
future turns. Omit filters in follow-up requests to inherit that scope.
Explicitly changing filters (including clearing a nonempty scope with an
empty filter object) returns 409. Create a new thread when a different search
scope is required. Metadata filters are not access control.

### Bounded history and memory lifecycle

```dotenv
CONVERSATION_MAX_TURNS=6
CONVERSATION_HISTORY_CHARS=16000
CONVERSATION_SUMMARY_CHARS=3000
CONVERSATION_ANSWER_CHARS=3000
CONVERSATION_TTL_SECONDS=1800
CONVERSATION_MAX_THREADS=100
```

The recent history budget counts text characters of the original question,
resolved question and clipped assistant answer. It is not an exact LLM token
budget and excludes JSON overhead. The summary has a separate character limit.

Only the latest complete exchanges are retained. Older exchanges are passed
to a structured summarizer together with the previous summary. The stored
summary should preserve user intent and unresolved references rather than
authoritative enterprise claims. If summary generation fails, the previous
summary is retained, recent turns remain bounded, and summary_degraded=true
indicates that some earlier context was lost. A too-long summary is truncated
and also flagged as degraded. Summary degradation is sticky for the thread.

Conversation turns are committed after the complete logical response, including
clarification or insufficient-evidence outcomes. Technical errors roll back
staged history; a failed first request does not consume a thread slot. V5 does
not implement streaming or network delivery acknowledgments. A client retry
after losing a successful HTTP response may add another turn; idempotency is
future work.

Each thread is reserved during the entire turn; overlapping requests on that
thread return 409. Different threads can proceed independently. Expiration is
lazy (during store operations), not a background deletion schedule; active
threads cannot be expired or removed. Idle time is measured from the most recent
successful commit. Capacity exhaustion returns 429. Delete or wait for an idle
thread to expire. Restarting the server loses all conversations.

### Why not a LangGraph checkpointer here?

This version uses a small application-level conversation store. The graph's
retrieval state is deliberately fresh each turn to avoid retaining old
retrieval budgets, candidate passages or citation IDs. It does not support
durable checkpoints, interrupt/resume, cross-process sessions or long-term
user memory. For production, introduce authenticated, tenant-scoped durable
conversation storage (for example PostgreSQL or managed memory). If graph
resumption is required, add a durable LangGraph checkpointer and separate
conversation history from per-run retrieval state. Do not deploy the local
store publicly or with private enterprise data.

### Tests

```bash
python -m pytest tests/test_conversation.py -v
python -m pytest tests/ -v
```

The 15 new dependency-light conversation tests exercise isolated threads,
fresh retrieval, clarification, fixed scope, rollback, busy-thread rejection,
expiry, capacity and deletion, trimming, rolling summaries, and degraded
summary handling. Fake model and retriever responses are not measured actual
retrieval quality. All 32 dependency-light test functions (17 prior + 15 new)
passed directly and Python syntax checks passed. LangGraph, LangChain, Qdrant,
FastEmbed and pytest were unavailable in the build environment; installation
was blocked, so graph/provider integration and actual end-to-end API tests
remain necessary locally.
