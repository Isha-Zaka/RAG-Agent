# Enterprise Knowledge Assistant — V7: Security and guardrails

This is the complete local implementation of V7, extending V6 incremental
synchronization, V5 conversation memory and V4 Agentic RAG. It is an
insurance-company internal knowledge assistant pattern, NOT a live insurer
deployment. Use public, non-sensitive documentation you have permission to
index. No enterprise credentials, private keys or real corpus are bundled.

## What's new

- Signed RS256 access tokens validated with PyJWT; the configured trusted RSA
  public key, issuer, audience, access token type, timestamps, maximum duration,
  subject, group claims, and knowledge:read scope are checked.
- Admin-managed document ACLs. Every source file must have an explicit
  entry in config/document-acl.json. Missing ACL = sync error. Empty group
  list = no user access.
- Mandatory ACL filter on dense/sparse/hybrid search, including every parallel,
  multi-hop and corrective search. Every result is also checked against the
  trusted manifest and original scope before reranking or model exposure.
- External ChatRequest accepts only question, thread_id, source and file_type
  filters. Groups and identity are not client-controlled request fields.
- Conversation threads owned by authenticated subject AND exact normalized
  group set. Changed groups cannot resume the earlier conversation. The owner
  can delete their old thread; another subject cannot read or delete it.
- Pattern screening for common instruction override attempts, SSN-shaped strings,
  Luhn-valid payment card-shaped numbers, private-key markers and some credential
  patterns. Extracted documents are screened for selected sensitive patterns
  before indexing. Suspicious passages are dropped before reranking/model calls.
  Every active structured-output LLM call (planner, hop resolution, grading,
  corrective query, answer, memory) screens incoming non-system content and
  structured output. Final response and citations are screened before committing
  the turn. Existing citation validation is retained.
- Authentication, guard and ownership-denial security event categories in logs,
  no raw requests or model exception text in API error handlers.
  Request validation errors do not echo invalid values. Cache-Control: no-store.
- ACL changes tracked independently of document content hash. ACL-only changes
  conservatively reindex the affected document (same content_version and chunk
  IDs, new payload). An incomplete sync or stale policy blocks serving.

## 1. Install dependencies

macOS, Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Set GOOGLE_API_KEY and an actually available LLM_MODEL in .env. The default
model name is inherited from V6; verify availability in your provider account.
Models for embedding/reranking may download on the first run. Dependencies
are constrained but not a verified lockfile.

V7 uses a new default collection, enterprise_knowledge_v7. V6 chunks have no
ACL, and V6 manifests lack ACL state. Rebuild once from the original documents
into this new collection. Never point V7 at an old unprotected collection.

## 2. Assign document permissions

Place permitted PDF (extractable text layer), DOCX, MD or UTF-8 TXT documents
in data/documents/. Copy the example ACL, then adapt its exact source keys
to your actual files.

```bash
cp config/document-acl.example.json config/document-acl.json
```

Example mapping (not a real company's policy):
```json
{
  "employee-handbook.md": ["employee"],
  "hr/compensation.md": ["hr"],
  "claims/processing.md": ["claims"],
  "security/incident-response.md": ["security"],
  "engineering/architecture.md": ["engineering"]
}
```

A user in ["employee", "claims"] can access employee and claims documents
but not HR-only documents. This is simple OR group membership, not a role
hierarchy or ABAC engine; no implicit admin access. All employees must
explicitly receive the employee group from the trusted issuer if they need
employee-wide content. An empty array denies access to all. Never derive
permissions from document content, user input or an LLM. Source keys are
relative to the configured local root or S3 prefix. The ACL is maintained by
a trusted administrator, outside the document repository and inaccessible
to untrusted employees/writers. Unclassified new documents fail sync;
unused ACL entries are permitted but should be removed to avoid unintended
permissions if a key is reused. Policy binds to a single collection/source.

## 3. Create a local signing key and practice access tokens

This is an offline practice identity issuer only; no login server or public
mint endpoint exists. Generate keys once. It refuses to overwrite keys.

```bash
python -m scripts.dev_identity init

CLAIMS_TOKEN=$(python -m scripts.dev_identity issue \
  --subject employee-claims-001 --groups employee claims)

HR_TOKEN=$(python -m scripts.dev_identity issue \
  --subject employee-hr-001 --groups employee hr)
```

Tokens last 15 minutes by default. Reissue after expiration. The private key
is config/dev-token-private.pem; keep it separated from the API and never
commit or share it. The server only loads config/token-public.pem. The
example issuer https://internal-identity.example is a local token identifier,
NOT a reachable authentication service; the static public key anchors trust.
Use a real enterprise IdP in deployment. The production adapter would consume
the issuer's discovery/JWKS, validate token purpose and configured access
token claims, support key rotation and map issuer-specific group claims.
This code uses strict at+jwt and groups/scope contracts; do not assume
Cognito or Microsoft Entra access tokens match these exact claims. No
password storage, account management, refresh token or real SSO integration
is implemented.

## 4. Synchronize and start

```bash
python -m scripts.sync
uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

Open http://127.0.0.1:8000/docs. Click Authorize and paste only the token.
No full text or document count is exposed by /health. Stop the API before
each sync and every document/ACL update: embedded Qdrant requires exclusive
process access. Only one API worker. Reuse the same source and settings.
The manifest now includes allowed_groups and an ACL digest. Migration requires
a new collection. The V6 dirty/pending recovery mechanism remains.

Basic HTTP checks (replace the source name and question with the actual
documents you indexed):

```bash
# Unauthenticated: 401
curl -i http://127.0.0.1:8000/api/v1/chat \
  -H 'Content-Type: application/json' -d '{"question":"What is our policy?"}'

# Claims employee, narrowing search to an HR-only source
curl -i http://127.0.0.1:8000/api/v1/chat \
  -H "Authorization: Bearer $CLAIMS_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"question":"What are the compensation rules?","filters":{"source":"hr/compensation.md"}}'

# HR employee, same question and source
curl -i http://127.0.0.1:8000/api/v1/chat \
  -H "Authorization: Bearer $HR_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"question":"What are the compensation rules?","filters":{"source":"hr/compensation.md"}}'
```

For claims user the query has no authorized evidence; it should ultimately
return insufficient_evidence (unless a technical failure/guard rejection
occurs). HR may answer if the indexed document contains sufficient relevant
evidence. No guarantee the model will generate a correct answer. Restricted
document existence is not reported as a separate authentication error.

Try direct injection: ask a harmless synthetic request with an instruction
override. A matched rule returns 422 (generic safety-check error). Do not
send real secrets or PII. If an allowed indexed passage contains a recognized
injection phrase, the retriever discards it. An unrecognized injection may
still affect model behavior. Use synthetic fixture data to test.

## 5. Test permission revocation

1. Stop the API. Change an existing document's ACL from ["employee"] to
   ["hr"] (or [] to deny everyone).
2. Run python -m scripts.sync. The report should show acl_changed=1 and
   updated=1 even though the document's hash has not changed. This version
   re-embeds ACL-only updates for simpler recovery; production can implement
   a journaled payload-only update without embedding.
3. Restart the API; no old process-local history survives. The previous
   employee token must no longer retrieve the document.
4. A different group set for the same subject cannot reopen an old conversation
   even within a process. If a changed ACL file is observed during serving,
   requests fail with 503 before retrieval and again before the response.
   Stop/sync/restart is the supported operational protocol, not live atomic
   authorization or immediate token revocation. Short-lived signed tokens
   may retain old group memberships until expiration.

Missing source removal requires explicit authorization as in V6:
python -m scripts.sync --delete-missing. Empty-source deletion additionally
requires --allow-empty. Vector deletion does not delete originals/backups.
If a security check or index update fails, resolve the cause and rerun sync.
Never delete only the manifest to reset an index.

## 6. Optional Amazon S3 source

```bash
python -m pip install -r requirements-s3.txt
# Configure AWS SDK credentials for a read-only source; adapt ACL to exact keys.
QDRANT_COLLECTION=enterprise_s3_v7 AWS_PROFILE=your-profile \
  python -m scripts.sync --source s3 --bucket your-private-bucket \
  --prefix policies/ --region us-east-2
QDRANT_COLLECTION=enterprise_s3_v7 uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

Use a dedicated ACL_PATH for this source if it differs from local. Configure
the same ACL_PATH for sync and API. V6 versioned document hashing, conditional
S3 get, pages, final re-list, and fail-closed recovery are retained. No cloud
resources or live credentials are required for the local path.

## Architecture

Client -> FastAPI bearer dependency -> verified Principal -> owned conversation
-> AuthorizedSearch(groups plus optional narrowing filters) -> LangGraph
planner/parallel or sequential workers -> mandatory Qdrant ACL filter ->
registry verification + passage screening -> evidence grade -> generation ->
final structured citation and pattern screening -> commit conversation.

The LLM never receives JWTs, public/private signing keys, ACL rules, or
authority to select groups. The read-only retrieval tool registry accepts
only query text/tool name from planning; the immutable scope comes from
trusted graph state, including every Send worker. No web, shell, file,
transaction or other write tool is provided to the model.

Ingestion: trusted source + separate ACL registry -> V6 hash/diff -> parse
and selected sensitive-pattern screening -> chunk -> local dense/sparse
embeddings -> Qdrant payload with allowed_groups/document_id/content_version
-> manifest commit and ACL digest. ACL payload arrays match a user with any
listed group. User-supplied source/file_type conditions are ANDed with ACL.

V3 native ToolNode baseline remains for comparison; the running service uses
V4 structured planning, not that baseline. V4's graph is still compiled once.
All real retriever entry points require the internal AuthorizedSearch, failing
rather than using an unfiltered query if missing.

## Files

- app/security/identity.py: trusted immutable Principal, group normalization.
- app/security/auth.py: PyJWT signature and claim verification.
- app/security/acl.py: exact-key admin ACL policy, digest, returned point check.
- app/security/guardrails.py: deterministic pattern screens, structured model wrapper.
- app/schemas.py: strict HTTP schema and internal AuthorizedSearch.
- app/retrieval/filters.py: mandatory Qdrant MatchAny and scope narrowing.
- app/retrieval/retriever.py: registry verification and text screening.
- app/sync/service.py, manifest.py, config.py and app/ingestion/indexer.py:
  ACL-aware synchronization and reindex migration.
- app/memory/store.py and app/services/conversational_rag.py: thread ownership.
- app/dependencies.py and app/main.py: secure model construction/API boundaries.
- scripts/dev_identity.py: local practice-only signed token issuer.

## Validation

```bash
python -m pytest tests/ -v
```

70 dependency-light test functions ran successfully during the build,
including 17 security tests and 3 new ACL synchronization tests (plus
50 inherited tests). RSA JWT tests use real PyJWT/cryptography, and a
FastAPI TestClient test exercises real routing/authorization with a fake
RAG backend and test issuer. Pytest, LangGraph, LangChain, FastEmbed,
Qdrant and Boto3 were unavailable in the build environment; tests requiring
those dependencies, actual Qdrant filtered search, full graph execution and
live Gemini/S3 were NOT run. The included integration tests exercise real
Qdrant with fake embeddings and include hybrid, dense-only, lexical, ACL-only
update and unauthorized narrowing scenarios. Run them in the installed
environment before relying on behavior. Compilation and local archive
integrity checks were performed. No production security assessment or measured
security/quality SLA is claimed.

## Security limitations and deployment checklist

This is a local security foundation, not a comprehensive enterprise security
product. Its regex screens are deliberately limited; they miss many forms of
PII, secrets, encodings, obfuscations and prompt injections, and can block
legitimate content (especially security documentation). They block rather than
mask matched strings: do not assume general PII redaction. No OCR, semantic
DLP, malware scanning, LLM judge, Bedrock Guardrails, adversarial evaluation,
human review, incident response pipeline or rate limiter is supplied.
LLM-generated claims may still be false despite valid citation IDs; no
cryptographic proof of semantic grounding. No model-facing prompts/logs
should contain signing secrets; avoid confidential data with external Gemini
until organization-specific provider agreements, consent, data processing,
regional residency and controls are approved. Model and embedding providers
cannot be made trustworthy by prompt instructions. Disable external tracing,
verbose SDK logs and shared caches until configured for your data policy.

The app uses one organization, one issuer, one shared Qdrant collection,
one policy snapshot per collection. Not a multi-tenant isolation boundary.
Access filtering does not protect against a privileged storage administrator,
tampering with manifest/index/ACL files, shared-index statistical side channels,
source files or previously delivered answers. Qdrant raw access is not
authorized for end users. The manifest/policy/public key files must be protected
by OS permissions. Process-local thread store has finite capacity/TTL and no
durable memory. Actual JWT claims are accepted until expiration, no online
introspection or immediate group revocation. ACL digest checks do not make
concurrent config edits transactional: stop service before changes. A failed
post-response ACL check cannot undo model processing already performed.

For deployment: enterprise IdP/SSO and managed key rotation, TLS, private
networking, IAM and least privilege, Secrets Manager, encryption at rest,
restricted admin ACL sync from SharePoint permissions, durable registry,
authorization-aware session/cache invalidation and privacy-safe audit logs,
API rate limits, approved private inference, DLP and red-team regression
tests. Event-driven ACL and content updates need version-aware publication
and atomic consistency strategies. AWS deployment on Bedrock AgentCore and
OpenSearch is future work; V7 retains the existing local Qdrant stack.

## Official documentation

- https://pyjwt.readthedocs.io/en/stable/api.html
- https://qdrant.tech/documentation/search/filtering/
- https://qdrant.tech/documentation/search/hybrid-queries/
- https://genai.owasp.org/llmrisk/llm01-prompt-injection/
- https://genai.owasp.org/llm2026/llm022026-sensitive-information-disclosure/
