# 🧠 memBrain

> **A distributed consistency layer for what autonomous agents believe.**

**Former/internal name:** MEMBRANE

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

[**🌐 Live demo**](http://membrain-demo-alb-1734428289.us-east-1.elb.amazonaws.com) ·
[**GitHub repository**](https://github.com/stan0047/MeMBrain) ·
[**Technical design**](docs/technical-design.md)

memBrain is a distributed consistency layer for the **beliefs, decisions, and
actions of autonomous agents**. It maintains a **shared, evolving world model**
that stays safe when the world changes.

Most agent memory systems answer:

> *What did the agent remember?*

memBrain asks:

> **What should the agent still believe when other agents discover that reality has changed?**

The live demo is a fully working system: it runs against a real CockroachDB
Cloud cluster and real model providers (Voyage AI embeddings + Amazon Bedrock
GLM 4.7). Nothing in the demo is simulated. You can run an incident in under
two minutes — see the [Quick demo flow](#quick-demo-flow-under-2-minutes).

## The Problem

```text
Agent A
  |
  +-- "Deploy 742 caused the outage."
  |
Agent B
  |
  +-- "Roll back Deploy 742."
  |
  +-- ACTION

Meanwhile...

Agent C
  |
  +-- "Latency started BEFORE Deploy 742."
```

A normal memory system can store Agent C's observation.

But what happens to Agent B's decision?

memBrain treats this as a **consistency problem**, not merely a retrieval problem.

## The Core Model

```mermaid
flowchart LR
    E[Evidence] --> B[Belief]
    B --> D[Decision]
    D --> A[Action]
    E2[Contradicting Evidence] --> B
    B -->|revision| D
    D -->|invalid| A
```

memBrain explicitly tracks:

- **Beliefs**
- **Evidence**
- **Revision history**
- **Decisions**
- **Dependencies**
- **Actions**

> **When reality changes, stale decisions must not silently remain actionable.**

## Counterfactual Blast Radius (why it matters)

A belief can be a prerequisite for many decisions.

```text
Belief B17
"Deploy 742 caused outage"
        |
        +-- Decision D42: "Rollback Deploy 742"
        |
        +-- Decision D43: "Page deployment team"
```

When B17 is revised, memBrain identifies the downstream state affected by that change.

The MVP uses explicit dependencies so the behavior is deterministic and auditable.

## Belief Lifecycle

A belief is either `active` or `revised`, with exactly two transitions:

| Transition | From | To | Trigger |
|---|---|---|---|
| Revision | active | revised | Confirmed contradiction (deterministic `0.85 -> 0.15`) |
| Establishment | revised | active | A new generation supersedes the revised one |

A revised belief is never resurrected. When the underlying claim is re-established, memBrain inserts a **new** active belief that supersedes the old one; the revised belief stays `revised` and both its evidence and the re-affirming evidence remain auditable. Decisions invalidated by the revision stay `invalid` until an explicit approval operation re-binds them to the new active belief.

Establishment is exposed as `establish_belief_generation()` in the consistency kernel: it inserts the new `active` generation (confidence `0.85`) with `supersedes_belief_id` pointing at the revised belief, attaches the supporting evidence to the new generation, and leaves all decisions/actions untouched. `revise_belief()` refuses any `revised -> active` transition.

## Decision Dependency Graph

memBrain tracks explicit belief-to-decision relationships through a `dependencies` table using a composite primary key `(belief_id, decision_id)`. Each link represents a direct dependency: a proposed or approved decision relies on a canonical belief.

### States

Decisions follow a strict state machine:

- `proposed` — can be evaluated and approved
- `approved` — operationally actionable; must not remain actionable after its prerequisites are invalidated
- `invalid` — must not become actionable without an explicit domain operation
- `executed` — historical completion; does not silently revert to approved

### Dependency API

The `membrain.decisions` package provides domain-level operations:

- `create_decision()`
- `get_decision()` / `list_decisions()`
- `approve_decision()` — enforces the conservative invariant: a decision cannot be approved if any dependency refers to a belief whose current status is not `active`
- `invalidate_decision()`
- `create_dependency()` — validates both belief and decision exist; prevents duplicates via composite PK
- `get_decision_dependencies()` / `get_dependent_decisions()`
- `get_belief_blast_radius()` — read-only lifecycle-aware counterfactual query (returns a `BlastRadiusReport`)
- `get_superseding_generations()` — read-only belief-generation lineage query

### Approval Invariant

> A decision cannot be approved if any of its dependencies refer to a belief whose current status is not `active`.

This invariant is enforced transactionally inside the consistency layer. When `revise_belief()` updates a belief to `revised`, all dependent `approved` decisions are atomically set to `invalid` within the same CockroachDB transaction.

## Counterfactual Blast Radius

When a belief changes, memBrain can inspect affected decisions without mutating state.

The blast-radius API (`get_belief_blast_radius`) is lifecycle-aware: for a historical/revised belief it returns a `BlastRadiusReport` exposing the belief's full supersession lineage (all generations, never a single canonical one) alongside the affected decisions. Each decision carries its own `relevant_belief_id`, so B1's dependents stay tagged with B1 and a superseding generation's dependents are reported independently — dependencies are never transferred or merged.

The report distinguishes:

- `approved` decisions — immediately operationally affected (`is_operationally_affected = True`)
- `proposed` decisions — logically affected but not currently actionable
- `invalid` decisions — already invalid; preserved as historical status (`is_historically_affected = True`)
- `executed` decisions — historical; not undoable (`is_executed = True`)

The operation is safe to run repeatedly (idempotent, read-only) and uses only parameterized SQL against existing indexes (`idx_dependencies_belief_id`, `idx_decisions_status`).

### Two graphs stay distinct

Revisions and supersession form a **belief-generation graph** (`beliefs.supersedes_belief_id`), which is separate from the **decision blast radius** graph (`dependencies`).

- `get_belief_blast_radius(B1)` answers *"what decisions across B1's full supersession lineage depend on it?"* — returns a `BlastRadiusReport` exposing every superseding generation (`superseding_generations`) plus the affected decisions (`dependents`), each tagged with its own `relevant_belief_id`. B1's historical blast radius stays attached to B1, even after B1 is revised; dependencies are never transferred to B2/B3.
- `get_superseding_generations(B1)` answers *"what new generation(s) replaced B1?"* — every belief whose `supersedes_belief_id` points at B1, ordered by `created_at` (stable tie-breaker on belief id).

Supersession changes which generation currently carries a claim; it never transfers, mutates, or reinterprets B1's decision dependencies. Both queries are strictly read-only (parameterized `SELECT` only, no DML).

## Why CockroachDB?

CockroachDB is the canonical state layer — the single source of truth that keeps
every agent's memory consistent. Three CockroachDB capabilities are essential
to the design:

1. **Distributed Vector Indexing** — beliefs carry `VECTOR(1024)` embeddings
   with a cosine vector index (`vector_cosine_ops`). New evidence finds
   semantically related beliefs with a distributed SQL `<=>` cosine query, no
   separate vector database.
2. **Transactional memory** — belief revision, decision invalidation, and
   action guards run in **real CockroachDB transactions** (serializable,
   SQLSTATE 40001 retried from fresh canonical state). This is what makes the
   core invariant provable: *a revised belief never leaves a stale dependent
   decision silently actionable*.
3. **Managed MCP Server** — the agent observes the live canonical state
   through the official CockroachDB Cloud Managed MCP server
   (`https://cockroachlabs.cloud/mcp`), read-only, without a second connection.

## Why AWS?

| AWS service | Role in this project |
|---|---|
| **Amazon ECS / Fargate** | Runs the FastAPI demo server + React frontend as a managed container (public ALB fronting it) |
| **Amazon Bedrock (Mantle)** | Contradiction reasoning — GLM 4.7 (`zai.glm-4.7`) judges whether evidence contradicts a belief |
| **AWS Systems Manager (SSM)** | Stores the MCP service-account API key as a SecureString and injects it at container start |

Voyage AI provides the embedding provider (external service, presented as such).

The architecture deliberately separates compute from memory:

```mermaid
flowchart LR
    C["Ephemeral Agent Compute (ECS/Fargate)"] --> M["memBrain"]
    M --> DB["Durable CockroachDB State"]
```

## Quick demo flow (under 2 minutes)

Open the [live demo](http://membrain-demo-alb-1734428289.us-east-1.elb.amazonaws.com).
The memory is seeded with:

- **B1** — `"Latency began after deployment 742."` — **ACTIVE** (0.85)
- **D1** — `"Rollback deployment 742."` — **APPROVED**, depends on B1
- **A1** — pending action for D1

1. **Incident →** type `Latency began before deployment 742 was deployed.`
   (or click **Use example**) → **Analyze Incident**.
2. Watch the pipeline run for real: Voyage embedding → CockroachDB vector
   retrieval → Bedrock GLM 4.7 reasoning → **B1 REVISED** → **D1 INVALID** →
   blast radius identifies D1/A1 → **A1 BLOCKED** → MCP read-only inspection
   confirms the database state.
3. **Then** enter supporting evidence (e.g. *"Post-incident review confirms
   latency began after deployment 742."*) → **Submit supporting evidence**.
4. Watch **B2 ACTIVE** supersede B1 — B1 stays historical/REVISED, **D1 stays
   INVALID**, **A1 stays BLOCKED**, and dependencies are **not** transferred.
   MCP confirms this state.

Every stage is shown in the UI with the real, live result of the step.

## A Different Kind of Memory

memBrain is **not**:

- a chatbot memory store
- generic RAG
- a vector database wrapper
- workflow checkpointing
- a probabilistic belief-convergence engine

It is designed around **multi-agent consistency of an evolving world model**.

## Reincarnation

Agent termination is a demonstration technique, not the core product.

A successor can reconstruct beliefs, evidence, revisions, dependencies, and unresolved decisions from the canonical state.

> **Compute is ephemeral. The shared model of reality is durable.**

## Architecture

```mermaid
flowchart TD
    U["User / Judge"] -->|HTTPS| ALB["AWS ALB"]
    subgraph AWS["AWS (us-east-1)"]
        ALB --> ECS["Amazon ECS / Fargate<br/>FastAPI + React/Vite"]
        ECS --> SSM["AWS SSM<br/>SecureString: MCP API key"]
        ECS --> BR["Amazon Bedrock Mantle<br/>GLM 4.7 reasoning"]
        ECS --> VG["Voyage AI<br/>embeddings (external)"]
    end

    subgraph CRDB["CockroachDB Cloud"]
        MCP["Managed MCP Server<br/>(read-only inspection)"]
        DB["Canonical memBrain State<br/>beliefs · evidence · revisions<br/>decisions · dependencies · actions"]
        V["Distributed Vector Index<br/>VECTOR(1024) cosine"]
    end

    ECS -->|consistency-critical SQL transactions| DB
    ECS -->|vector candidate retrieval| V
    ECS -->|read-only SELECT via MCP| MCP
    MCP --> DB
```

The diagram deliberately shows the split: **MCP performs read-only inspection
only** (dashed, read-only tool calls like `select_query`). Every mutation —
belief revision, decision invalidation, action guards — flows through the
transactional consistency kernel via parameterized SQL in real CockroachDB
transactions. MCP never writes.

## MVP

The first implementation focuses on one controlled infrastructure scenario:

1. Agent A forms a belief about an outage.
2. Agent B proposes a decision based on it.
3. Agent C discovers contradictory evidence.
4. Vector search finds the relevant belief.
5. Bedrock performs the contradiction judgment.
6. memBrain revises the belief transactionally.
7. Dependent decisions are invalidated.
8. A concurrency test proves stale decisions cannot silently win.
9. A successor agent reconstructs canonical state.

### Scope guardrails

The MVP intentionally excludes:

- probabilistic belief networks
- trust graphs
- large agent swarms
- LLM-inferred dependency graphs
- multi-region failure simulations
- autonomous production remediation

## Current Status

> ✅ **Working end-to-end and deployed publicly.** This is a fully functional
> implementation, not a prototype or a design doc. The live demo runs against a
> real CockroachDB Cloud cluster with real providers (Voyage AI + Amazon
> Bedrock GLM 4.7). Nothing is simulated.

| Component | Status |
|---|---|
| CockroachDB schema (beliefs / evidence / revisions / decisions / dependencies / actions) | ✅ |
| Transactional consistency kernel (SAVEPOINT retry on 40001) | ✅ |
| Distributed vector index + semantic retrieval (`VECTOR(1024)`, cosine) | ✅ |
| Voyage AI embedding provider | ✅ |
| Bedrock Mantle reasoning (GLM 4.7) | ✅ |
| Contradiction pipeline & evidence processing orchestration | ✅ |
| Agentic incident response workflow (`analyze_incident`) | ✅ |
| Counterfactual blast radius + supersession lineage (read-only) | ✅ |
| Action execution safety guard | ✅ |
| Golden concurrency test | ✅ |
| CockroachDB Managed MCP read-only inspection | ✅ |
| React + Vite demo UI (Hero / Memory Map / Incident / Blast Radius / System) | ✅ |
| Public AWS deployment (ECS Fargate + ALB + SSM secrets) | ✅ |
| Test suite (frontend + backend + MCP live integration) | ✅ |

## Repository Structure

```text
memBrain/
├── README.md              ← this file (judge-oriented overview + requirements matrix)
├── AGENTS.md              ← engineering rules & architecture guardrails
├── LICENSE
├── demo_server.py         ← FastAPI demo server (public API + serves built frontend)
├── Dockerfile             ← ECS/Fargate container image
├── docs/
│   ├── project-concept.md
│   └── technical-design.md
├── migrations/            ← CockroachDB schema (SQL)
├── frontend/              ← React + Vite demo UI
│   └── src/
│       ├── views/         ← Hero, MemoryMap, Incident, BlastRadius, System
│       └── lib/           ← api client, graph, formatting
├── src/membrain/
│   ├── db/                ← connection, migrations, consistency kernel
│   ├── decisions/         ← blast radius, supersession, dependency API
│   ├── actions/           ← action execution guard
│   ├── retrieval/         ← semantic retrieval (vector search)
│   ├── reasoning/         ← Bedrock Mantle GLM 4.7 client
│   ├── embeddings/        ← provider abstraction (Voyage / Titan)
│   ├── processing/        ← contradiction pipeline kernel
│   ├── pipeline/          ← evidence orchestration
│   ├── agent/             ← incident response workflow (analyze_incident)
│   └── integrations/      ← CockroachDB Managed MCP client
└── tests/                 ← unit + live integration + concurrency tests
```

## Documentation

- [Project Concept](docs/project-concept.md)
- [Technical Design](docs/technical-design.md)
- [Engineering Rules](AGENTS.md)

## Development

The implementation is being built in small, testable stages.

The most important engineering milestone is the **golden concurrency test**:

> Two agents concurrently interact with related state, and the final database state never permits a stale decision to remain silently actionable.

### Database Connection

Set the `DATABASE_URL` environment variable to connect to CockroachDB:

```bash
export DATABASE_URL="postgresql://user:password@host:26257/dbname?sslmode=verify-full"
```

Copy `.env.example` to `.env` and fill in your connection string:

```bash
cp .env.example .env
# Edit .env with your DATABASE_URL
```

The connection string format follows the standard PostgreSQL connection URI. For CockroachDB Cloud, include the `sslmode=verify-full` parameter and ensure the CA certificate is accessible.

### Database Migrations

Apply the schema migrations to your CockroachDB cluster:

```bash
# With DATABASE_URL set in environment or .env file
python -m membrain.db.migrations
```

Or programmatically:

```python
from membrain.db import run_migrations
run_migrations()
```

Verify the schema after migration:

```bash
python -c "from membrain.db import verify_schema; verify_schema()"
```

A valid `DATABASE_URL` is required for live migration and verification. Tests will skip gracefully without it.

## Bedrock Reasoning

Set the following environment variables for Bedrock integration:

```bash
export BEDROCK_REASONING_MODEL_ID="zai.glm-4.7"
export AWS_REGION="us-east-1"
export AWS_BEARER_TOKEN_BEDROCK="your-bearer-token"
```

Or add them to your `.env` file:

```bash
BEDROCK_REASONING_MODEL_ID=zai.glm-4.7
AWS_REGION=us-east-1
AWS_BEARER_TOKEN_BEDROCK=your-bearer-token
```

The default model is `zai.glm-4.7` (Z.AI GLM 4.7) and default region is `us-east-1`.

```python
from membrain.reasoning import create_reasoning_client, ContradictionAssessment

client = create_reasoning_client()
result: ContradictionAssessment = client.evaluate_evidence(
    belief_statement="Deploy 742 caused the outage.",
    evidence_content="Latency began before Deploy 742 was deployed."
)
print(f"Contradicts: {result.contradicts}")
print(f"Reasoning: {result.reasoning}")
```

A valid AWS credential configuration is required for live reasoning. Tests will skip gracefully without it.

### Bedrock Mantle

memBrain uses **Amazon Bedrock Mantle** as the reasoning endpoint for GLM 4.7.

- **Endpoint**: `https://bedrock-mantle.us-east-1.api.aws/v1` (OpenAI-compatible Chat Completions)
- **Authentication**: AWS Bearer Token (`AWS_BEARER_TOKEN_BEDROCK`) or standard AWS credentials
- **Model**: `zai.glm-4.7` (Z.AI GLM 4.7)

For this project's AWS account and selected GLM 4.7 configuration, Mantle is the verified working inference endpoint. The standard Bedrock Runtime endpoint (`bedrock-runtime`) does not support GLM 4.7 for Converse/InvokeModel operations.

## Embeddings

memBrain uses a provider abstraction for embeddings. The expected embedding dimension is **1024**, matching the CockroachDB `VECTOR(1024)` schema.

- **Production provider**: Voyage AI (`voyage-4-lite`) via the `voyageai` SDK, producing 1024-dimensional embeddings. Select it with `EMBEDDING_PROVIDER=voyage` and a `VOYAGE_API_KEY`.
- **Alternative provider**: Amazon Titan Text Embeddings V2 (`amazon.titan-embed-text-v2:0`) via Bedrock Runtime. Bedrock Runtime is currently **unavailable** for this AWS account — all `InvokeModel` calls return `ValidationException: Operation not allowed` despite `entitlementAvailability: AVAILABLE` and correct IAM permissions. An AWS Account & Billing support case has been opened.
- **Mantle**: Does not provide embedding models — the Mantle model catalog contains only chat/completion LLMs.
- **No fake vectors**: No random, OpenRouter, or OpenAI-embedding fallback providers are used.

Configuration via environment variables:
```bash
# Voyage AI (production embedding provider)
export EMBEDDING_PROVIDER=voyage
export VOYAGE_API_KEY=pa-...
export VOYAGE_EMBEDDING_MODEL_ID=voyage-4-lite

# Titan (alternative, Bedrock Runtime currently unavailable)
export EMBEDDING_PROVIDER=titan
export BEDROCK_EMBEDDING_MODEL_ID=amazon.titan-embed-text-v2:0
export AWS_REGION=us-east-1
```

Usage:
```python
from membrain.embeddings import create_embedding_provider

provider = create_embedding_provider()
result = provider.embed("Deploy 742 caused the outage.")
print(f"Dimension: {result.dimension}")  # 1024
```

The provider interface (`EmbeddingProvider`) makes it possible for application code to call `provider.embed(text)` without knowing the underlying implementation.

## Semantic Belief Retrieval

memBrain provides a semantic retrieval layer that finds candidate beliefs similar to a given piece of evidence.

### How it works

1. **Embedding generation**: The retrieval layer calls the configured `EmbeddingProvider` to generate a 1024-dimensional embedding for the query text.
2. **Vector similarity search**: CockroachDB's `VECTOR` type and cosine distance operator (`<=>`) are used to find semantically similar beliefs. The cosine distance is converted to cosine similarity: `similarity = 1 - distance`.
3. **Ranked candidates**: Results are returned as `BeliefCandidate` objects, ranked by similarity (highest first), with optional threshold filtering and limit.

### API

```python
from membrain.retrieval import create_belief_retriever, BeliefCandidate

retriever = create_belief_retriever()
candidates = retriever.retrieve_similar_beliefs(
    "Latency began before Deploy 742 was deployed",
    limit=5,
    similarity_threshold=0.7
)
for candidate in candidates:
    print(f"{candidate.similarity:.3f}: {candidate.statement}")
    # candidate.belief_id, candidate.confidence, candidate.status, 
    # candidate.created_at, candidate.updated_at also available
```

### Key properties

- **Embeddings**: 1024-dimensional, matching the database schema
- **Vector search**: Performed by CockroachDB using the `idx_beliefs_embedding_cosine` index
- **Read-only**: Retrieval never mutates beliefs, evidence, decisions, dependencies, or actions
- **Parameterized SQL**: All queries use parameterized statements; no string interpolation of user input
- **Failure behavior**: If the embedding provider is unavailable (e.g., Bedrock Runtime blocked), a clear `RetrievalProviderError` is raised — no silent empty results, no fake vectors, no fallback to lexical search
- **Separation of concerns**: Retrieval returns candidate beliefs only; contradiction reasoning is performed later by the reasoning layer (GLM 4.7 via Bedrock Mantle)

### Current status

> ⚠️ **Live semantic retrieval requires a working embedding provider**. The Titan V2 provider raises `EmbeddingProviderUnavailableError` because Bedrock Runtime is blocked at the AWS account level. With `EMBEDDING_PROVIDER=voyage` and a valid `VOYAGE_API_KEY`, live retrieval works via Voyage AI. Unit tests pass with mocked providers. Integration tests against real CockroachDB are skipped when embeddings are unavailable.

## Evidence Contradiction Pipeline

memBrain provides an orchestration layer that integrates semantic retrieval and GLM 4.7 reasoning to analyze new evidence against existing beliefs.

### End-to-End Flow

```text
Evidence
    │
    ▼
Semantic Retrieval (BeliefRetriever)
    │
    ▼
Candidate Beliefs (BeliefCandidate[])
    │
    ▼
GLM 4.7 Contradiction Reasoning (Bedrock Mantle)
    │
    ▼
Structured Analysis (EvidenceAnalysisResult)
```

### How it works

1. **Evidence validation**: Input evidence text and source are validated.
2. **Semantic retrieval**: The `BeliefRetriever` finds candidate beliefs using vector similarity search in CockroachDB.
3. **Contradiction evaluation**: For each candidate, the GLM 4.7 model evaluates whether the evidence contradicts the belief.
4. **Structured output**: Results are returned as `EvidenceAnalysisResult` containing the original evidence, source, timestamp, and a list of `CandidateAssessment` objects (each pairing a `BeliefCandidate` with its `ContradictionAssessment`).

### API

```python
from membrain.pipeline import analyze_evidence, EvidenceAnalysisResult

result = analyze_evidence(
    evidence_content="Latency began before Deploy 742 was deployed.",
    source="monitoring-system",
    limit=5,
    similarity_threshold=0.7
)

print(f"Evidence: {result.evidence_content}")
print(f"Source: {result.source}")
print(f"Analyzed at: {result.analyzed_at}")

for candidate in result.candidates:
    print(f"  Belief: {candidate.belief.statement}")
    print(f"  Similarity: {candidate.belief.similarity:.3f}")
    print(f"  Contradicts: {candidate.assessment.contradicts}")
    print(f"  Reasoning: {candidate.assessment.reasoning}")
    print(f"  Model-proposed confidence (advisory): {candidate.assessment.proposed_confidence}")
```

### Key properties

- **Read-only**: The pipeline performs zero database mutations. It only reads beliefs via retrieval and evaluates them via reasoning.
- **Separation of concerns**: 
  - Retrieval finds *candidates* (semantic similarity ≠ contradiction)
  - GLM 4.7 evaluates *contradiction* (semantic judgment)
  - Neither component mutates epistemic state
- **Failure behavior**: 
  - Retrieval failures propagate as `PipelineRetrievalError` (no silent empty results)
  - Reasoning failures per candidate propagate as `PipelineReasoningError` with the offending candidate
- **Advisory confidence**: The model's `proposed_confidence` is preserved but is NOT authoritative — the future consistency layer decides actual belief confidence.
- **Configurable**: Limit and similarity threshold are passed through to the retriever.

### Current status

> ⚠️ **Live contradiction analysis requires both working retrieval and reasoning**. 
> - Retrieval needs Titan embeddings (Bedrock Runtime blocked)
> - Reasoning needs GLM 4.7 via Bedrock Mantle (working)
> - Unit tests pass with mocked dependencies
> - Integration tests skipped when embeddings unavailable

## Evidence Processing Orchestration

memBrain provides an end-to-end processing orchestration layer (`membrain.processing`) that connects evidence discovery to atomic database state mutation and dependent decision invalidation.

### End-to-End Flow

```text
Evidence
    │
    ▼
Active-Belief Semantic Retrieval (BeliefRetriever - status = 'active' only)
    │
    ▼
GLM 4.7 Contradiction Reasoning (Bedrock Mantle)
    │
    ▼
Deterministic Selection (Highest similarity score; tie requires review)
    │
    ▼
Transactional Belief Revision (consistency.py revise_belief)
    │
    ▼
Atomic Database Mutation (Evidence recorded + Belief updated to 'revised' + Decision invalidated)
```

### Architectural Guardrails & Principles

1. **GLM 4.7 evaluates evidence; it does NOT mutate memory.**
   - GLM 4.7 provides semantic contradiction judgment and an advisory proposed confidence.
   - The LLM never issues database mutations directly.

2. **Semantic retrieval finds candidates; it does NOT mutate memory.**
   - Operational retrieval queries ONLY active beliefs (`beliefs.status = 'active'`).
   - Revised beliefs remain in CockroachDB for auditability and history, but are excluded from operational retrieval.

3. **`consistency.py` owns epistemic mutation.**
   - The processing layer contains **zero direct SQL mutations**.
   - Epistemic state changes are delegated entirely to `revise_belief()`, maintaining CockroachDB transaction boundaries.

4. **Decision invalidation occurs atomically.**
   - When a belief is revised (e.g., set to `status = 'revised'`, `confidence = 0.15`), all dependent `approved` decisions are atomically set to `invalid` within the same CockroachDB transaction.

5. **Action execution is decoupled.**
   - This processing layer completes the pipeline from evidence to decision invalidation. Action execution and remediation are outside this scope.

### API

```python
from membrain.processing import process_evidence, ProcessingOutcome

result = process_evidence(
    evidence_content="Latency began before Deploy 742 was deployed.",
    source="monitoring-system",
    agent="agent-c",
)

if result.outcome == ProcessingOutcome.REVISION_COMMITTED:
    print(f"Revised Belief ID: {result.affected_belief_id}")
    print(f"Previous confidence: {result.previous_confidence} -> New confidence: {result.new_confidence}")
    print(f"Invalidated decisions: {result.invalidated_decision_ids}")
elif result.outcome == ProcessingOutcome.NO_CONTRADICTION:
    print("No contradicting active beliefs found.")
elif result.outcome == ProcessingOutcome.REVIEW_REQUIRED:
    print(f"Ambiguous contradiction selection: {result.error_message}")
```

## Agentic Incident Response

The `membrain.agent` package is the first **application layer** built on top of
the memory primitives: it turns raw incident evidence into one coherent,
structured analysis that revises beliefs, invalidates stale decisions, and
proves the resulting action is blocked — all through the existing consistency
kernel.

### What an incident is

An incident is an external observation delivered to the agent — for example a
monitoring alert such as *"Latency began before Deploy 742 was deployed."*
memBrain treats it as **new evidence** against its persistent world model, not
as free text to store.

### How evidence enters memBrain

Evidence enters through one small public API:

```python
from membrain.agent import analyze_incident

result = analyze_incident(
    evidence_content="Latency began before Deploy 742 was deployed.",
    source="monitoring-system",
    agent_id="agent-c",
)

print(result.outcome)          # IncidentOutcome.BELIEF_REVISED
print(result.beliefs)          # the belief lifecycle change (B1 -> revised)
print(result.decisions)        # affected decisions (D1 -> invalid)
print(result.actions)          # action safety (A1 blocked, why)
print(result.blast_radius)     # lifecycle-aware blast radius report
print(result.lifecycle)        # compact lifecycle summary
```

The API never exposes raw database connections or SQL. It returns a structured
`IncidentAnalysis` result model.

### How semantic memory retrieves beliefs

The workflow calls `create_belief_retriever()` to embed the evidence and run a
CockroachDB vector-similarity query (`<=>` cosine distance) against
**active-only** beliefs. Retrieval is candidate discovery — it never determines
truth and never mutates state.

### How reasoning evaluates evidence

For every retrieved candidate, the GLM 4.7 reasoning client (Bedrock Mantle)
judges whether the evidence *contradicts*, *supports*, or is *unrelated* to the
belief. The reasoning verdict is a semantic judgment; the belief state is only
ever changed by the consistency kernel.

### How contradictions revise beliefs

When a contradiction is confirmed, the workflow reuses the existing
`process_evidence()` processing kernel (single retrieval/reasoning pass) to
drive `revise_belief()` — the authoritative revision transaction that records
the evidence, writes revision history, and updates the belief to
`revised`/`0.15` in one CockroachDB transaction.

### How revisions invalidate dependent decisions

`revise_belief()` atomically invalidates every `approved` decision that depends
on the revised belief, inside the same transaction. A stale decision can never
remain silently actionable.

### How the action guard prevents stale actions

The workflow inspects the affected decisions, finds their actions, and — for
any action whose decision is no longer `approved` — exercises the existing
`execute_action()` guard. The guard re-checks canonical database state and
rejects the transition, leaving the action `pending`. The analysis *reports*
that the action is blocked and why; it never fakes execution and never
exercises the guard against an approved decision.

### How supporting evidence creates a new belief generation

A revised belief is **never resurrected**. Supporting evidence targeting a
revised belief goes through the establishment/supersession path: the caller
references the historical belief (`revised_belief_id=...`) and the workflow
calls `establish_belief_generation()`, which inserts a new `active` belief
(B2, confidence `0.85`) with `supersedes_belief_id = B1`. B1 stays `revised`,
old decisions stay `invalid`, and B1's dependencies are never transferred to
B2.

### How blast radius explains the impact

The result embeds the read-only, lifecycle-aware `get_belief_blast_radius()`
report: the queried belief's full supersession lineage plus every affected
decision, each tagged with the belief it actually depends on. It is safe to
call repeatedly and never mutates state.

### Concise example

```python
from membrain.agent import analyze_incident

# B1 active, D1 approved ("Rollback Deploy 742" depends on B1), A1 pending
result = analyze_incident(
    evidence_content="Latency began before Deploy 742 was deployed.",
    source="monitoring-system",
)

# outcome          -> IncidentOutcome.BELIEF_REVISED
# result.beliefs[0].new_status  -> "revised"
# result.decisions[0].status    -> "invalid"
# result.actions[0].can_execute -> False (guard exercised, execution rejected)

# Supporting evidence re-establishes the claim as a new generation:
establish = analyze_incident(
    evidence_content="Post-incident review confirms correlation with Deploy 742.",
    source="post-incident-review",
    revised_belief_id=result.lifecycle.affected_belief_id,
)
# outcome -> IncidentOutcome.NEW_GENERATION_ESTABLISHED
# establish.lifecycle.new_generation_belief_id supersedes the revised belief
```

Failure semantics are explicit: invalid input, retrieval unavailability,
reasoning unavailability, consistency/revision failure, decision lookup
failure, and action-safety failure raise distinct typed
`IncidentError` subclasses. Infrastructure failures are **never** silently
converted into "no relevant beliefs."

## Action Execution Guard

The action layer is a **safety guard, not an executor**. It owns the safe
transition of an action to `executed` and performs **no external side effects**
(no AWS/Kubernetes/shell/HTTP/notifications/agent remediation).

### The flow

```text
Evidence
    │
    ▼
Belief revision (revise_belief)
    │
    ▼
Dependent approved decision → invalid (atomic)
    │
    ▼
Execution-time guard (execute_action)
    │
    ▼
Safe action state transition: pending → executed
```

The guard deliberately re-checks **canonical database state at execution time**.
It never relies on application-cached state, so a stale decision cannot become an
executed action.

### Invariant

> **NO INVALID DECISION MAY BECOME AN EXECUTED ACTION.**

`execute_action()` only transitions an action to `executed` when, inside **one
transaction**, all of the following hold at execution time:

1. The action is `pending` (not already executed/failed).
2. The associated decision is `approved`.
3. Every belief the decision depends on is `active`.
4. All checks and the transition commit atomically.

If a belief is later revised, `revise_belief()` atomically invalidates the
dependent approved decisions. Any subsequent `execute_action()` attempt then sees
the invalid decision / non-active belief and is rejected with an explicit domain
error, leaving the action `pending`.

### API

```python
from membrain.actions import (
    create_action,
    get_action,
    list_actions,
    execute_action,
)

action = create_action(decision_id, execution_ref="deploy-ref-001")
result = execute_action(action.id, execution_ref="deploy-ref-001")
print(result.status)  # "executed"
```

- `create_action(decision_id, execution_ref=None)` — creates a `pending` action
  for an existing decision; raises `DecisionNotFoundError` if the decision does
  not exist.
- `get_action(action_id)` / `list_actions(status=None)` — read the action layer.
- `execute_action(action_id, execution_ref=None)` — the guard. `execution_ref`
  is **metadata only**: it is persisted only on a successful transition, is
  never interpreted as shell/HTTP/AWS/Kubernetes instructions, and must never
  contain credentials or secrets.

### Failure semantics

Failed guard checks raise explicit domain errors (`DecisionNotApprovedError`,
`DependencyBeliefNotActiveError`, `ActionNotFoundError`,
`ActionAlreadyExecutedError`, `ActionNotPendingError`, ...) and the transaction
rolls back, leaving the action `pending` with no partial state.

## Failure Story & Graceful Degradation

memBrain does not hide failures. Every integration point degrades **explicitly
and honestly**, and the demo UI surfaces the state. Nothing is fabricated when a
provider is unavailable.

| Scenario | What happens | Where it is visible |
|---|---|---|
| **Embedding provider unavailable** | Incident analysis raises `IncidentRetrievalError` (with the original error preserved). Demo seeding fails fast with a clear message rather than inserting fake vectors. | `/api/status` shows `embeddings.configured: false` + detail; incident returns a typed error |
| **Bedrock unavailable** | Reasoning failures raise `IncidentReasoningError`. The incident is not "silently converted into no relevant beliefs." | `/api/status` shows `reasoning.configured: false` + detail |
| **MCP unavailable** | `_inspect_belief_via_mcp` catches connection/config errors and returns `McpInspectionResult(available=False, unavailable_reason=...)`. The incident still completes; the MCP stage says "inspection unavailable" with the reason. | Incident "MCP inspection" stage; `/api/mcp/status` shows `connected: false` + detail |
| **Stale action attempted** | `execute_action()` re-checks canonical state in one transaction and raises `DecisionNotApprovedError` / `DependencyBeliefNotActiveError`; the action stays `pending`. | Incident "Action safety" stage; `POST /api/actions/{id}/execute` returns `BLOCKED` |
| **Transaction conflict (SQLSTATE 40001)** | CockroachDB serialization failures are retried from **fresh canonical state** using the client-side SAVEPOINT protocol; the complete transaction restarts (never reuses stale state). | `src/membrain/db/consistency.py`; `tests/test_consistency_live.py` (concurrency + retry tests) |

The error model is typed (`IncidentValidationError`, `IncidentRetrievalError`,
`IncidentReasoningError`, `IncidentConsistencyError`,
`IncidentDecisionLookupError`, `IncidentActionSafetyError`), and the original
domain error is preserved on the raised exception.

## Live Demo

The demo is a small HTTP API plus a polished React + Vite single-page app that
walks a judge through the complete memBrain agentic-memory workflow end to end:
evidence in, belief revision, decision invalidation, blast radius, action
blocking, and supersession — all driven by the existing domain kernels against
real CockroachDB state. The UI never fabricates data: every number, state chip,
timeline event, and edge is read from the live read-only endpoints
(`/api/status`, `/api/memory-map`, `/api/beliefs/{id}/timeline`,
`/api/beliefs/{id}/blast-radius`, `/api/beliefs/{id}/superseding-generations`).

The app has five views:

| View | What it shows |
|---|---|
| **Hero** | Landing with live health, embedding, and reasoning status |
| **Memory Map** | Interactive SVG graph of beliefs / evidence / decisions / actions with supports, contradicts, depends-on, and supersedes edges; click any node for its full record |
| **Incident** | Submit evidence → watch the 7-stage pipeline (retrieval → semantic match → reasoning → belief update → decision impact → action safety → MCP inspection), then establish a new superseding generation |
| **Blast Radius** | Counterfactual impact tree + lifecycle timeline for any belief, across its full supersession lineage |
| **System** | Live CockroachDB table inventory and the vector-search / transactional-memory pipeline |

### Public deployment

The demo is deployed publicly on AWS ECS Fargate behind an internet-facing
Application Load Balancer:

**URL:** <http://membrain-demo-alb-1734428289.us-east-1.elb.amazonaws.com>

| AWS service | Role in the deployment |
|---|---|
| Amazon ECR | Hosts the `membrain-demo` container image |
| Amazon ECS (Fargate) | Runs the demo server (1 task, 0.25 vCPU / 0.5 GB) |
| Application Load Balancer | Stable public DNS, routes :80 → task :8000, health-checks `/api/health` |
| AWS Systems Manager Parameter Store | SecureString secrets (`DATABASE_URL`, `VOYAGE_API_KEY`, `AWS_BEARER_TOKEN_BEDROCK`, ...) injected as `valueFrom` into the task |
| Amazon Bedrock (Mantle) | GLM 4.7 contradiction reasoning |
| Amazon CloudWatch Logs | Container logs (`/ecs/membrain-demo`) |
| CockroachDB Cloud | Durable canonical state (external to AWS) |

The container runs the exact image built from this repository
(`Dockerfile`, `python:3.12-slim`, `pip install --no-cache-dir ".[demo]"`,
with the Vite-built frontend at `frontend/dist`). Build the frontend first
with `cd frontend && npm install && npm run build` before `docker build`.
No secrets are baked into the image — all secrets are injected at runtime from
SSM Parameter Store. Seeding is lazy: on the first request the server inserts
the deterministic demo scenario (B1/D1/A1) if it is missing, using a single
retryable CockroachDB transaction so concurrent first-requests can never create
duplicates.

### How to configure Voyage

Voyage AI provides the 1024-dim embeddings stored in CockroachDB's
`VECTOR(1024)` column.

```bash
export EMBEDDING_PROVIDER=voyage
export VOYAGE_API_KEY=pa-...
export VOYAGE_EMBEDDING_MODEL_ID=voyage-4-lite
```

Voyage is an external embedding service (not an AWS service).

### How to configure Bedrock

GLM 4.7 reasoning runs through Amazon Bedrock Mantle (OpenAI-compatible
Chat Completions endpoint):

```bash
export BEDROCK_REASONING_MODEL_ID=zai.glm-4.7
export AWS_REGION=us-east-1
export AWS_BEARER_TOKEN_BEDROCK=your-bearer-token
```

### How to configure CockroachDB

Set `DATABASE_URL` to your CockroachDB Cloud connection string and apply the
schema migrations once:

```bash
export DATABASE_URL="postgresql://user:password@host:26257/dbname?sslmode=verify-full"
python -m membrain.db.migrations
```

### How to start the demo

Build the frontend once, then run the server (the backend serves the built
frontend from `frontend/dist`):

```bash
pip install -r requirements.txt
pip install -e ".[demo]"

cd frontend
npm install
npm run build          # outputs frontend/dist
cd ..

python -m uvicorn demo_server:app --host 0.0.0.0 --port 8000
```

For frontend development with hot reload, run `npm run dev` in `frontend/`
(Vite proxies `/api` to `http://localhost:8000`) while the backend runs.

Open <http://localhost:8000>. On first request the server seeds a deterministic
demo scenario into CockroachDB (if empty):

- **B1** — `"Latency began after deployment 742."` (active)
- **D1** — `"Rollback deployment 742."` depends on B1 (approved)
- **A1** — pending action for D1

### Example incident

Submit (via the UI or `POST /api/incidents`):

```json
{
  "evidence_content": "Latency began before deployment 742 was deployed.",
  "source": "monitoring-system",
  "agent_id": "demo-agent"
}
```

### Expected result

1. Voyage embeds the evidence; CockroachDB vector search retrieves **B1**.
2. GLM 4.7 (Bedrock Mantle) judges the evidence as a contradiction.
3. `revise_belief()` marks **B1 → REVISED** (0.15) in one transaction and
   atomically invalidates **D1**.
4. Blast radius shows **D1 → INVALID** (still tagged to B1).
5. The action guard blocks **A1** with `Decision D1 is not approved`.

Then submit supporting evidence against the revised belief:

```json
{
  "evidence_content": "Post-incident review confirms correlation with deployment 742.",
  "source": "post-incident-review",
  "agent_id": "demo-agent",
  "revised_belief_id": "<B1 id>",
  "statement": "Latency began after deployment 742 was confirmed."
}
```

Expected: **B2 → ACTIVE**, `B2.supersedes_belief_id = B1`, **B1 stays REVISED**,
**D1 stays INVALID**, **A1 stays blocked**. Dependencies never transfer
automatically to B2.

## How MeMBrain Uses CockroachDB

### Persistent beliefs

CockroachDB is the canonical system of record. Beliefs, evidence, revision
history, decisions, dependencies, and actions all live in distributed SQL
tables. Beliefs carry a `status` (`active`/`revised`), a deterministic
`confidence`, a monotonic `version`, and a `supersedes_belief_id` that records
the belief-generation lineage.

### VECTOR(1024) semantic retrieval

Each belief stores a 1024-dimensional Voyage embedding in a
`VECTOR(1024)` column. A CockroachDB vector index
(`idx_beliefs_embedding_cosine`, `vector_cosine_ops`) powers the cosine-distance
`<=>` operator used by `BeliefRetriever` to find semantically related beliefs.
Vector search is candidate discovery only — it never determines truth.

### Transactional belief revision

`revise_belief()` runs one CockroachDB transaction that records the evidence,
writes an immutable revision-history row, updates the belief to `revised`,
and atomically invalidates every dependent `approved` decision. Serialization
conflicts (SQLSTATE 40001) are retried from fresh canonical state.

### Decision dependencies

A `dependencies` table (composite key `(belief_id, decision_id)`) records which
decisions rely on which beliefs. Decisions follow
`proposed → approved → executed` (or `proposed → invalid`), and a decision
cannot be approved if any dependency belief is not `active`.

### Blast radius

`get_belief_blast_radius()` is a read-only, lifecycle-aware counterfactual
query. For a belief it returns its full supersession lineage plus every affected
decision, each tagged with the belief it actually depends on. Dependents of a
revised belief stay tagged to that belief even after a superseding generation
exists.

### Action execution safety

`execute_action()` is a transactional guard: it only transitions a `pending`
action to `executed` when, in one transaction, the decision is `approved` and
every dependency belief is `active`. After a belief revision invalidates a
decision, any later execution attempt is rejected and the action stays
`pending`. No invalid decision can become an executed action.

### CockroachDB Agent Integration

The demo integrates the **official CockroachDB Cloud Managed MCP Server** as an
agent-facing read-only inspection capability. It complements — never replaces —
the transactional consistency kernel.

Three CockroachDB capabilities work together:

1. **Distributed Vector Indexing** — `VECTOR(1024)` embeddings with a cosine
   vector index power semantic candidate retrieval.
2. **Managed MCP Server** — the agent connects over Streamable HTTP
   (`https://cockroachlabs.cloud/mcp`) using a CockroachDB Cloud service-account
   API key (`COCKROACHDB_MCP_API_KEY`) and the official `mcp` Python SDK. During
   incident analysis it observes the live canonical state (belief status,
   dependent decisions, pending actions) entirely read-only. The demo exposes a
   `GET /api/mcp/status` endpoint and a "MCP Inspection" stage in the incident
   UI, showing the actual read-only observation.
3. **Transactional memory kernel** — every belief revision, decision
   invalidation, and action guard still runs in real CockroachDB transactions
   via the existing psycopg consistency layer.

Read-only safety is enforced in two layers:

- **Application-side defense-in-depth** in `CockroachMCPClient.call_tool()`:
  write tools (`create_database`, `create_table`, `insert_rows`) and
  mutation-style SQL (`INSERT`/`UPDATE`/`DELETE`/`UPSERT`/DDL) are rejected
  before any request is sent. The application never relies on prompt
  instructions to prevent writes.
- **Managed-server read-only enforcement** — the Managed MCP server itself
  enforces Cloud RBAC and denies write consent unless explicitly granted. For
  API-key connections the CockroachDB Cloud platform **requires** the service
  account to hold the **Cluster Admin or Cluster Operator** role (this is the
  minimum for the Managed MCP server to list and read the cluster; `mcp:read`
  is an *OAuth scope* for interactive browser flows, not a Cloud RBAC role).
  The application therefore treats application-side rejection of write tools as
  the authoritative read-only control.

MCP availability is optional: if `COCKROACHDB_MCP_API_KEY` is absent or the
connection fails, incident analysis degrades gracefully and the result
explicitly reports `mcp_inspection.unavailable`.

Configuration:

```bash
# .env (never committed)
COCKROACHDB_MCP_API_KEY=ccdb1_...
COCKROACHDB_MCP_CLUSTER_ID=f7dfd10c-156e-435b-9573-d190a843a4d7
COCKROACHDB_MCP_ENDPOINT=https://cockroachlabs.cloud/mcp
COCKROACHDB_MCP_DATABASE=defaultdb
```

The ccloud CLI and Agent Skills are not part of this integration.

## Requirements Matrix

Every requirement below is implemented and demonstrable in the live demo. Each
row links to the exact component and shows where the behavior is visible.

### CockroachDB technologies

| # | Requirement | Implementation | Component location | Live-demo evidence |
|---|---|---|---|---|
| 1 | **CockroachDB Distributed Vector Indexing** | Voyage embeddings stored in `VECTOR(1024)` columns; cosine vector index `idx_beliefs_embedding_cosine` (`vector_cosine_ops`) powers the `<=>` similarity query. Vector search is candidate retrieval only — never truth. | `migrations/001_initial_schema.sql` (vector index); `src/membrain/retrieval/retriever.py`; `src/membrain/db/migrations.py` | Incident stage 1–2: "1 candidate belief(s) retrieved via semantic search" with real similarity; System view shows "VECTOR(1024) + cosine vector index" |
| 2 | **CockroachDB Cloud (persistent transactional memory)** | CockroachDB is the canonical system of record. Beliefs, evidence, revision history, decisions, dependencies, actions live in distributed SQL tables; all mutations run in real transactions (SAVEPOINT retry on 40001). | `migrations/*.sql`; `src/membrain/db/consistency.py`; `src/membrain/decisions/api.py`; `src/membrain/actions/api.py` | System view "Transactional Memory" + live table counts; Memory Map reads live state |
| 3 | **CockroachDB Managed MCP Server** | Agent observes canonical state through the official Managed MCP server (`https://cockroachlabs.cloud/mcp`), read-only, via the official `mcp` SDK. `select_query` confirms belief/decision/action status. | `src/membrain/integrations/cockroach_mcp.py`; wired into `src/membrain/agent/incident.py` (`_inspect_belief_via_mcp`) | Incident "MCP inspection" stage: "Belief B1 is revised (live CockroachDB state via MCP)… Decision D1 is invalid… Action A1 is pending. via select_query"; `/api/mcp/status` shows connected + read-only |

### AWS technologies

| # | Requirement | Implementation | Component location | Live-demo evidence |
|---|---|---|---|---|
| 4 | **Amazon ECS / Fargate** | The demo runs as a Fargate task behind an internet-facing ALB; ECR hosts the image; SSM injects secrets. | `Dockerfile`; ECS service `membrain-demo` (task-def `membrain-demo:2`, 0.25 vCPU / 0.5 GB); ALB `membrain-demo-alb-1734428289…`; ECR repo `membrain-demo` | The demo is reachable at the public ALB URL; `/api/health` reports `status: ok` |
| 5 | **Amazon Bedrock (Mantle)** | GLM 4.7 (`zai.glm-4.7`) judges whether evidence contradicts a belief, with structured JSON validation and `temperature=0.0`. | `src/membrain/reasoning/bedrock.py` | Incident stage 3 "Reasoning" shows the real judgment ("Confirmed contradiction…") |
| 6 | **AWS Systems Manager** | MCP service-account API key stored as SecureString `/membrain-demo/COCKROACHDB_MCP_API_KEY` and injected via `valueFrom` in the ECS task definition. | ECS task-def `membrain-demo:2` (`secrets` block) | `/api/mcp/status` reports `configured: true, connected: true` |

### Capability / behavior matrix

| # | Requirement | Implementation | Component location | Live-demo evidence |
|---|---|---|---|---|
| 7 | **Persistent transactional memory** | Beliefs/evidence/revisions/decisions/dependencies/actions persist in CockroachDB; revision, invalidation, and guards are single transactions. | `src/membrain/db/consistency.py`; `migrations/*.sql` | System view live row counts; reload the page and the memory persists |
| 8 | **Semantic retrieval** | Voyage `voyage-4-lite` → 1024-dim embedding → CockroachDB cosine `<=>` retrieval. | `src/membrain/embeddings/providers.py`; `src/membrain/retrieval/retriever.py` | Incident stage 1–2; System view "Vector search pipeline" |
| 9 | **Agent reasoning** | Bedrock GLM 4.7 evaluates each candidate belief against the evidence; only a confirmed contradiction triggers revision (no hard-coded judgments). | `src/membrain/reasoning/bedrock.py`; `src/membrain/agent/incident.py` | Incident stage 3 shows the actual model reasoning |
| 10 | **Safe action execution** | `execute_action()` is a transactional guard: only a `pending` action for an `approved` decision with all `active` dependency beliefs may execute. | `src/membrain/actions/api.py`; `src/membrain/agent/incident.py` | Incident "Action safety" stage: "Action blocked: Decision … is not approved"; `POST /api/actions/{id}/execute` returns BLOCKED |
| 11 | **Lifecycle / supersession** | `revise_belief()` (active→revised) and `establish_belief_generation()` (new active generation supersedes a revised belief; revised belief is never reactivated). | `src/membrain/db/consistency.py`; `src/membrain/agent/incident.py` | Supporting-evidence flow: "B2 supersedes B1", B1 stays REVISED, D1 stays INVALID, A1 stays BLOCKED |
| 12 | **Blast radius** | `get_belief_blast_radius()` — read-only, lifecycle-aware counterfactual query returning the full supersession lineage + affected decisions tagged with their own `relevant_belief_id`. | `src/membrain/decisions/api.py` | Blast Radius view; Incident "Decision impact" stage: "1 dependent decision(s) impacted: invalid" |
| 13 | **MCP read-only inspection** | `CockroachMCPClient` rejects write tools and mutation SQL (defense-in-depth) and performs read-only `select_query` inspections. | `src/membrain/integrations/cockroach_mcp.py` (`call_tool`, `inspect_belief_dependencies`) | Incident "MCP inspection" stage shows the live read-only observation and the tool used (`select_query`) |

The ccloud CLI and Agent Skills are **not** integrated in this repository and
are **not** claimed here.

Voyage AI is an external embedding service, not an AWS service, and is presented
as such.

This project is built for the **CockroachDB × AWS Hackathon — Build with Agentic
Memory**, using CockroachDB as the persistent memory substrate and AWS for agent
reasoning/execution.

## License

Licensed under the [Apache License 2.0](LICENSE).
