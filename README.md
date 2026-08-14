# 🧠 memBrain

> **A distributed consistency layer for what autonomous agents believe.**

**Former/internal name:** MEMBRANE

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

memBrain is an experimental open-source system for maintaining a **shared, evolving world model across autonomous agents**.

Most agent memory systems answer:

> *What did the agent remember?*

memBrain asks:

> **What should the agent still believe when other agents discover that reality has changed?**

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

## Counterfactual Blast Radius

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

CockroachDB is the canonical state layer.

### Transactions

Belief revision can involve evidence, belief state, revision history, and dependent decisions. These changes need a coherent transaction boundary.

### Vector Indexing

New evidence needs to discover semantically related beliefs. memBrain uses CockroachDB vector indexing for candidate retrieval without a separate vector database.

### Managed MCP Server

Agents interact with CockroachDB through the Managed MCP Server.

For consistency-critical multi-statement operations, memBrain uses explicit SQL transactions against the same CockroachDB cluster.

## Why AWS?

| AWS service | Role |
|---|---|
| Amazon Bedrock | Contradiction reasoning and embeddings |
| AWS Lambda / Amazon ECS | Agent execution |

The architecture deliberately separates compute from memory:

```mermaid
flowchart LR
    C["Ephemeral Agent Compute"] --> M["memBrain"]
    M --> DB["Durable CockroachDB State"]
```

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
    subgraph AWS["AWS"]
        W["Agent Worker"]
        BR["Amazon Bedrock"]
    end

    subgraph CRDB["CockroachDB Cloud"]
        MCP["Managed MCP Server"]
        SQL["Direct SQL Transaction Layer"]
        DB["Canonical memBrain State"]
        V["Distributed Vector Index"]
    end

    W --> BR
    W -->|Agent-facing access| MCP
    W -->|Consistency-critical TX| SQL
    MCP --> DB
    SQL --> DB
    DB --> V
```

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

> 🚧 **Early development / hackathon prototype**

The repository currently contains the project concept and technical design. Implementation status will be updated as components become functional.

| Component | Status |
|---|---|
| Project concept | ✅ |
| Technical design | ✅ |
| Repository foundation | ✅ |
| CockroachDB schema | ✅ |
| Transaction layer | ✅ |
| Vector retrieval | ✅ |
| Bedrock reasoning | ✅ |
| Contradiction pipeline | ✅ |
| Evidence processing orchestration | ✅ |
| Concurrency test | ✅ |
| Blast Radius UI | ✅ |
| Agent reincarnation demo | ✅ |
| Agentic incident response workflow | ✅ |
| Public AWS deployment (ECS + ALB) | ✅ |

## Repository Structure

```text
memBrain/
├── README.md
├── AGENTS.md
├── LICENSE
├── docs/
│   ├── project-concept.md
│   └── technical-design.md
├── reference/
│   ├── MEMBRANE_Project_Concept_v2.pdf
│   └── MEMBRANE_Technical_Design.pdf
└── .gitignore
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
| **Incident** | Submit evidence → watch the 6-stage pipeline (retrieval → semantic match → reasoning → belief update → decision impact → action safety), then establish a new superseding generation |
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

- A **least-privilege service account** scoped with the `mcp:read` Cloud RBAC
  permission (the primary control).
- **Application-side defense-in-depth** in `CockroachMCPClient.call_tool()`:
  write tools (`create_database`, `create_table`, `insert_rows`) and
  mutation-style SQL (`INSERT`/`UPDATE`/`DELETE`/`UPSERT`/DDL) are rejected
  before any request is sent. The application never relies on prompt
  instructions to prevent writes.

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

The service account must be granted the **Cluster Operator** (or Cluster Admin)
role on the target cluster so the Managed MCP server can list and read the
cluster's databases. The ccloud CLI and Agent Skills are not part of this
integration.

## Hackathon Requirement Check

CockroachDB technologies in use:

1. **CockroachDB Distributed Vector Indexing** — Voyage embeddings are stored
   in `VECTOR(1024)` columns and queried with CockroachDB's vector index and
   cosine-distance operator for semantic retrieval.
2. **CockroachDB Cloud** — persistent transactional memory and distributed SQL
   system of record for beliefs, evidence, revisions, decisions, dependencies,
   and actions.
3. **CockroachDB Managed MCP Server** — read-only agent inspection of the
   canonical memory state through the official CockroachDB Cloud Managed MCP
   server (see "CockroachDB Agent Integration" below).

The ccloud CLI and Agent Skills are **not** integrated in this repository and
are **not** claimed here.

AWS:

1. **Amazon Bedrock** — GLM 4.7 contradiction reasoning (Bedrock Mantle).

Voyage is an external embedding service, not an AWS service, and is presented
as such.

memBrain is being developed for the **CockroachDB × AWS Hackathon — Build with Agentic Memory**.

The project uses CockroachDB as its persistent memory substrate and AWS for agent reasoning/execution.

## License

Licensed under the [Apache License 2.0](LICENSE).
