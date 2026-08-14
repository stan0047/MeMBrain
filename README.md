# MeMBrain

### Agentic memory that changes safely.

MeMBrain is a production-oriented memory layer for AI agents that need to **revise beliefs, invalidate stale decisions, and block unsafe actions when reality changes**.

Instead of treating memory as an append-only store, MeMBrain models the chain:

**Belief -> Decision -> Action**

When new evidence contradicts a belief, the system updates canonical state in CockroachDB so downstream decisions and actions cannot continue operating on stale information.

<p align="center">
  <a href="http://membrain-demo-alb-1734428289.us-east-1.elb.amazonaws.com"><strong>Live Demo</strong></a>
  &nbsp;&nbsp;&bull;&nbsp;&nbsp;
  <a href="https://github.com/stan0047/MeMBrain"><strong>Source Code</strong></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/CockroachDB-Cloud-6933FF?logo=cockroachlabs&logoColor=white" alt="CockroachDB">
  <img src="https://img.shields.io/badge/AWS-ECS%20%7C%20Bedrock%20%7C%20SSM-232F3E?logo=amazonaws&logoColor=white" alt="AWS">
  <img src="https://img.shields.io/badge/MCP-Managed%20%26%20Read--Only-5B5BD6" alt="MCP">
  <img src="https://img.shields.io/badge/Voyage%20AI-voyage--4--lite-111827" alt="Voyage AI">
  <img src="https://img.shields.io/badge/React-Vite-61DAFB?logo=react&logoColor=111827" alt="React">
  <img src="https://img.shields.io/badge/FastAPI-Python-009688?logo=fastapi&logoColor=white" alt="FastAPI">
</p>

---

## Why this matters

AI agents increasingly make decisions from persistent memory.

But memory can become wrong.

An agent may believe that a deployment caused an outage, approve a rollback, and prepare an action. A later observation may show that the problem started before that deployment.

A normal vector store can retrieve the new observation.

**MeMBrain goes further: it changes the state of the system safely.**

```text
ACTIVE belief
      |
      v
Contradictory evidence
      |
      v
REVISED belief
      |
      +----> Dependent decision becomes INVALID
      |
      +----> Dependent action becomes BLOCKED
      |
      v
Supporting evidence
      |
      v
New ACTIVE generation
      |
      +----> Supersedes old belief
      +----> Old decision stays INVALID
      +----> Old dependencies do NOT transfer
```

The old state remains auditable. A revised belief is never silently resurrected.

---

## Live demo

**[Open MeMBrain](http://membrain-demo-alb-1734428289.us-east-1.elb.amazonaws.com)**

The public demo runs on AWS and connects to a real CockroachDB Cloud cluster.

### 2-minute judge flow

1. Open **Incident** and submit:
   `Latency began before deployment 742 was deployed.`
2. MeMBrain retrieves the relevant belief using **CockroachDB vector search**.
3. **GLM 4.7 through Amazon Bedrock** evaluates the evidence.
4. The original belief moves from `ACTIVE` to `REVISED`.
5. Its dependent decision becomes `INVALID`.
6. The action guard marks the dependent action `BLOCKED`.
7. **CockroachDB Managed MCP** performs a read-only inspection and confirms the canonical state.
8. Submit supporting evidence.
9. A new active generation supersedes the revised belief.
10. The old decision remains invalid and its dependencies are not transferred.

Every state shown in the UI comes from the live application and database.

---

## Architecture

![MeMBrain architecture](architecture.png)

| Layer | Technology | Purpose |
|---|---|---|
| UI | React + Vite | Interactive incident, memory-map, blast-radius and system views |
| API | FastAPI | Demo and application API |
| Reasoning | Amazon Bedrock / GLM 4.7 | Contradiction and evidence reasoning |
| Embeddings | Voyage AI `voyage-4-lite` | 1024-dimensional semantic retrieval |
| Memory | CockroachDB Cloud | Canonical transactional agent memory |
| Vector search | CockroachDB Distributed Vector Index | Semantic candidate retrieval |
| Inspection | CockroachDB Managed MCP | Read-only inspection of canonical state |
| Runtime | Amazon ECS / Fargate | Containerized deployment |
| Secrets | AWS Systems Manager | Secure runtime secret injection |
| Edge | Application Load Balancer | Public endpoint and health checks |

---

## CockroachDB: the memory substrate

CockroachDB is the **system of record**, not just a database behind the demo.

### Distributed Vector Indexing

Belief embeddings are stored directly in CockroachDB as `VECTOR(1024)` values.

Semantic retrieval uses cosine similarity to find candidate memories without maintaining a separate vector database.

```text
Evidence
   |
   v
Voyage embedding
   |
   v
CockroachDB VECTOR(1024)
   |
   v
Cosine similarity search
   |
   v
Candidate beliefs
```

Vector retrieval finds candidates. It does **not** decide whether a belief is true.

### Transactional agent memory

Beliefs, evidence, revisions, decisions, dependencies and actions live together in CockroachDB.

The critical transition is transactional:

```text
revise belief
     |
     +---- write evidence
     +---- write revision history
     +---- revise belief state
     +---- invalidate dependent decisions
     |
     +---- one CockroachDB transaction
```

This prevents the system from ending up halfway between old and new reality.

### Managed MCP Server

The agent can inspect canonical CockroachDB state through the official Managed MCP server.

MCP is intentionally **read-only** in MeMBrain.

It is used for:

- `select_query`
- cluster inspection
- schema/table inspection
- dependency/state verification

MCP is **not** the mutation mechanism. Belief revisions, decision invalidation and action safety remain inside the application's transactional consistency kernel.

> MeMBrain uses **CockroachDB Distributed Vector Indexing + Managed MCP Server** as its two primary CockroachDB hackathon integrations. The ccloud CLI and CockroachDB Agent Skills are not claimed as integrated.

---

## AWS stack

### Amazon Bedrock

GLM 4.7 provides the reasoning step that evaluates retrieved evidence and determines whether it contradicts the current belief.

### Amazon ECS / Fargate

The public demo runs as a containerized FastAPI application behind an internet-facing Application Load Balancer.

### AWS Systems Manager

Secrets are stored as `SecureString` parameters and injected into the ECS task at runtime.

No API keys are baked into the Docker image or committed to the repository.

---

## Safety model

| Safety property | How MeMBrain enforces it |
|---|---|
| Contradictory evidence changes belief state | Belief revision and dependent-decision invalidation occur transactionally |
| Stale actions cannot execute | Action execution re-checks decision approval and dependency belief state |
| Historical state is preserved | Revisions and evidence remain durable records |
| New generations do not inherit stale dependencies | Supersession creates a new belief generation without transferring old dependencies |
| MCP cannot mutate memory | Application-side read-only enforcement rejects mutation tools and SQL |
| Concurrent updates remain safe | CockroachDB serialization failures are retried from fresh canonical state |

---

## What makes MeMBrain different

Most agent memory systems focus on storing conversations, retrieving documents, searching embeddings, and generating context.

MeMBrain focuses on a harder production problem:

> **What happens when an agent's memory changes after another agent has already acted on it?**

```text
Memory
   |
   v
Belief
   |
   v
Decision
   |
   v
Action

If belief changes:
   |
   +--> decision is re-evaluated
   |
   +--> unsafe action is blocked
   |
   +--> history remains auditable
```

This separates **memory retrieval** from **memory consistency**.

---

## Failure handling

| Failure | Behavior |
|---|---|
| Voyage unavailable | Retrieval fails with a typed error; fake embeddings are never generated |
| Bedrock unavailable | Reasoning fails explicitly; evidence is not silently treated as harmless |
| MCP unavailable | Incident continues with an explicit inspection-unavailable result |
| CockroachDB transaction conflict | Transaction restarts from fresh canonical state |
| Stale action attempted | Execution is rejected and the action remains pending |

---

## Judging criteria

| Criterion | Demonstrated evidence |
|---|---|
| **Agentic Memory Design** | Belief, decision and action lifecycle with revision and supersession |
| **Technical Implementation** | CockroachDB transactions, distributed vector search, Managed MCP, Bedrock reasoning |
| **Real-World Impact** | Prevents agents from acting on memories that have become false |
| **Production Readiness** | Transaction safety, typed failures, secure secret injection, health checks, read-only MCP |
| **Creativity & Originality** | Superseding belief generations without transferring stale dependencies |

---

## Technology requirements

**CockroachDB**
- Distributed Vector Indexing
- CockroachDB Cloud transactional memory
- Managed MCP Server

**AWS**
- Amazon ECS / Fargate
- Amazon Bedrock
- AWS Systems Manager Parameter Store
- Application Load Balancer

---

## Quick start

```bash
cp .env.example .env
```

Configure:

```text
DATABASE_URL
VOYAGE_API_KEY
AWS_BEARER_TOKEN_BEDROCK
COCKROACHDB_MCP_API_KEY
```

Build the frontend:

```bash
cd frontend
npm install
npm run build
cd ..
```

Run migrations:

```bash
python -m membrain.db.migrations
```

Start the demo:

```bash
python -m uvicorn demo_server:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000`.

---

## Project structure

```text
MeMBrain/
├── frontend/                 # React + Vite demo UI
├── src/membrain/
│   ├── agent/                # Incident response workflow
│   ├── db/                   # Database and transaction layer
│   ├── decisions/            # Decisions, dependencies, blast radius
│   ├── actions/              # Safe action execution
│   ├── retrieval/            # Semantic retrieval
│   ├── embeddings/           # Embedding providers
│   ├── reasoning/            # Bedrock reasoning client
│   ├── processing/           # Evidence processing
│   ├── pipeline/             # Evidence orchestration
│   └── integrations/         # CockroachDB Managed MCP
├── migrations/               # CockroachDB schema
├── demo_server.py            # FastAPI application
├── architecture.png         # System architecture
├── Dockerfile
├── README.md
└── LICENSE
```

---

## Verification

**Backend:** 367 tests passed

**Frontend:** 25 tests passed

Verified against:

- CockroachDB Cloud
- CockroachDB Distributed Vector Index
- CockroachDB Managed MCP
- Voyage AI embeddings
- Amazon Bedrock / GLM 4.7
- Amazon ECS / Fargate

The live demo is restored to a clean seed before submission.

---

## Open source

Licensed under **Apache-2.0**.

---

## Built for

**CockroachDB x AWS Hackathon - Build with Agentic Memory**

**MeMBrain: agents that remember, reason, and change safely.**
