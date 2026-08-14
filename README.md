# MeMBrain

**A distributed consistency layer for autonomous agent memory — where beliefs can be revised, decisions invalidated, and actions safely blocked when the world changes.**

Most agent memory systems are append-only stores. They answer *what did the agent remember?* MeMBrain asks: **what should the agent still believe when reality changes?** When contradictory evidence arrives, MeMBrain doesn't just store it — it revises the belief, invalidates dependent decisions, and blocks affected actions, all inside real CockroachDB transactions.

## Demo

| | |
|---|---|
| **Live Demo** | [http://membrain-demo-alb-1734428289.us-east-1.elb.amazonaws.com](http://membrain-demo-alb-1734428289.us-east-1.elb.amazonaws.com) |
| **GitHub** | [github.com/stan0047/MeMBrain](https://github.com/stan0047/MeMBrain) |
| **Architecture** | ![Architecture](architecture.png) |

## The Problem

Agents act on memories that can become false. A monitoring system observes latency; Agent A forms the belief *"Deploy 742 caused the outage"*; Agent B decides *"Roll back Deploy 742"* and triggers an action. Then Agent C discovers the latency actually started **before** Deploy 742.

Ordinary memory systems store Agent C's observation but leave Agent B's decision and action untouched. The rollback executes based on a false belief.

MeMBrain treats this as a **consistency problem**. When evidence contradicts a belief, the belief is revised to `REVISED` (confidence 15%), the dependent decision is atomically set to `INVALID`, and the action guard blocks execution — all in one CockroachDB transaction. The historical record is preserved; nothing is deleted.

## The Core Idea

```
ACTIVE belief (0.85)
        │
        ��
Contradictory evidence arrives
        │
        ��
REVISED belief (0.15) ──�� Dependent decision INVALID ──�� Dependent action BLOCKED
        │
        ��
Supporting evidence arrives (new generation)
        │
        ��
New ACTIVE belief (0.85) supersedes revised belief
        │
        ├─�� Revised belief stays REVISED (historical)
        ├─�� Old decisions stay INVALID
        └─�� Dependencies do NOT transfer
```

A revised belief is **never resurrected**. A new active generation supersedes it — the old belief, its evidence, and the invalidated decisions all remain auditable.

## Live Demo Flow (2 minutes)

The demo is pre-seeded with:
- **B1** — "Latency began after deployment 742." — ACTIVE (0.85)
- **D1** — "Rollback deployment 742." — APPROVED, depends on B1
- **A1** — pending action for D1

1. Click **Run Incident** → type `Latency began before deployment 742 was deployed.` (or click **Use example**) → **Analyze Incident**
2. Watch the 7-stage pipeline animate:
   - Retrieving memory (Voyage semantic search)
   - Semantic match found (97% similarity)
   - Reasoning (Bedrock GLM 4.7: "Confirmed contradiction")
   - Belief update (B1 → REVISED, 85% → 15%)
   - Decision impact (D1 → INVALID)
   - Action safety (A1 BLOCKED)
   - **MCP inspection** (live CockroachDB read-only SELECT confirms state)
3. Click **Submit supporting evidence** → type `Post-incident review confirms latency began after deployment 742.`
4. Watch B2 supersede B1 — B1 stays REVISED, D1 stays INVALID, A1 stays BLOCKED. MCP confirms.

Every number, state chip, and timeline event is read from live CockroachDB endpoints. Nothing is simulated.

## Architecture

![Architecture](architecture.png)

| Component | Role |
|---|---|
| **React + Vite** | Single-page demo UI (Hero, Memory Map, Incident, Blast Radius, System) |
| **FastAPI** | HTTP API (`/api/incidents`, `/api/memory-map`, `/api/mcp/status`, `/api/blast-radius/...`) |
| **Voyage AI** | 1024-dim embeddings (`voyage-4-lite`) for semantic retrieval |
| **Amazon Bedrock / GLM 4.7** | Contradiction reasoning via Bedrock Mantle (OpenAI-compatible endpoint) |
| **CockroachDB Cloud** | Canonical durable state: beliefs, evidence, revisions, decisions, dependencies, actions |
| **CockroachDB Distributed Vector Index** | `VECTOR(1024)` + cosine vector index (`<=>` operator) for candidate retrieval |
| **CockroachDB Managed MCP** | Read-only agent inspection (`select_query`, `list_tables`, `get_cluster`) |
| **ECS / Fargate** | Managed container runtime behind ALB (us-east-1) |
| **ALB** | Public HTTPS endpoint, health-checks `/api/health` |
| **SSM SecureString** | Runtime secret injection (`DATABASE_URL`, `VOYAGE_API_KEY`, `AWS_BEARER_TOKEN_BEDROCK`, `COCKROACHDB_MCP_API_KEY`) |

**Key split:** MCP performs **read-only inspection only** (dashed path). Every mutation — belief revision, decision invalidation, action guards — flows through the transactional consistency kernel via parameterized SQL in real CockroachDB transactions. MCP never writes.

## Why CockroachDB

CockroachDB is not merely a persistence layer. It is the **single substrate** that makes the consistency guarantees possible:

- **Transactional agent memory**: Belief revision, decision invalidation, and action guards run in serializable CockroachDB transactions (SAVEPOINT retry on SQLSTATE 40001, restart from fresh canonical state).
- **Vector retrieval without a separate DB**: 1024-dim Voyage embeddings stored in `VECTOR(1024)` columns; cosine vector index powers `<=>` similarity queries.
- **Durable provenance**: Evidence, revision history, and belief lineage (`supersedes_belief_id`) are immutable SQL rows.
- **Concurrency-safe lifecycle**: `revise_belief()` atomically updates belief + writes evidence + writes revision + invalidates dependent decisions in one transaction.
- **MCP-based read-only inspection**: The Managed MCP server provides agent-facing `select_query` access without a second connection path.

**Why vectors + transactions together matters:** Retrieval and mutation share the same transaction boundary. A belief found by vector search can be revised in the same ACID transaction that invalidates its dependent decisions. No dual-write problem, no eventual consistency gap.

## CockroachDB Technologies Used

### Distributed Vector Indexing
Real semantic retrieval using 1024-dim Voyage embeddings stored in CockroachDB `VECTOR(1024)` columns. A cosine vector index (`idx_beliefs_embedding_cosine`, `vector_cosine_ops`) powers the `<=>` operator. Vector search is **candidate retrieval only** — it never determines truth; contradiction judgment is delegated to GLM 4.7.

### Managed MCP Server
The agent observes canonical state through the official Managed MCP server (`https://cockroachlabs.cloud/mcp`) using the official `mcp` Python SDK over Streamable HTTP. During incident analysis it performs read-only `select_query` inspections of belief status, dependent decisions, and pending actions. The demo exposes `GET /api/mcp/status` and an "MCP Inspection" stage in the Incident UI.

> **MCP is an inspection interface, not the mutation mechanism.** Memory mutations remain inside the MeMBrain consistency/action kernels via direct psycopg transactions. The ccloud CLI and Agent Skills are **not** integrated and not claimed.

## AWS Technologies Used

- **ECS / Fargate** — Managed container runtime for FastAPI + React demo (0.25 vCPU / 0.5 GB)
- **ALB** — Internet-facing load balancer, stable DNS, routes :80 → task :8000
- **Amazon Bedrock (Mantle)** — GLM 4.7 (`zai.glm-4.7`) contradiction reasoning via OpenAI-compatible Chat Completions endpoint
- **AWS Systems Manager Parameter Store** — SecureString secrets injected at container start via `valueFrom` in task definition

## Safety Model

| Invariant | Mechanism |
|---|---|
| Revised beliefs invalidate dependent decisions | `revise_belief()` atomically sets dependent `approved` decisions to `invalid` in the same CockroachDB transaction |
| Stale actions cannot execute | `execute_action()` re-checks canonical state in one transaction: action must be `pending`, decision `approved`, **all** dependency beliefs `active` |
| Superseding generations do not inherit old dependencies | `establish_belief_generation()` inserts new `active` belief with `supersedes_belief_id`; B1's `dependencies` rows stay tagged to B1 |
| MCP is read-only | Application-side rejects write tools (`create_database`, `create_table`, `insert_rows`) and mutation SQL (`INSERT`/`UPDATE`/`DELETE`/DDL) before any request; server-side enforces Cloud RBAC (Cluster Operator minimum for API-key auth) |
| Transactions are retry-safe | CockroachDB serialization failures (40001) restart the complete transaction from fresh canonical state using client-side SAVEPOINT protocol |

## Failure Handling

| Scenario | Behavior |
|---|---|
| **Voyage unavailable** | Incident analysis raises `IncidentRetrievalError`; demo seeding fails fast with clear message (no fake vectors); `/api/status` shows `embeddings.configured: false` |
| **Bedrock unavailable** | Reasoning raises `IncidentReasoningError`; incident is never silently converted to "no relevant beliefs"; `/api/status` shows `reasoning.configured: false` |
| **MCP unavailable** | `_inspect_belief_via_mcp` returns `McpInspectionResult(available=False, unavailable_reason=...)`; incident still completes; UI shows "inspection unavailable" |
| **Transaction conflict (40001)** | Complete transaction restarts from fresh canonical state via SAVEPOINT retry protocol; never reuses stale application state |
| **Stale action attempted** | `execute_action()` raises `DecisionNotApprovedError` / `DependencyBeliefNotActiveError`; action stays `pending` |

All failures are typed (`IncidentValidationError`, `IncidentRetrievalError`, `IncidentReasoningError`, `IncidentConsistencyError`, `IncidentDecisionLookupError`, `IncidentActionSafetyError`) with the original error preserved.

## Judging Criteria

| Criterion | Evidence |
|---|---|
| **Agentic Memory Design** | Belief→Decision→Action lifecycle with revision/supersession; explicit dependencies; blast radius across supersession lineage; invariant: no stale decision silently actionable |
| **Technical Implementation** | Real CockroachDB transactions (SAVEPOINT retry); `VECTOR(1024)` + cosine index; MCP read-only inspection; Bedrock Mantle GLM 4.7; typed error model; golden concurrency test |
| **Real-World Impact** | Solves multi-agent consistency when beliefs change; live demo proves end-to-end flow against real CockroachDB Cloud and real model providers |
| **Production Readiness** | Graceful degradation at every integration; SSM secrets; ALB health-checks; parameterized SQL; no credentials in image/logs; typed failure semantics |
| **Creativity & Originality** | Supersession without dependency transfer; MCP as read-only inspection layer; vector+transaction co-location; belief-generation graph separate from decision blast-radius graph |

## Quick Start

```bash
# 1. Configure secrets in .env (see .env.example)
cp .env.example .env
# Fill: DATABASE_URL, VOYAGE_API_KEY, AWS_BEARER_TOKEN_BEDROCK, COCKROACHDB_MCP_API_KEY

# 2. Build frontend
cd frontend && npm install && npm run build && cd ..

# 3. Run migrations (requires DATABASE_URL)
python -m membrain.db.migrations

# 4. Start demo
python -m uvicorn demo_server:app --host 0.0.0.0 --port 8000
# Open http://localhost:8000
```

Full documentation:
- [Technical Design](docs/technical-design.md) — architecture decisions, invariants, protocols
- [Project Concept](docs/project-concept.md) — problem framing and design rationale
- [Engineering Rules](AGENTS.md) — architecture guardrails

## Repository Structure

```
memBrain/
├── README.md              ← this file
├── AGENTS.md              ← engineering rules & architecture guardrails
├── LICENSE                ← Apache-2.0
├── demo_server.py         ← FastAPI demo server + static frontend serving
├── Dockerfile             ← ECS/Fargate container image
├── architecture.png       ← architecture diagram
├── docs/
│   ├── project-concept.md
│   └── technical-design.md
├── migrations/            ← CockroachDB schema (SQL)
├── frontend/              ← React + Vite demo UI
��── src/membrain/
    ├── db/                ← connection, migrations, consistency kernel
    ├── decisions/         ← blast radius, supersession, dependency API
    ├── actions/           ← action execution guard
    ├── retrieval/         ← semantic retrieval (vector search)
    ├── reasoning/         ← Bedrock Mantle GLM 4.7 client
    ├── embeddings/        ← provider abstraction (Voyage / Titan)
    ├── processing/        ← contradiction pipeline kernel
    ├── pipeline/          ← evidence orchestration
    ├── agent/             ← incident response workflow (analyze_incident)
    └── integrations/      ← CockroachDB Managed MCP client
```

## Testing

- **Frontend (Vitest):** 25 passed
- **Backend (pytest):** 367 passed (344 unit + 23 MCP: 20 unit + 3 live integration)
- **Concurrency:** Golden test — concurrent belief revision + decision approval never leaves stale decision actionable

## License

Apache-2.0 — see [LICENSE](LICENSE).

## Hackathon

Built for the **CockroachDB × AWS Hackathon — Build with Agentic Memory**.