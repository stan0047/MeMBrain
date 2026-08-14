# memBrain Technical Design

> **Technical Design v0.4 — Transaction Boundary Locked**

**Former/internal project name:** MEMBRANE

## 1. Executive Decision

The transaction boundary is explicit:

- Agents reason and inspect state through the **CockroachDB Cloud Managed MCP Server**.
- memBrain's authoritative multi-statement consistency operations use a **direct PostgreSQL-compatible SQL connection** to the same CockroachDB cluster.

Independent MCP calls are **not** assumed to form one ACID transaction.

> **Agents use tools. memBrain's consistency layer enforces atomic state transitions.**

## 2. Core Invariants

### Decision invariant

> No committed decision may remain actionable if a required belief was invalidated before the decision became actionable.

### Execution invariant

> An action may transition to `executed` only when its decision is `approved` and every required belief is `active` at the execution validation point.

### History invariant

> Revisions and dependencies are preserved as immutable provenance. Current state changes do not erase what happened.

## 3. Architecture

```mermaid
flowchart TD
    subgraph AWS["AWS"]
        BR["Amazon Bedrock<br/>Reasoning + Embeddings"]
        W["Agent Worker<br/>Python / Lambda / ECS"]
    end

    subgraph CRDB["CockroachDB Cloud"]
        MCP["Managed MCP Server"]
        SQL["Direct SQL Transaction Layer"]
        DB["Canonical memBrain State"]
        V["Distributed Vector Index"]
    end

    W --> BR
    W -->|Agent-facing queries| MCP
    W -->|Consistency-critical transactions| SQL
    MCP --> DB
    SQL --> DB
    DB --> V
```

## 4. Responsibility Separation

| Component | Responsibility |
|---|---|
| Agent | Observe, reason, propose decisions |
| Amazon Bedrock | Evaluate semantic contradiction |
| Vector search | Find candidate related beliefs |
| Managed MCP Server | Agent-facing CockroachDB interaction |
| Direct SQL layer | Atomic consistency-critical state transitions |
| CockroachDB | Canonical state + transactions + vector indexing |
| Dependency layer | Track belief → decision relationships |
| Action guard | Prevent execution from stale prerequisites |

Vector search does not determine truth. Bedrock does not directly mutate canonical state. MCP calls are not assumed to constitute a multi-statement transaction.

## 5. Data Model

The MVP uses six core tables.

### `beliefs`

```text
id
statement
confidence
status
version
embedding
created_at
updated_at
```

MVP states: `active`, `revised`.

### `evidence`

```text
id
belief_id
content
supports
source
agent_id
created_at
```

### `belief_revisions`

```text
id
belief_id
evidence_id
previous_confidence
new_confidence
previous_status
new_status
reason
agent_id
created_at
```

### `decisions`

```text
id
description
status
created_by_agent
created_at
updated_at
```

MVP states:

- `proposed`
- `approved`
- `invalid`
- `executed`

There is no ambiguous `invalid/review_required` state in the MVP.

### `dependencies`

```text
belief_id
decision_id
dependency_type
created_at
```

### `actions`

```text
id
decision_id
status
execution_ref
executed_at
created_at
updated_at
```

## 6. Contradiction Pipeline

```mermaid
sequenceDiagram
    participant A as Agent
    participant M as MCP
    participant V as Vector Search
    participant B as Bedrock
    participant T as SQL Transaction
    participant DB as CockroachDB

    A->>M: Read current state
    A->>V: Search related beliefs
    V-->>A: Candidate beliefs
    A->>B: Belief + new evidence
    B-->>A: Contradiction judgment
    A->>T: Request revision
    T->>DB: Atomic revision transaction
    DB-->>T: Commit / retryable error
    T-->>A: New canonical state
```

## 7. Bedrock Contract

Bedrock performs semantic judgment only.

```json
{
  "contradicts": true,
  "reason": "Latency began before Deploy 742 occurred."
}
```

### MVP simplification

Contradiction strength is not modeled.

A confirmed contradiction follows a deterministic policy:

```text
0.85 -> 0.15
active -> revised
```

Bedrock does not provide a confidence magnitude.

## 8. Belief Lifecycle: Establishment and Supersession

A belief occupies one of two states: **active** or **revised**. Two transitions exist.

### 8.1 Transitions

| Transition | From | To | Trigger |
|---|---|---|---|
| Revision | active | revised | Confirmed contradiction (§7). One-way. |
| Establishment | revised | active | A new generation supersedes the revised one (§8). |

### 8.2 Supersession model

Establishment does **not** resurrect the revised belief. It inserts a new active belief **B2** that supersedes the revised belief **B1**:

- `B2.supersedes_belief_id = B1` (future schema column; see §5).
- The contradicting evidence **E1** that revised B1 stays attached to B1 for provenance.
- The re-affirming evidence **E2** attaches to B2 with `supports = true`.

B1 remains `revised`. B2 becomes the sole active carrier of the claim.

### 8.3 Deterministic establishment policy

```text
confidence: 0.85  (fixed constant; no probabilistic magnitude)
status:     active  (a new generation, not a resurrection of B1)
evidence:   E2 supports = true, source = the superseding observation
```

### 8.4 Evidence provenance

Evidence never mutates a belief. Contradicting evidence records on B1; re-affirming evidence records on B2. The `belief_revisions` row for B1 already captures the `active -> revised` transition driven by E1. Establishment itself inserts no `belief_revisions` row: no belief changes status during establishment.

### 8.5 Decision safety

Decisions invalidated by the revision of B1 stay `invalid`. Establishment never auto-reapproves them. A decision may re-depend on B2 only through the explicit decision approval transaction (§10), and the action guard (§11) keeps blocking any stale action.

### 8.6 Retrieval

Operational reads and vector candidates only consider `active` beliefs (§5, §15). Revised B1 is excluded from operational retrieval. Establishment is a write-path action invoked by an explicit caller referencing B1; it is never performed by the read path. B1 and its revisions remain queryable through by-id and audit queries.

### 8.7 Reactivation prohibition

No in-scope operation may transition `revised -> active`. `revise_belief` and the approval path must reject such transitions; a future guard should enforce this at the schema level.

### 8.8 Implemented schema and API

- `beliefs.supersedes_belief_id UUID REFERENCES beliefs(id)` (nullable) — the prior generation this belief replaces.
- `establish_belief_generation(statement, evidence, source, agent_id)` — the new-generation write path (consistency kernel).

### 8.9 Generation query (read-only)

`get_superseding_generations(B1)` in `membrain.decisions` answers the belief-generation-graph question *"what new generation(s) replaced B1?"*:

- It returns every belief whose `supersedes_belief_id = B1`.
- Ordering is deterministic: `created_at ASC`, with `id ASC` as a stable tie-breaker.
- It is strictly read-only: parameterized `SELECT` only, never DML, never mutates canonical state.
- A historical belief may have multiple superseding generations; `status = 'active'` entries among them are the operationally current carriers of the claim.

Supersession changes the **current generation** graph, not the **decision blast radius** graph. `get_superseding_generations(B1)` never transfers, mutates, or reinterprets B1's decision dependencies; the historical blast radius (see §14 / `get_belief_blast_radius`) remains attached to B1. Dependencies are never copied onto the new generation.

### 8.10 Lifecycle-aware blast radius (read-only)

`get_belief_blast_radius(B1)` returns a `BlastRadiusReport` that is lifecycle-aware:

- It exposes B1's **full supersession lineage** via `get_superseding_generations(B1)` — all generations B2, B3, ... in deterministic order (never a single canonical generation).
- Every affected decision carries its own `relevant_belief_id`:
  - B1's dependents remain tagged with B1 (dependencies are never transferred to B2/B3).
  - A superseding generation's own dependents are reported independently, tagged with that generation — they are never merged into B1's blast radius.
- The report is strictly read-only: it never invalidates decisions, never executes actions, and never mutates canonical state. Repeated calls are idempotent.

Establishment never auto-reapproves decisions invalidated by a revision, so an `invalid` decision stays `invalid` even when B2/B3 exist, and its action stays blocked (§11). The status semantics are unchanged: `approved` = operationally affected, `proposed` = logically affected, `invalid` = historically affected, `executed` = historical.

## 9. Authoritative Revision Transaction

The complete revision executes through one direct SQL transaction:

```text
BEGIN

1. Read belief and current version/state
2. Insert new evidence
3. Update belief confidence/status/version
4. Insert belief_revisions history
5. Find explicit dependent decisions
6. Mark affected decisions invalid

COMMIT
```

On a retryable serialization failure:

```text
ROLLBACK
   |
restart complete transaction
   |
re-read canonical state
   |
re-evaluate operation
```

Never continue a retry using stale in-memory state.

## 10. Decision Approval Transaction

A proposed decision must validate prerequisite beliefs before approval.

Conceptual SQL:

```sql
UPDATE decisions d
SET
    status = 'approved',
    updated_at = now()
WHERE d.id = $decision_id
  AND d.status = 'proposed'
  AND NOT EXISTS (
      SELECT 1
      FROM dependencies dep
      JOIN beliefs b ON b.id = dep.belief_id
      WHERE dep.decision_id = d.id
        AND b.status <> 'active'
  );
```

Check the affected-row count. Zero means approval failed because prerequisites were no longer valid.

## 11. Action Execution Guard

Execution uses a final consistency check:

```text
BEGIN

1. Read decision state
2. Read required beliefs
3. Verify decision = approved
4. Verify every required belief = active
5. Transition action -> executed

COMMIT
```

The external action may be simulated in the MVP. The database authorization boundary is real.

## 12. Concurrency Protocol

CockroachDB's serializable transaction model is the consistency substrate.

Two valid serializations exist.

### Ordering A

```text
Decision commits
       |
Belief revision commits
       |
Dependent decision becomes invalid
```

### Ordering B

```text
Belief revision commits
       |
Decision transaction conflicts / revalidates
       |
Retry reads revised belief
       |
Stale decision is never approved
```

Invalid outcome:

```text
Belief revised
      +
stale decision silently remains actionable
```

## 13. Golden Concurrency Test

Use two real database connections. Do not attempt to simulate transaction concurrency through independent MCP calls.

Sequence:

1. Seed B1: `Deploy 742 caused the outage`, confidence `0.85`, status `active`, version `7`.
2. Agent B begins a direct SQL transaction.
3. Agent B reads B1.
4. Agent B prepares a rollback decision dependent on B1.
5. Pause Agent B.
6. Agent C begins the revision transaction.
7. Agent C records contradictory evidence.
8. Agent C revises B1 and commits.
9. Agent B resumes.
10. If B receives a retryable serialization error, restart B from the beginning.
11. B re-reads canonical state.
12. B refuses to approve the stale rollback.

Assertions:

- B1 is revised.
- Contradicting evidence exists exactly once.
- Revision history exists.
- No stale decision is approved.
- Every committed decision is valid under final state or explicitly invalid.
- Retry starts from fresh canonical state.
- No silently actionable stale decision exists.

## 14. Counterfactual Blast Radius

Dependencies are explicit.

```text
B17: Deploy 742 caused outage
          |
          | depends_on
          v
D42: Rollback Deploy 742
```

After revision:

```text
B17 -> REVISED
D42 -> INVALID
```

The dependency remains as historical provenance.

The generation graph is separate: when B17 is superseded by B18 (`B18.supersedes_belief_id = B17`), the historical blast radius of B17 stays intact while B18 carries no inherited dependents. `get_superseding_generations(B17)` (§8.9) exposes the replacement generation; `get_belief_blast_radius(B17)` (§14) exposes the untouched historical dependents.

`get_belief_blast_radius(B1)` is lifecycle-aware (§8.10). It returns a `BlastRadiusReport` whose `superseding_generations` list contains every generation that replaced B1 (deterministically ordered by `created_at`, `id` tie-breaker — never a single canonical generation), and whose `dependents` list contains the affected decisions across the lineage, each tagged with its own `relevant_belief_id`:

```text
B1 -> REVISED (historical)
  D42 -> INVALID   (relevant_belief_id = B1, never transferred)
B18 -> ACTIVE (supersedes B1)
  D99 -> APPROVED  (relevant_belief_id = B18, reported independently)
```

Dependencies remain attached to the belief that declared them; they are never moved to a superseding generation, and an invalidated decision is never made actionable merely because a new generation exists. The report is read-only and idempotent.

The MVP deliberately avoids LLM-inferred dependency graphs.

## 15. Vector Index Strategy

Vector search is a candidate-retrieval mechanism.

It answers:

> Which existing beliefs are semantically related to this new evidence?

It does not answer:

> Which belief is true?

Use the vector-index syntax supported by the deployed CockroachDB version and the exact embedding dimension produced by the selected Bedrock embedding model.

Do not blindly copy outdated vector DDL.

## 16. Managed MCP Server Strategy

The Managed MCP Server is a required, load-bearing hackathon integration.

Use the tools actually exposed by the current Cloud configuration.

Do not assume a specific tool name without inspecting the live configuration.

Do not claim multiple independent MCP calls are one atomic transaction.

Where explicit multi-statement transaction control is required, use the direct SQL connection to the same CockroachDB cluster.

## 17. Reincarnation

Reincarnation is a secondary demonstration:

```text
Agent A
   |
creates / revises state
   |
terminates
   |
Agent D starts with no local memory
   |
queries canonical state
   |
reconstructs world model
   |
continues
```

The product is the durable shared world model. Agent death is merely the proof.

## 18. Demo Narrative

```mermaid
flowchart LR
    A["Agent A<br/>Observe"] --> B["Belief<br/>85%"]
    B --> D["Decision<br/>Rollback"]
    E["Agent C<br/>New Evidence"] --> R["Bedrock<br/>Contradiction"]
    R --> T["Atomic Revision"]
    T --> B2["Belief<br/>15% / Revised"]
    B2 --> X["Blast Radius"]
    X --> D2["Decision<br/>Invalid"]
    D2 --> G["Action Guard"]
    G --> N["No stale execution"]
```

Demo sequence:

1. Agent A believes Deploy 742 caused the outage.
2. Agent B proposes a rollback dependent on that belief.
3. Agent C receives evidence that latency began before deployment.
4. Vector retrieval finds the relevant belief.
5. Bedrock performs the real contradiction judgment.
6. memBrain executes the revision transaction.
7. The dependent rollback becomes invalid.
8. The concurrency test demonstrates stale approval cannot silently win.
9. Agent A is terminated.
10. A successor reconstructs the corrected state.

## 19. Scope Guardrails

### Included

- One simulated infrastructure scenario.
- 2–3 agents.
- One primary contradiction.
- Explicit dependencies.
- One real concurrency test.
- Deterministic revision policy.
- Minimal UI.
- Agent termination/reconstruction demonstration.

### Excluded

- Probabilistic belief networks.
- Trust graphs.
- Large agent swarms.
- LLM-inferred dependency graphs.
- Multi-region failure simulation.
- Autonomous production remediation.

## 20. Priority Levels

### P0 — Must work

- Schema
- Vector candidate retrieval
- Bedrock contradiction judgment
- Revision transaction
- Dependency invalidation
- Decision approval guard
- Action execution guard
- Concurrency test
- Serialization retry handling

### P1 — Strong demo

- Managed MCP agent flow
- Blast-radius UI
- Revision timeline
- Agent termination/reconstruction
- Clean README and demo

### P2 — Optional

- Lambda/ECS deployment polish
- Advanced visualization
- Additional CockroachDB tools
- Larger agent count
- Multi-region scenarios

## 21. Eight-Day Plan

| Day | Goal |
|---|---|
| 1 | Cluster, MCP verification, repository foundation, migrations, Bedrock access |
| 2 | Direct SQL transaction layer, retry wrapper, revision/approval/action guards |
| 3 | Embeddings, vector search, Bedrock contract, MCP agent flow |
| 4 | Golden concurrent decision-vs-revision test |
| 5 | Blast radius, revision timeline, reincarnation |
| 6 | Minimal UI |
| 7 | Hardening and clean-checkout testing |
| 8 | README, architecture diagram, video, Devpost, final reproducibility test |

## 22. Technical Claims

We will claim:

- CockroachDB provides the durable transactional substrate for the shared world model.
- memBrain uses serializable transactions and application-level retry handling.
- Managed MCP provides agent-facing database integration.
- CockroachDB vector indexing provides semantic candidate retrieval without a separate vector database.
- memBrain combines semantic belief revision, explicit dependencies, and transactional action guards.

We will **not** claim that CockroachDB is the only database capable of transactions, that MCP itself provides the entire revision transaction, that vector similarity determines truth, or that Bedrock guarantees logically correct contradiction detection.

## 23. Final Thesis

> **memBrain maintains a shared, evolving world model for autonomous agents—where beliefs have evidence, decisions have dependencies, and concurrent agents cannot silently disagree about reality or execute actions whose epistemic prerequisites are no longer valid.**

## 24. Application Layer: Agentic Incident Response

The `membrain.agent` package is the first application layer built on top of the
memory primitives. It composes the existing components into one coherent
agent-facing operation, `analyze_incident(...)`, and performs **no direct SQL
mutation**: all state changes flow through the existing consistency kernels.

### 24.1 Workflow

```text
Evidence
  -> Validation
  -> Semantic retrieval          (create_belief_retriever, active-only)
  -> Candidate beliefs
  -> Evidence reasoning          (create_reasoning_client, GLM 4.7)
  -> Existing processing kernel  (process_evidence -> revise_belief)  OR
     establishment kernel        (establish_belief_generation)
  -> Decision impact             (get_belief_blast_radius)
  -> Action safety               (execute_action guard, blocked reporting)
  -> Structured incident result  (IncidentAnalysis)
```

### 24.2 Contradiction path

On a confirmed contradiction, the workflow reuses the existing
`process_evidence()` processing kernel. It injects the already-produced
`EvidenceAnalysisResult` (single retrieval/reasoning pass) so the kernel's
deterministic contradiction selection and revision-input construction are
reused verbatim — no second revision mechanism is introduced. `revise_belief()`
atomically revises the belief and invalidates dependent `approved` decisions.

### 24.3 Supersession path

Supporting evidence targeting a revised belief uses
`establish_belief_generation()` (§8). The caller explicitly references the
historical belief (`revised_belief_id`). Establishment inserts a new `active`
generation B2 (`supersedes_belief_id = B1`, confidence `0.85`) and attaches the
supporting evidence to B2. B1 stays `revised`, invalidated decisions stay
`invalid`, and B1's dependencies are never transferred to B2.

### 24.4 Action safety

The analysis inspects the blast radius, finds the actions attached to affected
decisions, and exercises the existing `execute_action()` guard only for actions
whose decision is not `approved` — so an analysis can never transition an
action to `executed`. Blocked actions are reported with the guard's reason.
Stale/invalid decisions therefore remain blocked.

### 24.5 Result model

`IncidentAnalysis` exposes: evidence content, source, `agent_id`, analysis
timestamp, candidate beliefs considered, evidence assessment, belief lifecycle
changes, affected decisions, action safety outcomes, the lifecycle-aware
blast-radius report, and a high-level `outcome`/status. No raw database tuples
are exposed.

### 24.6 Error model

Failures are typed and never silently converted into "no relevant beliefs":

- invalid input → `IncidentValidationError`
- retrieval unavailable → `IncidentRetrievalError`
- reasoning unavailable → `IncidentReasoningError`
- consistency/revision failure → `IncidentConsistencyError`
- decision lookup failure → `IncidentDecisionLookupError`
- action safety failure → `IncidentActionSafetyError`

Original domain errors are preserved on the exception (`original_error`).
