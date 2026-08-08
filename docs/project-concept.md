# memBrain

> **A distributed consistency layer for what autonomous agents believe.**

**Former/internal name:** MEMBRANE

## Why memBrain?

AI agents are moving from isolated assistants toward autonomous workers that observe systems, make decisions, and act concurrently.

That creates a problem ordinary memory systems do not solve well:

> **What happens when multiple agents maintain different, incomplete, or contradictory views of the same changing world?**

Most agent memory systems focus on storing and retrieving conversations, facts, or embeddings. memBrain treats memory differently: as a **shared, evolving world model** whose state must remain coherent when agents revise beliefs and make decisions concurrently.

## The Problem: Multi-Agent Consistency

Consider three agents investigating a production incident:

1. Agent A observes an outage and forms the belief: **"Deploy 742 caused the outage."**
2. Agent B uses that belief to propose: **"Roll back Deploy 742."**
3. Agent C discovers new evidence: **"Latency began before Deploy 742 was deployed."**

The problem is no longer simple retrieval.

Agent C has changed the system's understanding of reality. What should happen to Agent B's decision?

A memory system that merely appends the new evidence can leave the system in a dangerous state:

```text
Belief:   Deploy 742 caused outage   <- revised
Decision: Roll back Deploy 742       <- still actionable
```

memBrain makes the relationship explicit:

```mermaid
flowchart LR
    B[Belief] -->|depends on| D[Decision]
    D --> A[Action]
    E[Contradicting Evidence] --> B
    B -->|revision| D
    D -->|invalidated| A
```

The goal is not merely to remember what happened. It is to ensure that **changes in what agents believe propagate safely into what they decide and do.**

## The Core Idea

memBrain stores four related concepts:

- **Beliefs** — propositions about the world, with confidence and provenance.
- **Evidence** — observations supporting or contradicting beliefs.
- **Decisions** — proposed or approved actions that explicitly depend on beliefs.
- **Actions** — executable consequences of decisions.

When evidence contradicts a belief, memBrain:

1. identifies the relevant belief,
2. evaluates the contradiction,
3. records the new evidence,
4. revises the belief,
5. records the revision history,
6. finds dependent decisions,
7. invalidates decisions whose prerequisites are no longer valid.

The database transaction is the consistency boundary.

## Belief → Decision → Action

```mermaid
flowchart TD
    E[Evidence] --> B[Belief]
    B --> D[Decision]
    D --> A[Action]
    E2[Contradicting Evidence] --> B
    B -->|revision| D
    D -->|invalid| A
```

The central invariants are:

> **Decision invariant:** no committed decision may remain actionable if a required belief was invalidated before the decision became actionable.

> **Execution invariant:** an action may transition to executed only when its decision is approved and all required beliefs are active at the execution validation point.

## Counterfactual Blast Radius

A belief can influence many decisions. When that belief changes, memBrain identifies the decisions affected by the change.

```text
Belief B17
"Deploy 742 caused outage"
        |
        +-- Decision D42: "Rollback Deploy 742"
        |
        +-- Decision D43: "Page deployment team"
```

If B17 is revised:

```text
B17 -> REVISED
D42 -> INVALID
D43 -> evaluated according to its dependencies
```

The MVP uses **explicit dependencies**, not LLM-inferred dependencies.

## Why CockroachDB?

CockroachDB is the authoritative state layer for memBrain.

### Distributed transactions

Belief revision can involve evidence, belief state, revision history, and dependent decisions. These changes need a coherent transaction boundary.

### Distributed vector indexing

New evidence needs to find semantically related beliefs. memBrain uses CockroachDB vector search for candidate retrieval without a separate vector database.

Vector search finds candidates. It does **not** determine truth.

### Managed MCP Server

Agents interact with CockroachDB through the Managed MCP Server for agent-facing database access and state inspection.

The MCP interface is deliberately separated from the authoritative multi-statement transaction layer. Consistency-critical transactions use a direct SQL connection to the same CockroachDB cluster when explicit transaction control is required.

## Why AWS?

AWS provides the agent reasoning and disposable compute environment.

- **Amazon Bedrock** — agent reasoning and embeddings.
- **AWS Lambda / Amazon ECS** — agent execution.

The architecture separates compute from memory:

```text
Agent compute
     |
     | ephemeral
     v
memBrain state
     |
     | durable
     v
CockroachDB
```

## Reincarnation Is a Proof, Not the Product

Agent termination is not the core innovation.

It demonstrates:

> **Compute is ephemeral. The shared model of reality is durable.**

A successor agent can reconstruct current beliefs, evidence, revisions, dependencies, and unresolved decisions from the canonical state.

## What Makes memBrain Different?

memBrain is not intended to be:

- a chatbot memory store,
- a generic RAG application,
- a vector database wrapper,
- a workflow checkpointing system,
- a probabilistic belief-convergence engine.

The central problem is **multi-agent consistency of an evolving world model**.

## MVP Scenario

The first implementation uses one controlled infrastructure scenario:

```text
Agent A
  |
  +-- observes outage
  +-- believes Deploy 742 caused it (0.85)
  |
Agent B
  |
  +-- proposes rollback
  |
Agent C
  |
  +-- finds evidence latency started before deployment
  |
  +-- Bedrock confirms contradiction
  |
memBrain transaction
  +-- records evidence
  +-- revises belief
  +-- records revision
  +-- invalidates dependent decision
```

The environment is deterministic for reproducibility.

The intelligence is real: the contradiction judgment is performed by Amazon Bedrock.

## Concurrency

Two agents may simultaneously act on or revise related state.

CockroachDB's serializable transaction model provides the consistency substrate. The application must correctly handle retryable serialization failures by restarting the complete transaction from fresh state.

The important invariant is:

```text
Concurrent agents
       |
       v
CockroachDB
       |
       +-- valid serialization A
       |
       +-- valid serialization B

Never:
       revised belief
             +
       silently actionable stale decision
```

## Scope

The MVP intentionally excludes:

- probabilistic belief networks,
- trust graphs,
- large agent swarms,
- inferred dependency graphs,
- multi-region failure simulations,
- autonomous production remediation.

The goal is to make one consistency mechanism **real, testable, and demonstrable** rather than building many shallow features.

## Hackathon Thesis

> **memBrain gives autonomous agents a shared world model that can change safely.**

Agents do not merely remember.

They:

**observe → believe → decide → act**

And when evidence changes reality:

**revise → propagate → prevent stale action**
