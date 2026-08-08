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
| Repository foundation | 🚧 |
| CockroachDB schema | Planned |
| Transaction layer | Planned |
| Vector retrieval | Planned |
| Bedrock reasoning | Planned |
| Concurrency test | Planned |
| Blast Radius UI | Planned |
| Agent reincarnation demo | Planned |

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

## Hackathon Context

memBrain is being developed for the **CockroachDB × AWS Hackathon — Build with Agentic Memory**.

The project uses CockroachDB as its persistent memory substrate and AWS for agent reasoning/execution.

## License

Licensed under the [Apache License 2.0](LICENSE).
