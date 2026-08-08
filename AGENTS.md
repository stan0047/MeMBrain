# memBrain — AGENTS.md

## Mission

memBrain is a distributed consistency layer for the beliefs, decisions, and actions of autonomous agents.

Read `docs/technical-design.md` before making architectural changes.

## Non-Negotiable Architecture Rules

1. Preserve the **Belief → Decision → Action** model.
2. Do not change transaction boundaries without explicit approval.
3. Consistency-critical operations must use real CockroachDB transactions.
4. Never claim independent MCP calls form one ACID transaction.
5. The Managed MCP Server is the agent-facing database interface.
6. A direct SQL connection may be used for authoritative multi-statement transactions against the same CockroachDB cluster.
7. Retry CockroachDB serialization failures by restarting the complete transaction from fresh canonical state.
8. Every concurrency-sensitive change requires a concurrency test.
9. Explicit dependencies are preferred over LLM-inferred dependencies.
10. Do not introduce probabilistic belief networks into the MVP.
11. Do not silently redesign the architecture.
12. Prefer small, testable changes over broad refactors.
13. Do not add frameworks or infrastructure without a concrete reason.
14. Never fabricate successful tests, API behavior, or database behavior.
15. Verify external APIs and tool capabilities before relying on them.

## Database Rules

- CockroachDB is the canonical source of truth.
- Vector search is for candidate retrieval, not truth determination.
- Bedrock does not directly mutate canonical state.
- Revision history must remain auditable.
- Dependencies must remain queryable after invalidation.
- Retryable transactions must restart from the beginning.
- Do not reuse stale application state after a transaction conflict.

## Agent/LLM Rules

- Keep the environment deterministic for the MVP.
- Keep the intelligence real.
- Do not hard-code the contradiction judgment merely to make the demo pass.
- Use structured Bedrock responses.
- Validate model responses before executing state changes.
- Do not let an LLM infer the dependency graph in the MVP.
- Do not introduce probabilistic confidence propagation unless explicitly approved.

## Testing Rules

Every database concurrency change should include a test using real database connections.

The golden invariant is:

> A revised belief must never leave a stale dependent decision silently actionable.

Tests should verify serialization conflicts, complete transaction retries, fresh-state re-reads, dependency invalidation, decision approval guards, and action execution guards.

## Scope Rules

The MVP does not include:

- trust graphs,
- large agent swarms,
- probabilistic belief networks,
- inferred dependency graphs,
- multi-region failure simulations,
- autonomous production remediation.

If a feature is not required for the core invariant or hackathon requirements, prefer leaving it out.

## Workflow

Before a substantial change:

1. Read the relevant design section.
2. Identify the invariant affected.
3. Identify the transaction boundary.
4. Write/update the test.
5. Implement the smallest change.
6. Run tests.
7. Inspect the diff.
8. Report what changed and why.

## Git Safety

- Never commit secrets.
- Never commit API keys.
- Never force-push unless explicitly instructed.
- Do not rewrite unrelated files.
- Keep commits focused when commits are requested.

## Naming

The project name is **memBrain**.

MEMBRANE is the former/internal project name.

Do not introduce competing product names.

## Final Rule

When uncertain about architecture, stop and ask for a decision rather than silently redesigning memBrain.
