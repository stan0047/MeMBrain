import { useEffect, useMemo, useState } from 'react'
import { api } from '../lib/api.js'
import buildGraph, { summarize } from '../lib/graph.js'

const TABLE_DESCRIPTIONS = {
  Beliefs: 'Canonical epistemic state. Each belief carries a statement, confidence, status (active/revised), version, embedding, and optional supersession lineage.',
  Evidence: 'Provenance-preserving observations attached to a belief with a supports/contradicts flag.',
  Decisions: 'Proposed or approved actions that explicitly depend on beliefs. State machine: proposed → approved → executed, or → invalid.',
  Dependencies: 'Explicit belief → decision links. The basis of counterfactual blast radius. Never reattached on supersession.',
  Actions: 'Executable consequences of decisions, guarded by the consistency kernel. Only a pending action for an approved decision may execute.',
  'Belief revisions': 'Immutable audit trail of every belief state change, including the evidence that caused it.',
  'Vector embeddings': 'VECTOR(1024) stored in CockroachDB with a cosine vector index. Voyage voyage-4-lite produces the embeddings; similarity search is candidate retrieval only — never truth.',
}

function tableRowCount(table) {
  switch (table) {
    case 'Beliefs':
      return 'beliefs'
    case 'Evidence':
      return 'evidence'
    case 'Decisions':
      return 'decisions'
    case 'Dependencies':
      return 'dependencies'
    case 'Actions':
      return 'actions'
    case 'Belief revisions':
      return 'revisions'
    default:
      return null
  }
}

export default function System() {
  const [memoryMap, setMemoryMap] = useState(null)
  const [status, setStatus] = useState(null)
  const [mcp, setMcp] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    Promise.all([api.memoryMap(), api.status(), api.mcpStatus()])
      .then(([m, s, mc]) => {
        setMemoryMap(m)
        setStatus(s)
        setMcp(mc)
      })
      .catch((e) => setError(e.message))
  }, [])

  const summary = useMemo(() => (memoryMap ? summarize(memoryMap) : null), [memoryMap])

  const tables = [
    'Beliefs',
    'Evidence',
    'Decisions',
    'Dependencies',
    'Actions',
    'Belief revisions',
    'Vector embeddings',
  ]

  return (
    <section className="section">
      <div className="section-head">
        <h2 className="section-title">System</h2>
        <p className="section-sub">
          How memBrain stores and protects agentic memory. All counts below come
          from the live read-only memory-map endpoint.
        </p>
      </div>

      {error && <div className="error-box" style={{ marginBottom: 16 }}>{error}</div>}

      {!memoryMap && !error && (
        <div className="loading"><span className="spinner" /> Loading system state…</div>
      )}

      {memoryMap && summary && (
        <>
          <div className="card" style={{ marginBottom: 20 }}>
            <h3 className="card-title" style={{ marginBottom: 12 }}>Live components</h3>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 12 }}>
              <div className="callout callout-info">
                <strong>CockroachDB</strong>
                <div style={{ marginTop: 4 }}>{status ? (status.database.ok ? 'Connected (live SELECT 1).' : `Unreachable: ${status.database.detail}`) : 'Checking…'}</div>
              </div>
              <div className="callout callout-info">
                <strong>Voyage embeddings</strong>
                <div style={{ marginTop: 4 }}>{status ? (status.embeddings.configured ? `Configured (${status.embeddings.provider}).` : `Not configured: ${status.embeddings.detail}`) : 'Checking…'}</div>
              </div>
              <div className="callout callout-info">
                <strong>Bedrock reasoning</strong>
                <div style={{ marginTop: 4 }}>{status ? (status.reasoning.configured ? `Configured (${status.reasoning.model}).` : `Not configured: ${status.reasoning.detail}`) : 'Checking…'}</div>
              </div>
            </div>
            <div style={{ marginTop: 16, display: 'flex', gap: 12, flexWrap: 'wrap' }}>
              <span className="pill pill-neutral">{summary.beliefs} beliefs</span>
              <span className="pill pill-success">{summary.active} active</span>
              <span className="pill pill-warning">{summary.revised} revised</span>
              <span className="pill pill-neutral">{summary.decisions} decisions</span>
              <span className="pill pill-neutral">{summary.actions} actions</span>
              <span className="pill pill-neutral">{summary.evidence} evidence records</span>
            </div>
          </div>

          <div className="card" style={{ marginBottom: 20 }}>
            <h3 className="card-title" style={{ marginBottom: 12 }}>CockroachDB platform</h3>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 12 }}>
              <div className="callout callout-info">
                <strong>Distributed Vector Index ✓</strong>
                <div style={{ marginTop: 4 }}>
                  VECTOR(1024) + cosine vector index in CockroachDB. Vector search
                  is candidate retrieval only — never truth.
                </div>
              </div>
              <div className="callout callout-info">
                <strong>Managed MCP {mcp ? (mcp.connected ? '✓' : '—') : ''}</strong>
                <div style={{ marginTop: 4 }}>
                  {mcp
                    ? mcp.connected
                      ? `Connected · Read-only (${mcp.server})`
                      : `Configured but unreachable: ${mcp.detail || 'no connection'}`
                    : 'Checking…'}
                </div>
                <div style={{ marginTop: 4, color: 'var(--text-secondary)', fontSize: '0.85em' }}>
                  Official CockroachDB Cloud Managed MCP server, read-only inspection only.
                </div>
              </div>
              <div className="callout callout-info">
                <strong>Transactional Memory ✓</strong>
                <div style={{ marginTop: 4 }}>
                  Belief revision, decision invalidation and action guards run in
                  real CockroachDB transactions.
                </div>
              </div>
            </div>
          </div>

          <div className="card" style={{ marginBottom: 20 }}>
            <h3 className="card-title" style={{ marginBottom: 16 }}>CockroachDB memory</h3>
            <table className="table">
              <thead>
                <tr>
                  <th>Table</th>
                  <th>Purpose</th>
                  <th>Rows</th>
                </tr>
              </thead>
              <tbody>
                {tables.map((t) => {
                  const key = tableRowCount(t)
                  const count = key === 'revisions'
                    ? (memoryMap.revision_count ?? 0)
                    : key
                      ? (memoryMap[key] || []).length
                      : '—'
                  return (
                    <tr key={t}>
                      <td><span className="mono">{t}</span></td>
                      <td style={{ color: 'var(--text-secondary)' }}>{TABLE_DESCRIPTIONS[t]}</td>
                      <td>{count}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>

          <div className="card" style={{ marginBottom: 20 }}>
            <h3 className="card-title" style={{ marginBottom: 16 }}>Vector search pipeline</h3>
            <div className="callout callout-info">
              <div className="mono" style={{ lineHeight: 2 }}>
                VOYAGE voyage-4-lite → CockroachDB VECTOR(1024) → cosine vector index → semantic retrieval
              </div>
              <div style={{ marginTop: 8 }}>
                Vector search is candidate retrieval only. It never determines
                truth — contradiction judgment and confidence changes are made by
                the reasoning layer and committed in real CockroachDB transactions.
              </div>
            </div>
          </div>

          <div className="card">
            <h3 className="card-title" style={{ marginBottom: 16 }}>Transactional memory</h3>
            <div className="feature-grid" style={{ paddingBottom: 0 }}>
              <div className="feature-card">
                <div className="feature-title">Evidence → Belief revision</div>
                <div className="feature-text">
                  Contradicting evidence revises an active belief into a revised
                  state inside a single CockroachDB transaction.
                </div>
              </div>
              <div className="feature-card">
                <div className="feature-title">Decision invalidation</div>
                <div className="feature-text">
                  Dependent decisions are invalidated in the same transaction, so a
                  revised belief never leaves a stale decision silently actionable.
                </div>
              </div>
              <div className="feature-card">
                <div className="feature-title">Action safety</div>
                <div className="feature-text">
                  Execution guards re-verify decision status and dependency belief
                  state under lock within the transaction. No bypass is possible.
                </div>
              </div>
            </div>
          </div>
        </>
      )}
    </section>
  )
}