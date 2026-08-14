import { useEffect, useState } from 'react'
import { api } from '../lib/api.js'

function StatusDot({ label, ok, detail }) {
  return (
    <span className="status-item" title={detail || undefined}>
      <span className={`dot ${ok ? 'dot-ok' : 'dot-err'}`} />
      <span className="status-label">{label}</span>
    </span>
  )
}

function Hero({ onNavigate, health }) {
  const [status, setStatus] = useState(null)
  const [mcp, setMcp] = useState(null)

  useEffect(() => {
    api
      .status()
      .then(setStatus)
      .catch(() => setStatus(null))
    api
      .mcpStatus()
      .then(setMcp)
      .catch(() => setMcp(null))
  }, [])

  return (
    <>
      <section className="hero">
        <div className="hero-eyebrow">
          <span className="dot dot-ok" />
          Live demo · Belief → Decision → Action
        </div>
        <h1 className="hero-title">
          Memory that knows <em>when it was wrong.</em>
        </h1>
        <p className="hero-sub">
          memBrain is a distributed consistency layer for autonomous agents. Every
          belief is revocable, every decision is auditable, and every action is
          guarded — so a change of mind never leaves a stale decision silently
          actionable.
        </p>
        <div className="hero-actions">
          <button className="btn btn-primary btn-lg" onClick={() => onNavigate('incident')}>
            Run Incident
          </button>
          <button className="btn btn-ghost btn-lg" onClick={() => onNavigate('memory-map')}>
            Explore Memory
          </button>
        </div>
        <div className="hero-status">
          <div className="status-bar">
            <StatusDot
              label="CockroachDB"
              ok={status ? status.database.ok : false}
              detail={status ? `Live health check: ${status.database.detail || 'ok'}` : 'Checking…'}
            />
            <StatusDot
              label="Voyage"
              ok={status ? status.embeddings.configured : false}
              detail={
                status
                  ? `Embeddings: ${status.embeddings.provider} (${status.embeddings.configured ? 'configured' : 'not configured'})`
                  : 'Checking…'
              }
            />
            <StatusDot
              label="Bedrock"
              ok={status ? status.reasoning.configured : false}
              detail={status ? `Reasoning: ${status.reasoning.model} (${status.reasoning.configured ? 'configured' : 'not configured'})` : 'Checking…'}
            />
            <StatusDot
              label="MCP"
              ok={mcp ? mcp.connected : false}
              detail={mcp ? `CockroachDB Managed MCP: ${mcp.connected ? 'Connected · Read-only' : mcp.detail || 'unreachable'}` : 'Checking…'}
            />
            <StatusDot
              label="API"
              ok={health ? health.status === 'ok' : false}
              detail={health ? `Service: ${health.service}` : 'Unreachable'}
            />
          </div>
        </div>
      </section>

      <section className="feature-grid">
        <div className="feature-card">
          <div className="feature-icon">◉</div>
          <div className="feature-title">Revision, not deletion</div>
          <div className="feature-text">
            Contradicting evidence revises an active belief into a REVISED state.
            Historical memory is preserved and auditable — nothing is silently erased.
          </div>
        </div>
        <div className="feature-card">
          <div className="feature-icon">⌁</div>
          <div className="feature-title">Dependency invalidation</div>
          <div className="feature-text">
            Decisions that depend on a revised belief are invalidated. A stale
            decision is never left silently actionable.
          </div>
        </div>
        <div className="feature-card">
          <div className="feature-icon">⊘</div>
          <div className="feature-title">Action safety guard</div>
          <div className="feature-text">
            Executing an action for an invalidated decision is blocked by the
            consistency kernel. The guard is enforced in real CockroachDB
            transactions.
          </div>
        </div>
        <div className="feature-card">
          <div className="feature-icon">✦</div>
          <div className="feature-title">Supersession lineage</div>
          <div className="feature-text">
            Supporting evidence establishes a new active generation that
            supersedes a revised belief — without re-approving stale decisions.
          </div>
        </div>
      </section>
    </>
  )
}

export default Hero