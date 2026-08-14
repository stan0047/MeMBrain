import { useCallback, useEffect, useMemo, useState } from 'react'
import { api } from '../lib/api.js'
import buildGraph from '../lib/graph.js'
import { formatDate, formatConfidence } from '../lib/format.js'

function decisionPill(status) {
  const map = { approved: 'success', invalid: 'danger', proposed: 'neutral', executed: 'neutral' }
  return <span className={`pill pill-${map[status] || 'neutral'}`}>{status}</span>
}

function Timeline({ beliefId }) {
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    setData(null)
    setError(null)
    api
      .timeline(beliefId)
      .then(setData)
      .catch((e) => setError(e.message))
  }, [beliefId])

  if (error) return <div className="error-box">{error}</div>
  if (!data) return <div className="loading"><span className="spinner" /> Loading timeline…</div>

  return (
    <div className="card">
      <h3 className="card-title" style={{ marginBottom: 16 }}>Lifecycle timeline</h3>
      <ul className="timeline">
        {(data.events || []).map((ev, i) => (
          <li key={i} className="timeline-item done">
            <span className="timeline-dot" />
            <div className="timeline-label">{ev.label}</div>
            <div className="timeline-sub mono">{formatDate(ev.at)}</div>
            {ev.detail && <div className="timeline-detail">{ev.detail}</div>}
            {ev.new_status && (
              <div className="timeline-detail">
                {ev.previous_status || ''} → {ev.new_status}
                {(ev.previous_confidence !== undefined) && ` (${formatConfidence(ev.previous_confidence)} → ${formatConfidence(ev.new_confidence)})`}
              </div>
            )}
            {ev.supports !== undefined && (
              <div className="timeline-detail">Evidence {ev.supports ? 'supports' : 'contradicts'} · {ev.source}</div>
            )}
          </li>
        ))}
      </ul>
    </div>
  )
}

function BlastTree({ beliefId, actionList = [] }) {
  const [report, setReport] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    setReport(null)
    setError(null)
    api
      .blastRadius(beliefId)
      .then(setReport)
      .catch((e) => setError(e.message))
  }, [beliefId])

  if (error) return <div className="error-box">{error}</div>
  if (!report) return <div className="loading"><span className="spinner" /> Computing blast radius…</div>

  const countBeliefs = 1 + (report.superseding_generations || []).length
  const dependents = report.dependents || []
  const affectedDecisions = new Set(dependents.map((d) => d.decision_id)).size

  return (
    <div className="card">
      <div className="card-title" style={{ marginBottom: 12 }}>
        Blast radius for belief {report.belief_id.slice(0, 8)}
      </div>
      <div style={{ display: 'flex', gap: 16, flexWrap: 'wrap', marginBottom: 16 }}>
        <span className="pill pill-neutral">{countBeliefs} belief{countBeliefs !== 1 ? 's' : ''}</span>
        <span className="pill pill-neutral">{affectedDecisions} decision{affectedDecisions !== 1 ? 's' : ''}</span>
        <span className="pill pill-neutral">{dependents.length} impact{/* record */}</span>
      </div>

      <div className="mono" style={{ fontSize: 13, lineHeight: 1.9 }}>
        <div>BELIEF {report.belief_id.slice(0, 8)} · {report.belief_status?.toUpperCase()}</div>
        {(report.superseding_generations || []).map((g) => (
          <div key={g.belief_id} style={{ paddingLeft: 20 }}>
            └── SUPERSEDING GEN {g.belief_id.slice(0, 8)} · {g.status.toUpperCase()} · {formatConfidence(g.confidence)}
          </div>
        ))}
        {dependents.map((d) => (
          <div key={d.decision_id} style={{ paddingLeft: 20 }}>
            ├── DECISION {d.decision_id.slice(0, 8)} · {d.decision_state.toUpperCase()} — {d.decision_statement}
            {d.is_historically_affected ? '' : ' (affected)'}
          </div>
        ))}
        {dependents.map((d) => {
          const action = actionList.find((a) => a.decision_id === d.decision_id)
          return (
            <div key={`a-${d.decision_id}`} style={{ paddingLeft: 40 }}>
              └── ACTION {action?.execution_ref || d.decision_id.slice(0, 8)} · {d.is_executed ? 'EXECUTED' : 'BLOCKED'}
            </div>
          )
        })}
        {(report.superseding_generations || []).map((g) => (
          <div key={`dep-${g.belief_id}`} style={{ paddingLeft: 20 }}>
            └── {g.belief_id.slice(0, 8)} inherits {g.status === 'active' ? '0 inherited dependencies' : '—'}
          </div>
        ))}
      </div>

      {report.belief_status === 'revised' && (
        <div className="callout callout-warning" style={{ marginTop: 16 }}>
          This belief is revised. Decisions that depended on it are invalidated and
          must not be silently re-approved. Superseding generations do not inherit
          its dependencies.
        </div>
      )}
    </div>
  )
}

export default function BlastRadius() {
  const [memoryMap, setMemoryMap] = useState(null)
  const [error, setError] = useState(null)
  const [beliefId, setBeliefId] = useState(null)

  const load = useCallback(() => {
    setError(null)
    api
      .memoryMap()
      .then((m) => {
        setMemoryMap(m)
        const revised = (m.beliefs || []).find((b) => b.status === 'revised') || (m.beliefs || [])[0]
        setBeliefId((prev) => prev || (revised ? revised.id : null))
      })
      .catch((e) => setError(e.message))
  }, [])

  useEffect(load, [load])

  const beliefs = useMemo(() => (memoryMap ? buildGraph(memoryMap).nodes.filter((n) => n.type === 'belief') : []), [memoryMap])

  return (
    <section className="section">
      <div className="section-head">
        <h2 className="section-title">Blast Radius</h2>
        <p className="section-sub">
          Select a belief to see the decisions and actions it affects — across its
          full supersession lineage. The dependency graph is real: counterfactual
          blast radius is computed from CockroachDB dependencies.
        </p>
      </div>

      {error && <div className="error-box" style={{ marginBottom: 16 }}>{error}</div>}

      <div className="card" style={{ marginBottom: 20 }}>
        <label className="field-label" htmlFor="belief-select">Belief</label>
        <select
          id="belief-select"
          className="select-input"
          value={beliefId || ''}
          onChange={(e) => setBeliefId(e.target.value)}
        >
          {beliefs.map((b) => (
            <option key={b.id} value={b.id}>
              {b.label.slice(0, 70)} — {b.status.toUpperCase()}
            </option>
          ))}
        </select>
      </div>

      {beliefId && (
        <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1.4fr) minmax(0, 1fr)', gap: 20 }}>
          <BlastTree beliefId={beliefId} actionList={memoryMap?.actions || []} />
          <Timeline beliefId={beliefId} />
        </div>
      )}

      {!memoryMap && !error && (
        <div className="loading"><span className="spinner" /> Loading…</div>
      )}
    </section>
  )
}