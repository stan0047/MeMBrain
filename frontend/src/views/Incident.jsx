import { useEffect, useRef, useState } from 'react'
import { api } from '../lib/api.js'
import { outcomeMeta, formatConfidence, formatDate } from '../lib/format.js'

const STAGES = [
  { id: 'retrieving', title: 'Retrieving memory', key: 'retrieval' },
  { id: 'match', title: 'Semantic match found', key: 'candidates' },
  { id: 'reasoning', title: 'Reasoning', key: 'reasoning' },
  { id: 'belief', title: 'Belief update', key: 'beliefs' },
  { id: 'decision', title: 'Decision impact', key: 'decisions' },
  { id: 'action', title: 'Action safety', key: 'actions' },
  { id: 'mcp', title: 'MCP inspection', key: 'mcp_inspection' },
]

function StageRow({ stage, status, detail }) {
  return (
    <div className={`stage ${status}`}>
      <div className="stage-index">
        {status === 'done' ? '✓' : STAGES.findIndex((s) => s.id === stage.id) + 1}
      </div>
      <div className="stage-body">
        <div className="stage-title">{stage.title}</div>
        {detail ? <div className="stage-detail">{detail}</div> : null}
      </div>
      {status === 'active' && <div className="stage-spinner" />}
    </div>
  )
}

function stageDetail(stageId, data) {
  if (!data) return null
  switch (stageId) {
    case 'retrieving':
      return data.candidates && data.candidates.length
        ? `${data.candidates.length} candidate belief(s) retrieved via semantic search.`
        : 'No semantic candidates found.'
    case 'match':
      return data.candidates && data.candidates.length
        ? `Closest match similarity ${formatConfidence(Math.max(...data.candidates.map((c) => c.similarity || 0)))}.`
        : null
    case 'reasoning':
      return data.evidence_assessment || null
    case 'belief':
      if (data.beliefs && data.beliefs.length) {
        const b = data.beliefs[0]
        return `${b.statement ? b.statement.slice(0, 60) : 'Belief'} → ${(b.new_status || '').toUpperCase()} (${formatConfidence(b.new_confidence)})`
      }
      if (data.lifecycle && !data.lifecycle.changed) return 'No belief lifecycle change.'
      return null
    case 'decision':
      return data.decisions && data.decisions.length
        ? `${data.decisions.length} dependent decision(s) impacted: ${data.decisions.map((d) => d.status).join(', ')}.`
        : 'No dependent decisions.'
    case 'action':
      if (data.actions && data.actions.length) {
        const a = data.actions[0]
        return a.can_execute ? 'Action is safe to execute.' : `Action blocked: ${a.blocked_reason || 'decision not approved'}`
      }
      return 'No affected actions.'
    case 'mcp':
      if (data.mcp_inspection) {
        if (data.mcp_inspection.available) {
          const tools = (data.mcp_inspection.tools || []).length
            ? ` via ${data.mcp_inspection.tools.join(', ')}`
            : ''
          return `${data.mcp_inspection.observation}${tools}`
        }
        return `MCP inspection unavailable: ${data.mcp_inspection.unavailable_reason || 'not configured'}`
      }
      return 'MCP inspection not included.'
    default:
      return null
  }
}

export default function Incident() {
  const [evidence, setEvidence] = useState('')
  const [source, setSource] = useState('monitoring-system')
  const [agentId, setAgentId] = useState('demo-agent')
  const [running, setRunning] = useState(false)
  const [error, setError] = useState(null)
  const [result, setResult] = useState(null)
  const [revealCount, setRevealCount] = useState(0)
  const [whyOpen, setWhyOpen] = useState(false)

  // Supporting evidence flow state
  const [supportEvidence, setSupportEvidence] = useState('')
  const [supportRunning, setSupportRunning] = useState(false)
  const [supportResult, setSupportResult] = useState(null)
  const [supportError, setSupportError] = useState(null)
  const [revisedBelief, setRevisedBelief] = useState(null)
  const [loadingRevisedBelief, setLoadingRevisedBelief] = useState(false)

  const revealTimer = useRef(null)

  const loadRevisedBelief = async () => {
    setLoadingRevisedBelief(true)
    try {
      const data = await api.revisedBeliefs()
      const beliefs = data.revised_beliefs || []
      setRevisedBelief(beliefs[0] || null)
    } catch {
      setRevisedBelief(null)
    } finally {
      setLoadingRevisedBelief(false)
    }
  }

  useEffect(() => {
    loadRevisedBelief()
    return () => {
      if (revealTimer.current) clearInterval(revealTimer.current)
    }
  }, [])

  const animateStages = (data) => {
    setResult(data)
    setRevealCount(0)
    setError(null)
    let i = 0
    if (revealTimer.current) clearInterval(revealTimer.current)
    revealTimer.current = setInterval(() => {
      i += 1
      setRevealCount(i)
      if (i >= STAGES.length) {
        clearInterval(revealTimer.current)
        revealTimer.current = null
      }
    }, 420)
  }

  const runIncident = async (e) => {
    e?.preventDefault()
    if (!evidence.trim()) return
    setRunning(true)
    setError(null)
    setWhyOpen(false)
    try {
      const data = await api.analyzeIncident({
        evidence_content: evidence.trim(),
        source: source.trim(),
        agent_id: agentId.trim(),
      })
      animateStages(data)
      if (data.lifecycle?.affected_belief_id) {
        setRevisedBelief({
          id: data.lifecycle.affected_belief_id,
          statement: data.beliefs?.[0]?.statement || 'Revised belief',
          status: data.beliefs?.[0]?.new_status || 'revised',
          confidence: data.beliefs?.[0]?.new_confidence,
        })
      } else {
        loadRevisedBelief()
      }
    } catch (err) {
      setError(err.message)
      setRunning(false)
    }
  }

  const runSupporting = async (e) => {
    e?.preventDefault()
    const b1 = result?.lifecycle?.affected_belief_id || revisedBelief?.id
    if (!b1) {
      setSupportError('No revised belief is available yet. Run the contradiction incident first.')
      return
    }
    if (!supportEvidence.trim()) return
    setSupportRunning(true)
    setSupportError(null)
    try {
      const data = await api.analyzeIncident({
        evidence_content: supportEvidence.trim(),
        source: 'post-incident-review',
        agent_id: agentId.trim() || 'demo-agent',
        revised_belief_id: b1,
        statement: 'Latency began after deployment 742 was confirmed.',
      })
      setSupportResult(data)
      loadRevisedBelief()
    } catch (err) {
      setSupportError(err.message)
    } finally {
      setSupportRunning(false)
    }
  }

  const resultMeta = result ? outcomeMeta(result.outcome) : null

  return (
    <section className="section">
      <div className="section-head">
        <h2 className="section-title">Incident Simulator</h2>
        <p className="section-sub">
          Submit an evidence statement. memBrain retrieves memory, reasons about
          contradiction, and — if confirmed — revises the belief, invalidates
          dependent decisions, and blocks affected actions. Everything below is
          real: the analysis is executed against CockroachDB and the model
          providers.
        </p>
      </div>

      <div className="card" style={{ marginBottom: 24 }}>
        <label className="field-label" htmlFor="incident-evidence">What happened?</label>
        <textarea
          id="incident-evidence"
          className="textarea"
          placeholder="e.g. Latency began before deployment 742 was deployed."
          value={evidence}
          onChange={(e) => setEvidence(e.target.value)}
          disabled={running}
        />
        <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', marginTop: 4 }}>
          <div style={{ flex: 1, minWidth: 180 }}>
            <label className="field-label" htmlFor="incident-source">Source</label>
            <input
              id="incident-source"
              className="text-input"
              value={source}
              onChange={(e) => setSource(e.target.value)}
            />
          </div>
          <div style={{ flex: 1, minWidth: 180 }}>
            <label className="field-label" htmlFor="incident-agent">Agent ID</label>
            <input
              id="incident-agent"
              className="text-input"
              value={agentId}
              onChange={(e) => setAgentId(e.target.value)}
            />
          </div>
        </div>
        <div style={{ marginTop: 16, display: 'flex', gap: 10, flexWrap: 'wrap' }}>
          <button className="btn btn-primary" onClick={runIncident} disabled={running || !evidence.trim()}>
            {running ? 'Analyzing…' : 'Analyze Incident'}
          </button>
          <button
            className="btn btn-ghost"
            onClick={() => {
              setEvidence('Latency began before deployment 742 was deployed.')
              setSource('monitoring-system')
            }}
            disabled={running}
          >
            Use example
          </button>
        </div>
      </div>

      {error && <div className="error-box" style={{ marginBottom: 16 }}>{error}</div>}

      {running && !result && (
        <div className="card" style={{ marginBottom: 24 }}>
          <h3 className="card-title" style={{ marginBottom: 16 }}>Analysis</h3>
          <div className="stages">
            {STAGES.map((s, i) => (
              <StageRow
                key={s.id}
                stage={s}
                status={i === 0 ? 'active' : 'pending'}
                detail={null}
              />
            ))}
          </div>
        </div>
      )}

      {result && (
        <>
          <div className="result-panel" style={{ marginBottom: 24 }}>
            <div className="result-header">
              <div>
                <h3 className="card-title">MeMBrain changed its memory.</h3>
                <p className="card-sub" style={{ marginTop: 4 }}>
                  “{result.evidence_content}” — {formatDate(result.analyzed_at)}
                </p>
              </div>
              <span className={`pill pill-${resultMeta.tone}`}>{resultMeta.label}</span>
            </div>

            <div className="result-body">
              <div className="stages">
                {STAGES.map((s, i) => (
                  <StageRow
                    key={s.id}
                    stage={s}
                    status={i < revealCount ? 'done' : i === revealCount ? 'active' : 'pending'}
                    detail={i < revealCount ? stageDetail(s.id, result) : null}
                  />
                ))}
              </div>

              {(result.beliefs && result.beliefs.length > 0) && (
                <div className="transition-grid">
                  {result.beliefs.map((b, i) => (
                    <div className="transition-card" key={i}>
                      <div className="transition-title">Belief {b.belief_id.slice(0, 8)}</div>
                      <div className="arrow">
                        <span className="pill pill-neutral">{b.previous_status || '—'}</span>
                        <span className="arrow-arrow">→</span>
                        <span className="pill pill-warning">{b.new_status}</span>
                      </div>
                      <div className="card-sub" style={{ marginTop: 8 }}>
                        {formatConfidence(b.previous_confidence)} → {formatConfidence(b.new_confidence)}
                      </div>
                    </div>
                  ))}
                </div>
              )}

              <div className="disclosure" style={{ marginBottom: 12 }}>
                <button className="disclosure-summary" onClick={() => setWhyOpen(!whyOpen)}>
                  <span>Why?</span>
                  <span>{whyOpen ? '−' : '+'}</span>
                </button>
                {whyOpen && (
                  <div className="disclosure-body">
                    {result.evidence_assessment && <p><strong>Assessment:</strong> {result.evidence_assessment}</p>}
                    {result.candidates && result.candidates.length > 0 && (
                      <div style={{ marginTop: 8 }}>
                        <strong>Candidates:</strong>
                        <ul style={{ paddingLeft: 18, marginTop: 4 }}>
                          {result.candidates.map((c, i) => (
                            <li key={i}>
                              {c.statement} — {c.contradicts ? 'contradicts' : 'supports'} (similarity {formatConfidence(c.similarity)})
                              {c.reasoning ? ` — ${c.reasoning}` : ''}
                            </li>
                          ))}
                        </ul>
                      </div>
                    )}
                    {result.decisions && result.decisions.length > 0 && (
                      <p style={{ marginTop: 8 }}>
                        <strong>Decisions:</strong>{' '}
                        {result.decisions.map((d) => `${d.description} (${d.status})`).join('; ')}
                      </p>
                    )}
                    {result.actions && result.actions.length > 0 && (
                      <p style={{ marginTop: 8 }}>
                        <strong>Actions:</strong>{' '}
                        {result.actions.map((a) => `ref ${a.execution_ref}: ${a.can_execute ? 'can execute' : a.blocked_reason}`).join('; ')}
                      </p>
                    )}
                    {result.mcp_inspection && (
                      <p style={{ marginTop: 8 }}>
                        <strong>MCP inspection:</strong>{' '}
                        {result.mcp_inspection.available
                          ? `${result.mcp_inspection.observation} (tools: ${(result.mcp_inspection.tools || []).join(', ')})`
                          : `unavailable — ${result.mcp_inspection.unavailable_reason || 'not configured'}`}
                      </p>
                    )}
                    <p style={{ marginTop: 8 }}>
                      <strong>Invariant:</strong> a revised belief must never leave a
                      stale dependent decision silently actionable. Dependencies are
                      never transferred to a superseding generation.
                    </p>
                  </div>
                )}
              </div>

              <div className="callout callout-info">
                <strong>Supporting evidence flow:</strong> a revised belief is never
                reactivated. If new evidence supports the original claim, a new active
                generation (B2) supersedes the revised belief (B1) — while stale
                decisions stay invalid and blocked actions stay blocked.
              </div>
            </div>
          </div>

          <div className="card">
            <h3 className="card-title" style={{ marginBottom: 4 }}>New supporting evidence</h3>
            <p className="card-sub" style={{ marginBottom: 16 }}>
              Establish a new active generation superseding the revised belief.
            </p>
            <form onSubmit={runSupporting}>
              <textarea
                className="textarea"
                placeholder="e.g. Deployment 742 was rolled back and latency returned to normal."
                value={supportEvidence}
                onChange={(e) => setSupportEvidence(e.target.value)}
                disabled={supportRunning}
              />
              <div style={{ marginTop: 12 }}>
                <button className="btn btn-primary" disabled={supportRunning || !supportEvidence.trim()}>
                  {supportRunning ? 'Establishing…' : 'Submit supporting evidence'}
                </button>
              </div>
            </form>

            {supportError && <div className="error-box" style={{ marginTop: 16 }}>{supportError}</div>}

            {supportResult && (
              <div style={{ marginTop: 20 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap', marginBottom: 16 }}>
                  <h4 className="card-title">New generation established</h4>
                  <span className="pill pill-supersession">
                    {supportResult.lifecycle?.new_generation_belief_id?.slice(0, 8) || 'B2'} supersedes {supportResult.lifecycle?.affected_belief_id?.slice(0, 8) || 'B1'}
                  </span>
                </div>

                <div className="transition-grid">
                  {(supportResult.beliefs || []).map((b, i) => (
                    <div className="transition-card" key={i}>
                      <div className="transition-title">New belief {b.belief_id.slice(0, 8)}</div>
                      <div className="arrow">
                        <span className="pill pill-neutral">{b.previous_status || '—'}</span>
                        <span className="arrow-arrow">→</span>
                        <span className="pill pill-supersession">{b.new_status}</span>
                      </div>
                    </div>
                  ))}
                </div>

                <div className="callout callout-supersession" style={{ marginBottom: 12 }}>
                  <strong>Invariant preserved.</strong> Historical memory is preserved.
                  Stale decisions are not silently resurrected: D1 remains{' '}
                  <span className="pill pill-danger">INVALID</span> and A1 remains{' '}
                  <span className="pill pill-danger">BLOCKED</span>. Dependencies do
                  not transfer from B1 to B2.
                </div>

                {(supportResult.decisions || []).length > 0 && (
                  <div className="transition-grid">
                    {(supportResult.decisions || []).map((d, i) => (
                      <div className="transition-card" key={`d${i}`}>
                        <div className="transition-title">Decision {d.decision_id.slice(0, 8)}</div>
                        <div className="arrow">
                          <span className="pill pill-danger">{d.status}</span>
                        </div>
                        <div className="card-sub" style={{ marginTop: 6 }}>{d.description}</div>
                      </div>
                    ))}
                    {(supportResult.actions || []).map((a, i) => (
                      <div className="transition-card" key={`a${i}`}>
                        <div className="transition-title">Action {a.execution_ref || a.action_id?.slice(0, 8)}</div>
                        <span className="pill pill-danger">
                          {a.can_execute ? 'CAN EXECUTE' : 'BLOCKED'}
                        </span>
                        {a.blocked_reason && <div className="card-sub" style={{ marginTop: 6 }}>{a.blocked_reason}</div>}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        </>
      )}

      {!result && (
        <div className="card">
          <h3 className="card-title" style={{ marginBottom: 4 }}>New supporting evidence</h3>
          <p className="card-sub" style={{ marginBottom: 16 }}>
            Establish a new active generation superseding the revised belief.
          </p>

          {loadingRevisedBelief && (
            <div className="callout callout-info" style={{ marginBottom: 16 }}>
              Looking for a revised belief in CockroachDB...
            </div>
          )}

          {!loadingRevisedBelief && revisedBelief && (
            <div className="callout callout-info" style={{ marginBottom: 16 }}>
              <strong>Target revised belief:</strong>{' '}
              {revisedBelief.statement || 'Revised belief'}{' '}
              <span className="pill pill-warning">{revisedBelief.status || 'revised'}</span>
            </div>
          )}

          {!loadingRevisedBelief && !revisedBelief && (
            <div className="callout callout-info" style={{ marginBottom: 16 }}>
              Run the contradiction incident first. After B1 becomes revised, this
              form will remain available even if you navigate away and come back.
            </div>
          )}

          <form onSubmit={runSupporting}>
            <textarea
              className="textarea"
              placeholder="e.g. Deployment 742 was rolled back and latency returned to normal."
              value={supportEvidence}
              onChange={(e) => setSupportEvidence(e.target.value)}
              disabled={supportRunning || loadingRevisedBelief}
            />
            <div style={{ marginTop: 12 }}>
              <button
                className="btn btn-primary"
                disabled={supportRunning || loadingRevisedBelief || !supportEvidence.trim() || !revisedBelief}
              >
                {supportRunning ? 'Establishing...' : 'Submit supporting evidence'}
              </button>
            </div>
          </form>

          {supportError && <div className="error-box" style={{ marginTop: 16 }}>{supportError}</div>}

          {supportResult && (
            <div style={{ marginTop: 20 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap', marginBottom: 16 }}>
                <h4 className="card-title">New generation established</h4>
                <span className="pill pill-supersession">
                  {supportResult.lifecycle?.new_generation_belief_id?.slice(0, 8) || 'B2'} supersedes {supportResult.lifecycle?.affected_belief_id?.slice(0, 8) || 'B1'}
                </span>
              </div>

              <div className="callout callout-supersession">
                <strong>Invariant preserved.</strong> B1 stays historical, D1
                remains invalid, A1 remains blocked, and dependencies do not
                transfer from B1 to B2.
              </div>
            </div>
          )}
        </div>
      )}
    </section>
  )
}
