import { useCallback, useEffect, useMemo, useState } from 'react'
import { api } from '../lib/api.js'
import buildGraph from '../lib/graph.js'
import { formatConfidence, formatDate, relationshipColor, stateColor, nodeMeta } from '../lib/format.js'
import Graph from '../components/Graph.jsx'

function DetailPanel({ node, memoryMap }) {
  if (!node) return null

  const rows = []
  rows.push({ k: 'Type', v: node.type })
  rows.push({ k: 'ID', v: node.id })
  rows.push({ k: 'State', v: node.state })

  if (node.type === 'belief') {
    rows.push({ k: 'Status', v: node.status })
    rows.push({ k: 'Confidence', v: formatConfidence(node.confidence) })
    rows.push({ k: 'Version', v: node.version })
    rows.push({ k: 'Supersedes', v: node.supersedes_belief_id || '—' })
    rows.push({ k: 'Created', v: formatDate(node.created_at) })
    rows.push({ k: 'Updated', v: formatDate(node.updated_at) })

    const supporting = (memoryMap.evidence || []).filter((e) => e.belief_id === node.id && e.supports)
    const contradicting = (memoryMap.evidence || []).filter((e) => e.belief_id === node.id && !e.supports)
    rows.push({ k: 'Supporting evidence', v: String(supporting.length) })
    rows.push({ k: 'Contradicting evidence', v: String(contradicting.length) })
    rows.push({ k: 'Superseding generations', v: String((memoryMap.beliefs || []).filter((b) => b.supersedes_belief_id === node.id).length) })
  }

  if (node.type === 'decision') {
    rows.push({ k: 'Status', v: node.status })
    rows.push({ k: 'Created by', v: node.created_by_agent })
    rows.push({ k: 'Created', v: formatDate(node.created_at) })
    const deps = (memoryMap.dependencies || []).filter((d) => d.decision_id === node.id)
    rows.push({ k: 'Dependencies', v: deps.length ? deps.map((d) => d.belief_id).join(', ') : '—' })
    const actions = (memoryMap.actions || []).filter((a) => a.decision_id === node.id)
    rows.push({ k: 'Actions', v: actions.length ? actions.map((a) => a.status).join(', ') : '—' })
  }

  if (node.type === 'evidence') {
    rows.push({ k: 'Relation', v: node.supports ? 'supports' : 'contradicts' })
    rows.push({ k: 'For belief', v: node.belief_id })
    rows.push({ k: 'Source', v: node.source })
    rows.push({ k: 'Agent', v: node.agent_id })
    rows.push({ k: 'Created', v: formatDate(node.created_at) })
  }

  if (node.type === 'action') {
    rows.push({ k: 'Execution ref', v: node.execution_ref || '—' })
    rows.push({ k: 'Status', v: node.status })
    rows.push({ k: 'Decision', v: node.decision_id })
    rows.push({ k: 'Decision status', v: node.decision_status || '—' })
    rows.push({ k: 'Created', v: formatDate(node.created_at) })
  }

  return (
    <div className="detail-panel">
      <h3 className="card-title" style={{ marginBottom: 8 }}>Detail</h3>
      <div className="pill pill-neutral" style={{ marginBottom: 12 }}>
        <span className="dot" style={{ background: stateColor(node) }} />
        {node.type} · {nodeMeta(node).label}
      </div>
      <div className="detail-statement mono">{node.label}</div>
      {rows.map((r) => (
        <div className="detail-row" key={r.k}>
          <span className="detail-key">{r.k}</span>
          <span className="detail-val">{r.v}</span>
        </div>
      ))}
    </div>
  )
}

export default function MemoryMap() {
  const [memoryMap, setMemoryMap] = useState(null)
  const [error, setError] = useState(null)
  const [selectedId, setSelectedId] = useState(null)

  const load = useCallback(() => {
    setError(null)
    api
      .memoryMap()
      .then((m) => {
        setMemoryMap(m)
        setSelectedId(null)
      })
      .catch((e) => setError(e.message))
  }, [])

  useEffect(load, [load])

  const graph = useMemo(() => (memoryMap ? buildGraph(memoryMap) : null), [memoryMap])
  const selectedNode = useMemo(
    () => (graph ? graph.nodes.find((n) => n.id === selectedId) : null),
    [graph, selectedId]
  )

  const colorOf = useCallback((edge) => relationshipColor(edge.relationship), [])
  const labelOf = useCallback((node) => (node.type === 'evidence' ? 'Evidence' : node.type), [])
  const sublabelOf = useCallback((node) => node.label, [])
  const stateOf = useCallback((node) => node.state, [])

  return (
    <section className="section">
      <div className="section-head">
        <h2 className="section-title">Memory Map</h2>
        <p className="section-sub">
          Every belief, piece of evidence, decision and action currently held in
          CockroachDB — with the dependency and supersession relationships between
          them. Live data from the memory map endpoint.
        </p>
        <div style={{ marginTop: 16 }}>
          <button className="btn" onClick={load}>Refresh</button>
        </div>
      </div>

      {error && <div className="error-box" style={{ marginBottom: 16 }}>Failed to load memory map: {error}</div>}

      {!memoryMap && !error && (
        <div className="loading"><span className="spinner" /> Loading memory map…</div>
      )}

      {memoryMap && graph && (
        <>
          <Graph
            nodes={graph.nodes}
            edges={graph.edges}
            selectedId={selectedId}
            onSelect={setSelectedId}
            colorOf={colorOf}
            labelOf={labelOf}
            sublabelOf={sublabelOf}
            stateOf={stateOf}
          />
          <div style={{ marginTop: 16 }}>
            {selectedNode ? (
              <DetailPanel node={selectedNode} memoryMap={memoryMap} />
            ) : (
              <p style={{ color: 'var(--text-secondary)', fontSize: 13 }}>
                Select a node to inspect it.
              </p>
            )}
          </div>
        </>
      )}
    </section>
  )
}