import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { estimateTextWidth, wrapNodeText } from '../lib/wrap.js'

// Deterministic layered layout: evidence → belief → (superseding belief) → decision → action.
const COLUMN_OF = { evidence: 0, belief: 1, belief_superseding: 2, decision: 3, action: 4 }
const COL_X = 220
const NODE_W = 176
const MIN_NODE_H = 64
const PAD_X = 14
const GAP_X = 4
const TITLE_FONT = 10.5
const LABEL_FONT = 10.5
const TITLE_TOP = 24
const LABEL_TOP = 44
const LINE_H = 13
const BOTTOM_PAD = 12
const MAX_LABEL_LINES = 4
const NODE_GAP_Y = 28

function measureNode(n, labelOf, sublabelOf, stateOf) {
  const sub = String(sublabelOf(n) || '')
  const state = String(stateOf(n) || '')
  const title = String(labelOf(n) || '')
  const labelW = NODE_W - 2 * PAD_X
  const lines = wrapNodeText(sub, labelW, MAX_LABEL_LINES, { fontSize: LABEL_FONT })
  const stateW = estimateTextWidth(state, { fontSize: LABEL_FONT })
  const titleW = Math.max(NODE_W - 2 * PAD_X - stateW - GAP_X, 16)
  const titleLine = wrapNodeText(title.toUpperCase(), titleW, 1, { fontSize: TITLE_FONT, letterSpacing: 0.04 })
  n._lines = lines
  n._title = titleLine[0] || title.toUpperCase()
  n._h = Math.max(MIN_NODE_H, LABEL_TOP + (lines.length - 1) * LINE_H + BOTTOM_PAD)
  n._w = NODE_W
  return n
}

function computeLayout(nodes) {
  const columns = { 0: [], 1: [], 2: [], 3: [], 4: [] }
  for (const node of nodes) {
    let col = COLUMN_OF[node.type]
    if (node.type === 'belief' && node.supersedes_belief_id) col = COLUMN_OF.belief_superseding
    node._col = col
    columns[col].push(node)
  }
  const maxH = nodes.reduce((m, n) => Math.max(m, n._h || MIN_NODE_H), MIN_NODE_H)
  const rowY = maxH + NODE_GAP_Y
  for (const col of Object.keys(columns)) {
    columns[col].sort((a, b) => String(a.created_at || '').localeCompare(String(b.created_at || '')))
    const count = columns[col].length
    columns[col].forEach((node, i) => {
      node.x = col * COL_X + 40
      node.y = (i - (count - 1) / 2) * rowY + 180
    })
  }
  return nodes
}

function edgePath(a, b) {
  const x1 = a.x + (a._w || NODE_W)
  const y1 = a.y + (a._h || MIN_NODE_H) / 2
  const x2 = b.x
  const y2 = b.y + (b._h || MIN_NODE_H) / 2
  const mx = (x1 + x2) / 2
  return `M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`
}

export default function Graph({ nodes, edges, selectedId, onSelect, colorOf, labelOf, sublabelOf, stateOf }) {
  const svgRef = useRef(null)
  const [view, setView] = useState({ x: 0, y: 0, k: 1 })
  const [hoverId, setHoverId] = useState(null)
  const dragRef = useRef(null)

  const measured = useMemo(
    () => nodes.map((n) => measureNode(n, labelOf, sublabelOf, stateOf)),
    [nodes, labelOf, sublabelOf, stateOf]
  )
  const laidOut = useMemo(() => computeLayout(measured), [measured])

  const bounds = useMemo(() => {
    if (!laidOut.length) return { minX: 0, minY: 0, maxX: 800, maxY: 600 }
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity
    for (const n of laidOut) {
      minX = Math.min(minX, n.x)
      minY = Math.min(minY, n.y)
      maxX = Math.max(maxX, n.x + (n._w || NODE_W))
      maxY = Math.max(maxY, n.y + (n._h || MIN_NODE_H))
    }
    return { minX, minY, maxX, maxY }
  }, [laidOut])

  const fitToScreen = useCallback(() => {
    const el = svgRef.current
    if (!el) return
    const rect = el.getBoundingClientRect()
    const bw = bounds.maxX - bounds.minX + 120
    const bh = bounds.maxY - bounds.minY + 120
    const k = Math.min(rect.width / bw, rect.height / bh, 1.4)
    setView({
      k,
      x: rect.width / 2 - k * ((bounds.minX + bounds.maxX) / 2),
      y: rect.height / 2 - k * ((bounds.minY + bounds.maxY) / 2),
    })
  }, [bounds])

  useEffect(() => {
    fitToScreen()
  }, [laidOut.length, fitToScreen])

  const resetView = useCallback(() => {
    setView({ x: 0, y: 0, k: 1 })
  }, [])

  const onWheel = (e) => {
    e.preventDefault()
    const el = svgRef.current
    const rect = el.getBoundingClientRect()
    const px = e.clientX - rect.left
    const py = e.clientY - rect.top
    const factor = e.deltaY < 0 ? 1.12 : 0.89
    setView((v) => {
      const k = Math.min(Math.max(v.k * factor, 0.25), 3)
      const nx = px - ((px - v.x) / v.k) * k
      const ny = py - ((py - v.y) / v.k) * k
      return { x: nx, y: ny, k }
    })
  }

  const onPointerDown = (e) => {
    if (e.target !== e.currentTarget) return
    dragRef.current = { startX: e.clientX, startY: e.clientY, x: view.x, y: view.y }
    e.currentTarget.setPointerCapture(e.pointerId)
  }

  const onPointerMove = (e) => {
    if (!dragRef.current) return
    const dx = e.clientX - dragRef.current.startX
    const dy = e.clientY - dragRef.current.startY
    setView((v) => ({ ...v, x: dragRef.current.x + dx, y: dragRef.current.y + dy }))
  }

  const onPointerUp = () => {
    dragRef.current = null
  }

  const related = (id) => {
    if (!hoverId) return new Set()
    const set = new Set([hoverId])
    for (const e of edges) {
      if (e.source === hoverId) set.add(e.target)
      if (e.target === hoverId) set.add(e.source)
    }
    return set
  }
  const relatedSet = related(hoverId)

  return (
    <div className="graph-shell">
      <div className="graph-toolbar">
        <button className="btn" onClick={fitToScreen}>Fit</button>
        <button className="btn" onClick={resetView}>Reset</button>
      </div>

      <svg
        ref={svgRef}
        className="graph-svg"
        onWheel={onWheel}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
      >
        <defs>
          <marker id="arrowhead" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 0 0 L 10 5 L 0 10 z" fill="context-stroke" />
          </marker>
        </defs>
        <g transform={`translate(${view.x}, ${view.y}) scale(${view.k})`}>
          {edges.map((e, i) => {
            const a = laidOut.find((n) => n.id === e.source)
            const b = laidOut.find((n) => n.id === e.target)
            if (!a || !b) return null
            const dim = hoverId && !relatedSet.has(e.source) && !relatedSet.has(e.target)
            const highlight = hoverId && (e.source === hoverId || e.target === hoverId)
            const color = colorOf(e)
            return (
              <path
                key={`${e.source}-${e.target}-${i}`}
                d={edgePath(a, b)}
                className={`graph-edge ${e.relationship === 'supersedes' || e.relationship === 'contradicts' ? 'graph-edge-flow' : ''}`}
                stroke={color}
                markerEnd={e.relationship !== 'affects' ? 'url(#arrowhead)' : undefined}
                style={{ opacity: hoverId ? (dim ? 0.15 : highlight ? 1 : 0.55) : 0.85 }}
              />
            )
          })}

          {laidOut.map((n) => {
            const dim = hoverId && !relatedSet.has(n.id) && n.id !== hoverId
            const selected = n.id === selectedId
            const color = n.type === 'evidence' && !n.supports ? 'var(--danger)' : colorOf(n)
            return (
              <g
                key={n.id}
                className="graph-node"
                transform={`translate(${n.x}, ${n.y})`}
                onClick={(e) => {
                  e.stopPropagation()
                  onSelect(n.id)
                }}
                onMouseEnter={() => setHoverId(n.id)}
                onMouseLeave={() => setHoverId(null)}
                style={{ opacity: hoverId ? (dim ? 0.25 : 1) : 1, transition: 'opacity 0.2s ease' }}
              >
                <rect
                  width={n._w || NODE_W}
                  height={n._h || MIN_NODE_H}
                  rx={12}
                  fill="var(--surface-elevated)"
                  stroke={selected ? 'var(--accent)' : color}
                  strokeWidth={selected ? 2 : 1.5}
                  style={{ transition: 'stroke 0.25s ease' }}
                />
                <text
                  x={PAD_X}
                  y={TITLE_TOP}
                  className="graph-node-title"
                  fill={color}
                  style={{ textTransform: 'uppercase', fontSize: TITLE_FONT, letterSpacing: '0.04em', fontWeight: 600 }}
                >
                  {n._title}
                </text>
                <text x={PAD_X} y={LABEL_TOP} className="graph-node-label">
                  {n._lines.map((ln, i) => (
                    <tspan key={i} x={PAD_X} dy={i === 0 ? 0 : LINE_H}>
                      {ln}
                    </tspan>
                  ))}
                </text>
                <text x={NODE_W - PAD_X} y={TITLE_TOP} textAnchor="end" className="graph-node-label" fill={color}>
                  {String(stateOf(n) || '')}
                </text>
              </g>
            )
          })}
        </g>
      </svg>

      <div className="graph-legend">
        <span><span className="dot dot-ok" /> Supports</span>
        <span><span className="dot dot-err" /> Contradicts</span>
        <span><span className="dot" style={{ background: 'var(--accent)' }} /> Depends on</span>
        <span><span className="dot" style={{ background: 'var(--supersession)' }} /> Supersedes</span>
      </div>
    </div>
  )
}