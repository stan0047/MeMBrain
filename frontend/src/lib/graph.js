// Pure graph transformation for the memBrain Memory Map.
//
// Consumes the read-only /api/memory-map payload and derives:
//   - nodes: evidence, belief, decision, action
//   - edges: supports / contradicts, depends_on, affects, supersedes
//   - state labels derived from canonical status fields (never fabricated)
//
// This module is deliberately free of React/DOM so it can be unit-tested
// with `node --test`.

const BELIEF_STATE = {
  active: 'ACTIVE',
  revised: 'REVISED',
}

const DECISION_STATE = {
  approved: 'APPROVED',
  invalid: 'INVALID',
  proposed: 'PROPOSED',
  executed: 'EXECUTED',
}

const ACTION_STATE = {
  pending: 'PENDING',
  executed: 'EXECUTED',
  failed: 'FAILED',
}

// An action whose decision is not approved is BLOCKED, and its displayed
// state label reflects that derived (real) condition.
export function actionState(action, decisionStatus) {
  if (action.status === 'pending' && decisionStatus !== 'approved') {
    return 'BLOCKED'
  }
  return ACTION_STATE[action.status] || action.status.toUpperCase()
}

export function nodeState(node) {
  if (node.type === 'belief') {
    return BELIEF_STATE[node.status] || node.status.toUpperCase()
  }
  if (node.type === 'decision') {
    return DECISION_STATE[node.status] || node.status.toUpperCase()
  }
  if (node.type === 'evidence') {
    return node.supports ? 'SUPPORTS' : 'CONTRADICTS'
  }
  return 'UNKNOWN'
}

export function buildGraph(memoryMap) {
  const beliefsById = new Map()
  const decisionsById = new Map()

  const nodes = []
  const edges = []

  for (const belief of memoryMap.beliefs || []) {
    beliefsById.set(belief.id, belief)
    nodes.push({
      id: belief.id,
      type: 'belief',
      label: belief.statement,
      status: belief.status,
      state: nodeState({ type: 'belief', status: belief.status }),
      confidence: belief.confidence,
      version: belief.version,
      supersedes_belief_id: belief.supersedes_belief_id,
      created_at: belief.created_at,
      updated_at: belief.updated_at,
      detail: belief,
    })
  }

  for (const decision of memoryMap.decisions || []) {
    decisionsById.set(decision.id, decision)
    nodes.push({
      id: decision.id,
      type: 'decision',
      label: decision.description,
      status: decision.status,
      state: nodeState({ type: 'decision', status: decision.status }),
      created_by_agent: decision.created_by_agent,
      created_at: decision.created_at,
      updated_at: decision.updated_at,
      detail: decision,
    })
  }

  for (const evidence of memoryMap.evidence || []) {
    nodes.push({
      id: evidence.id,
      type: 'evidence',
      label: evidence.content,
      supports: evidence.supports,
      state: nodeState({ type: 'evidence', supports: evidence.supports }),
      source: evidence.source,
      agent_id: evidence.agent_id,
      created_at: evidence.created_at,
      belief_id: evidence.belief_id,
      detail: evidence,
    })
    edges.push({
      source: evidence.id,
      target: evidence.belief_id,
      relationship: evidence.supports ? 'supports' : 'contradicts',
    })
  }

  for (const dep of memoryMap.dependencies || []) {
    edges.push({
      source: dep.belief_id,
      target: dep.decision_id,
      relationship: 'depends_on',
    })
  }

  for (const action of memoryMap.actions || []) {
    const decision = decisionsById.get(action.decision_id)
    const decisionStatus = decision ? decision.status : null
    nodes.push({
      id: action.id,
      type: 'action',
      label: action.execution_ref || 'Action',
      status: action.status,
      state: actionState(action, decisionStatus),
      decision_id: action.decision_id,
      decision_status: decisionStatus,
      execution_ref: action.execution_ref,
      created_at: action.created_at,
      updated_at: action.updated_at,
      detail: action,
    })
    edges.push({
      source: action.decision_id,
      target: action.id,
      relationship: 'affects',
    })
  }

  for (const belief of memoryMap.beliefs || []) {
    if (belief.supersedes_belief_id) {
      edges.push({
        source: belief.supersedes_belief_id,
        target: belief.id,
        relationship: 'supersedes',
      })
    }
  }

  return { nodes, edges }
}

export function summarize(memoryMap) {
  const beliefs = (memoryMap.beliefs || []).length
  const active = (memoryMap.beliefs || []).filter((b) => b.status === 'active').length
  const revised = beliefs - active
  const decisions = (memoryMap.decisions || []).length
  const actions = (memoryMap.actions || []).length
  const evidence = (memoryMap.evidence || []).length
  const revisions = memoryMap.revision_count || 0
  return { beliefs, active, revised, decisions, actions, evidence, revisions }
}

export default buildGraph