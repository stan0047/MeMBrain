// Pure helpers for formatting lifecycle timeline events and network / entity
// state derived from real API payloads. No DOM, so node --test can run it.

import { actionState, nodeState } from './graph.js'

const BELIEF_COLORS = {
  active: 'var(--success)',
  revised: 'var(--warning)',
}

const DECISION_COLORS = {
  approved: 'var(--success)',
  invalid: 'var(--danger)',
  proposed: 'var(--text-secondary)',
  executed: 'var(--text-secondary)',
}

const ACTION_COLORS = {
  pending: 'var(--text-secondary)',
  executed: 'var(--success)',
  failed: 'var(--danger)',
}

export function beliefColor(status) {
  return BELIEF_COLORS[status] || 'var(--text-secondary)'
}

export function decisionColor(status) {
  return DECISION_COLORS[status] || 'var(--text-secondary)'
}

export function actionColor(status) {
  return ACTION_COLORS[status] || 'var(--text-secondary)'
}

export function relationshipColor(relationship) {
  switch (relationship) {
    case 'supports':
      return 'var(--success)'
    case 'contradicts':
      return 'var(--danger)'
    case 'depends_on':
      return 'var(--accent)'
    case 'affects':
      return 'var(--text-faint)'
    case 'supersedes':
      return 'var(--supersession)'
    default:
      return 'var(--text-faint)'
  }
}

export function stateColor(node) {
  if (node.type === 'belief') return beliefColor(node.status)
  if (node.type === 'decision') return decisionColor(node.status)
  if (node.type === 'evidence') {
    return node.supports ? 'var(--success)' : 'var(--danger)'
  }
  if (node.type === 'action') {
    if (node.decision_status !== undefined && node.status === 'pending' && node.decision_status !== 'approved') {
      return 'var(--danger)'
    }
    return actionColor(node.status)
  }
  return 'var(--text-secondary)'
}

export function nodeColor(node) {
  return stateColor(node)
}

export function formatConfidence(value) {
  if (value === null || value === undefined) return '—'
  return `${Math.round(value * 100)}%`
}

export function formatDate(iso) {
  if (!iso) return '—'
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return iso
  return d.toLocaleString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
}

export function shortDate(iso) {
  if (!iso) return '—'
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return iso
  return d.toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: 'numeric' })
}

// Derive a compact display label + tone for a graph node.
export function nodeMeta(node) {
  return {
    label: node.type === 'evidence'
      ? (node.supports ? 'Supports' : 'Contradicts')
      : node.state,
    color: stateColor(node),
  }
}

// Outcome badge metadata for incident results.
export function outcomeMeta(outcome) {
  switch (outcome) {
    case 'belief_revised':
      return { label: 'Belief revised', tone: 'warning' }
    case 'new_generation_established':
      return { label: 'New generation', tone: 'supersession' }
    case 'supporting_evidence':
      return { label: 'Supporting evidence', tone: 'success' }
    case 'no_relevant_beliefs':
      return { label: 'No relevant beliefs', tone: 'neutral' }
    case 'no_lifecycle_change':
      return { label: 'No lifecycle change', tone: 'neutral' }
    case 'review_required':
      return { label: 'Review required', tone: 'warning' }
    case 'validation_failed':
      return { label: 'Validation failed', tone: 'danger' }
    default:
      return { label: outcome || 'Complete', tone: 'neutral' }
  }
}

// Export for tests / reuse.
export { actionState, nodeState }