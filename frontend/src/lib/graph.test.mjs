import { test } from 'node:test'
import assert from 'node:assert/strict'

import buildGraph, { actionState, nodeState, summarize } from './graph.js'

const B1 = '10000000-0000-4000-8000-000000000001'
const B2 = '20000000-0000-4000-8000-000000000002'
const D1 = '30000000-0000-4000-8000-000000000003'
const A1 = '40000000-0000-4000-8000-000000000004'
const E1 = '50000000-0000-4000-8000-000000000005'
const E2 = '50000000-0000-4000-8000-000000000006'

function demoMemoryMap() {
  return {
    beliefs: [
      { id: B1, statement: 'Latency began after deployment 742.', status: 'revised', confidence: 0.15, version: 2, supersedes_belief_id: null, created_at: '2026-01-01T00:00:00Z', updated_at: '2026-01-02T00:00:00Z' },
      { id: B2, statement: 'Latency began after deployment 742 was confirmed.', status: 'active', confidence: 0.85, version: 1, supersedes_belief_id: B1, created_at: '2026-01-03T00:00:00Z', updated_at: '2026-01-03T00:00:00Z' },
    ],
    decisions: [
      { id: D1, description: 'Rollback deployment 742.', status: 'invalid', created_by_agent: 'demo-agent', created_at: '2026-01-01T00:01:00Z', updated_at: '2026-01-02T00:00:00Z' },
    ],
    actions: [
      { id: A1, decision_id: D1, status: 'pending', execution_ref: 'exec-ref-742', created_at: '2026-01-01T00:02:00Z', updated_at: '2026-01-01T00:02:00Z' },
    ],
    evidence: [
      { id: E1, belief_id: B1, content: 'Latency began before deployment 742.', supports: false, source: 'monitoring-system', agent_id: 'demo-agent', created_at: '2026-01-02T00:00:00Z' },
      { id: E2, belief_id: B2, content: 'Deployment 742 was rolled back and latency returned to normal.', supports: true, source: 'post-incident-review', agent_id: 'demo-agent', created_at: '2026-01-03T00:00:00Z' },
    ],
    dependencies: [{ belief_id: B1, decision_id: D1, dependency_type: 'depends_on', created_at: '2026-01-01T00:01:00Z' }],
  }
}

test('nodeState maps belief statuses', () => {
  assert.equal(nodeState({ type: 'belief', status: 'active' }), 'ACTIVE')
  assert.equal(nodeState({ type: 'belief', status: 'revised' }), 'REVISED')
})

test('nodeState maps decision statuses', () => {
  assert.equal(nodeState({ type: 'decision', status: 'approved' }), 'APPROVED')
  assert.equal(nodeState({ type: 'decision', status: 'invalid' }), 'INVALID')
  assert.equal(nodeState({ type: 'decision', status: 'proposed' }), 'PROPOSED')
})

test('nodeState maps evidence to SUPPORTS / CONTRADICTS', () => {
  assert.equal(nodeState({ type: 'evidence', supports: true }), 'SUPPORTS')
  assert.equal(nodeState({ type: 'evidence', supports: false }), 'CONTRADICTS')
})

test('actionState is BLOCKED when its decision is not approved', () => {
  assert.equal(actionState({ status: 'pending' }, 'invalid'), 'BLOCKED')
  assert.equal(actionState({ status: 'pending' }, 'approved'), 'PENDING')
  assert.equal(actionState({ status: 'executed' }, 'invalid'), 'EXECUTED')
})

test('buildGraph creates all node types', () => {
  const { nodes } = buildGraph(demoMemoryMap())
  assert.equal(nodes.filter((n) => n.type === 'belief').length, 2)
  assert.equal(nodes.filter((n) => n.type === 'decision').length, 1)
  assert.equal(nodes.filter((n) => n.type === 'action').length, 1)
  assert.equal(nodes.filter((n) => n.type === 'evidence').length, 2)
})

test('buildGraph creates supports/contradicts edges', () => {
  const { edges } = buildGraph(demoMemoryMap())
  const contra = edges.find((e) => e.source === E1 && e.target === B1)
  assert.ok(contra)
  assert.equal(contra.relationship, 'contradicts')
  const support = edges.find((e) => e.source === E2 && e.target === B2)
  assert.ok(support)
  assert.equal(support.relationship, 'supports')
})

test('buildGraph creates depends_on, affects and supersedes edges', () => {
  const { edges } = buildGraph(demoMemoryMap())
  assert.ok(edges.some((e) => e.source === B1 && e.target === D1 && e.relationship === 'depends_on'))
  assert.ok(edges.some((e) => e.source === D1 && e.target === A1 && e.relationship === 'affects'))
  const supersede = edges.find((e) => e.source === B1 && e.target === B2)
  assert.ok(supersede)
  assert.equal(supersede.relationship, 'supersedes')
})

test('action node is BLOCKED when decision invalid (dependencies never transfer)', () => {
  const { nodes } = buildGraph(demoMemoryMap())
  const action = nodes.find((n) => n.type === 'action')
  assert.equal(action.state, 'BLOCKED')
  assert.equal(action.decision_status, 'invalid')
})

test('B1 dependents stay on B1 (superseding B2 inherits nothing)', () => {
  const { edges } = buildGraph(demoMemoryMap())
  const inherited = edges.filter((e) => e.source === B2 && e.relationship === 'depends_on')
  assert.equal(inherited.length, 0)
})

test('summarize computes counts', () => {
  const s = summarize(demoMemoryMap())
  assert.equal(s.beliefs, 2)
  assert.equal(s.active, 1)
  assert.equal(s.revised, 1)
  assert.equal(s.decisions, 1)
  assert.equal(s.actions, 1)
  assert.equal(s.evidence, 2)
})

test('empty memory map produces empty graph', () => {
  const { nodes, edges } = buildGraph({ beliefs: [], evidence: [], decisions: [], actions: [], dependencies: [] })
  assert.equal(nodes.length, 0)
  assert.equal(edges.length, 0)
})