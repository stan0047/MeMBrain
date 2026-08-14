import { test } from 'node:test'
import assert from 'node:assert/strict'

import { outcomeMeta, stateColor, nodeColor, formatConfidence, formatDate } from './format.js'

test('outcomeMeta maps incident outcomes to badge metadata', () => {
  assert.deepEqual(outcomeMeta('belief_revised'), { label: 'Belief revised', tone: 'warning' })
  assert.deepEqual(outcomeMeta('new_generation_established'), { label: 'New generation', tone: 'supersession' })
  assert.deepEqual(outcomeMeta('supporting_evidence'), { label: 'Supporting evidence', tone: 'success' })
  assert.deepEqual(outcomeMeta('validation_failed'), { label: 'Validation failed', tone: 'danger' })
  assert.deepEqual(outcomeMeta('unknown_thing'), { label: 'unknown_thing', tone: 'neutral' })
})

test('stateColor reflects status for each node type', () => {
  assert.equal(stateColor({ type: 'belief', status: 'active' }), 'var(--success)')
  assert.equal(stateColor({ type: 'belief', status: 'revised' }), 'var(--warning)')
  assert.equal(stateColor({ type: 'decision', status: 'invalid' }), 'var(--danger)')
  assert.equal(stateColor({ type: 'evidence', supports: false }), 'var(--danger)')
  assert.equal(stateColor({ type: 'evidence', supports: true }), 'var(--success)')
})

test('blocked action renders in danger color', () => {
  assert.equal(
    stateColor({ type: 'action', status: 'pending', decision_status: 'invalid' }),
    'var(--danger)'
  )
})

test('nodeColor is an alias of stateColor', () => {
  assert.equal(nodeColor({ type: 'belief', status: 'active' }), stateColor({ type: 'belief', status: 'active' }))
})

test('formatConfidence renders percentages', () => {
  assert.equal(formatConfidence(0.85), '85%')
  assert.equal(formatConfidence(0.15), '15%')
  assert.equal(formatConfidence(null), '—')
})

test('formatDate handles invalid input', () => {
  assert.equal(formatDate(null), '—')
  assert.equal(formatDate('not-a-date'), 'not-a-date')
})