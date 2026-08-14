import { test } from 'node:test'
import assert from 'node:assert/strict'

import { estimateTextWidth, wrapNodeText } from './wrap.js'

const FS = 10.5

test('empty and null text produce no lines', () => {
  assert.deepEqual(wrapNodeText(null, 100, 3, { fontSize: FS }), [])
  assert.deepEqual(wrapNodeText(undefined, 100, 3, { fontSize: FS }), [])
  assert.deepEqual(wrapNodeText('', 100, 3, { fontSize: FS }), [])
  assert.deepEqual(wrapNodeText('   ', 100, 3, { fontSize: FS }), [])
})

test('short text stays on a single line', () => {
  const lines = wrapNodeText('Latency began.', 148, 3, { fontSize: FS })
  assert.equal(lines.length, 1)
  assert.equal(lines[0], 'Latency began.')
})

test('normal text wraps without truncating within maxWidth', () => {
  const lines = wrapNodeText('Latency began after deployment 742 was deployed.', 148, 3, { fontSize: FS })
  assert.ok(lines.length >= 2)
  assert.ok(lines.length <= 3)
  for (const line of lines) {
    assert.ok(estimateTextWidth(line, { fontSize: FS }) <= 148, `line exceeds maxWidth: ${line}`)
  }
})

test('very long text truncates to maxLines with ellipsis', () => {
  const text = 'Deployment 742 was rolled back and latency returned to normal after an urgent hotfix during the post-incident review window.'
  const lines = wrapNodeText(text, 148, 3, { fontSize: FS })
  assert.equal(lines.length, 3)
  assert.ok(lines[2].endsWith('…'), `last line should end with ellipsis: ${lines[2]}`)
  for (const line of lines) {
    assert.ok(estimateTextWidth(line, { fontSize: FS }) <= 148, `line exceeds maxWidth: ${line}`)
  }
})

test('words longer than maxWidth are hard-broken', () => {
  const word = 'supercalifragilisticexpialidocious'
  const lines = wrapNodeText(word, 80, 4, { fontSize: FS })
  assert.ok(lines.length >= 2)
  for (const line of lines) {
    assert.ok(estimateTextWidth(line, { fontSize: FS }) <= 80, `line exceeds maxWidth: ${line}`)
  }
  const joined = lines.join('').replace(/…$/, '')
  assert.equal(joined, word)
})

test('maxLines of 1 produces a single truncated line', () => {
  const text = 'Latency began before deployment 742 was deployed while traffic was increasing.'
  const lines = wrapNodeText(text, 148, 1, { fontSize: FS })
  assert.equal(lines.length, 1)
  assert.ok(lines[0].endsWith('…'))
})

test('Unicode text wraps deterministically', () => {
  const text = '延迟开始于部署 742 部署之前 延迟开始于部署 742 部署之前'
  const lines = wrapNodeText(text, 148, 3, { fontSize: FS })
  assert.ok(lines.length >= 1)
  for (const line of lines) {
    assert.ok(estimateTextWidth(line, { fontSize: FS }) <= 148, `line exceeds maxWidth: ${line}`)
  }
})

test('estimateTextWidth scales with fontSize', () => {
  const a = estimateTextWidth('Latency', { fontSize: 10.5 })
  const b = estimateTextWidth('Latency', { fontSize: 21 })
  assert.ok(b > a * 1.9 && b < a * 2.1)
})