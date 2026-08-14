// API client for the memBrain demo backend.

async function json(resp) {
  const text = await resp.text()
  let data = null
  try {
    data = text ? JSON.parse(text) : null
  } catch {
    data = { detail: text }
  }
  if (!resp.ok) {
    const err = new Error((data && data.detail) || `Request failed (${resp.status})`)
    err.status = resp.status
    err.data = data
    throw err
  }
  return data
}

export const api = {
  async health() {
    return json(await fetch('/api/health'))
  },
  async status() {
    return json(await fetch('/api/status'))
  },
  async mcpStatus() {
    return json(await fetch('/api/mcp/status'))
  },
  async memoryMap() {
    return json(await fetch('/api/memory-map'))
  },
  async activeBeliefs() {
    return json(await fetch('/api/beliefs'))
  },
  async revisedBeliefs() {
    return json(await fetch('/api/beliefs/revised'))
  },
  async belief(id) {
    return json(await fetch(`/api/beliefs/${encodeURIComponent(id)}`))
  },
  async timeline(id) {
    return json(await fetch(`/api/beliefs/${encodeURIComponent(id)}/timeline`))
  },
  async blastRadius(id) {
    return json(await fetch(`/api/blast-radius/${encodeURIComponent(id)}`))
  },
  async superseding(id) {
    return json(await fetch(`/api/blast-radius/${encodeURIComponent(id)}/superseding`))
  },
  async analyzeIncident(payload) {
    return json(
      await fetch('/api/incidents', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
    )
  },
  async createAction(decisionId, executionRef) {
    return json(
      await fetch('/api/actions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ decision_id: decisionId, execution_ref: executionRef }),
      })
    )
  },
  async executeAction(actionId) {
    return json(
      await fetch(`/api/actions/${encodeURIComponent(actionId)}/execute`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
      })
    )
  },
  async getAction(actionId) {
    return json(await fetch(`/api/actions/${encodeURIComponent(actionId)}`))
  },
}

export default api