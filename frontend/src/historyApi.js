const key = 'integritree-history-browser'
let opening

export async function ensureHistory() {
  const create = async () => {
    const existing = localStorage.getItem(key)
    if (existing) return existing
    const response = await fetch('/api/v1/history/browsers', { method: 'POST' })
    if (!response.ok) throw new Error('History is unavailable. Please retry before uploading.')
    const { token } = await response.json()
    localStorage.setItem(key, token)
    return token
  }
  opening ||= (navigator.locks ? navigator.locks.request(key, create) : create()).finally(() => { opening = null })
  return opening
}

export async function historyApi(path = '', options = {}) {
  const token = await ensureHistory()
  const response = await fetch(`/api/v1/history${path}`, {
    ...options, headers: { ...options.headers, 'X-History-Token': token },
  })
  if (!response.ok) {
    const data = await response.json().catch(() => ({}))
    const error = new Error(data.detail || `History request failed (${response.status}).`)
    error.status = response.status
    throw error
  }
  if (options.blob) return response.blob()
  return response.status === 204 ? null : response.json()
}

export function archivedResearchApi(historyId) {
  return (path, options = {}) => {
    const suffix = path.replace(/^\/api\/v1\/research/, '').replace(/^\/analyses\/[^/?]+/, '')
    return historyApi(`/${historyId}/research${suffix}`, options)
  }
}

export function archivedReceiptApi(historyId) {
  return (path, options = {}) => {
    const suffix = path.replace(/^\/api\/v1\/receipts/, '').replace(/^\/[^/?]+/, '')
    return historyApi(`/${historyId}/receipt${suffix}`, options)
  }
}

export async function downloadHistory(id, original = false, filename = 'integritree_results.zip') {
  const blob = await historyApi(`/${id}/${original ? 'original' : 'download'}`, { blob: true })
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = filename
  anchor.click()
  setTimeout(() => URL.revokeObjectURL(url), 30000)
}

export const historyDate = value => new Intl.DateTimeFormat('en-PH', {
  dateStyle: 'medium', timeStyle: 'short', timeZone: 'Asia/Manila',
}).format(new Date(value))
