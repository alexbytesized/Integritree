import { test, expect } from '@playwright/test'
import { createServer } from 'node:http'
import { readFile } from 'node:fs/promises'

const tokenKey = 'integritree-research-session'
const analysisKey = 'integritree-research-analysis'

test('session renewal bypasses an already cached 410 in a real browser', async ({ page }) => {
  const source = await readFile(new URL('../src/researchApi.js', import.meta.url), 'utf8')
  const history = await readFile(new URL('../src/historyApi.js', import.meta.url), 'utf8')
  const checks = []
  let uploads = 0
  let bytes = 0
  // Real HTTP is required: Playwright request routing disables browser caching.
  const server = createServer(async (request, response) => {
    const path = new URL(request.url, 'http://localhost').pathname
    if (path === '/researcher-upload') {
      response.setHeader('Content-Type', 'text/html')
      return response.end('<!doctype html><title>Upload session regression</title>')
    }
    if (path === '/researchApi.js' || path === '/historyApi') {
      response.setHeader('Content-Type', 'text/javascript')
      return response.end(path === '/researchApi.js' ? source : history)
    }
    response.setHeader('Content-Type', 'application/json')
    if (path.endsWith('/sessions/current')) {
      const token = request.headers['x-research-session']
      checks.push(token)
      if (token === 'renewed') {
        response.writeHead(204)
        return response.end()
      }
      // Simulate the stale response retained from before the server-side fix.
      response.writeHead(410, { 'Cache-Control': 'private, max-age=600' })
      return response.end(JSON.stringify({ detail: 'Session expired.' }))
    }
    if (path.endsWith('/sessions')) {
      response.writeHead(201)
      return response.end(JSON.stringify({ token: 'renewed' }))
    }
    if (path.endsWith('/analyses')) {
      uploads++
      for await (const chunk of request) bytes += chunk.length
      response.writeHead(202)
      return response.end(JSON.stringify({ id: 'accepted', status: 'queued' }))
    }
    response.writeHead(404)
    response.end()
  })
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve))
  try {
    await page.goto(`http://127.0.0.1:${server.address().port}/researcher-upload`)
    const result = await page.evaluate(async ({ tokenKey }) => {
      const path = '/api/v1/research/sessions/current'
      const expired = await fetch(path, { headers: { 'X-Research-Session': 'expired' } })
      await expired.text()
      const cached = await fetch(path, { headers: { 'X-Research-Session': 'renewed' } })
      await cached.text()
      localStorage.setItem('integritree-history-browser', 'synthetic-history-token')
      sessionStorage.setItem(tokenKey, 'expired')
      const { uploadCsv } = await import('/researchApi.js')
      const file = new File([new Uint8Array(44 * 1024 * 1024)], 'synthetic.csv', { type: 'text/csv' })
      return { cachedStatus: cached.status, job: await uploadCsv(file, () => {}) }
    }, { tokenKey })
    expect(result.cachedStatus).toBe(410)
    expect(result.job.id).toBe('accepted')
    expect(checks).toEqual(['expired', 'expired', 'renewed'])
    expect(uploads).toBe(1)
    expect(bytes).toBe(44 * 1024 * 1024)
  } finally {
    server.closeAllConnections()
    await new Promise(resolve => server.close(resolve))
  }
})

for (const scenario of ['expired', 'valid', 'disconnected']) {
  test(`CSV upload checks its session before sending a large file: ${scenario}`, async ({ page }) => {
    const requests = []
    await page.route('**/api/v1/research/**', async route => {
      const request = route.request()
      const path = new URL(request.url()).pathname
      const token = request.headers()['x-research-session']
      requests.push({ path, token })
      if (path.endsWith('/sessions/current')) {
        return token === 'expired'
          ? route.fulfill({ status: 410, json: { detail: 'Session expired.' } })
          : route.fulfill({ status: 204 })
      }
      if (path.endsWith('/sessions')) return route.fulfill({ status: 201, json: { token: 'renewed' } })
      if (scenario === 'disconnected') return route.abort('connectionreset')
      return route.fulfill({ status: 202, json: { id: 'accepted', status: 'queued' } })
    })
    await page.goto('/researcher-upload')
    const result = await page.evaluate(async ({ scenario, tokenKey, analysisKey }) => {
      localStorage.setItem('integritree-history-browser', 'synthetic-history-token')
      sessionStorage.setItem(tokenKey, scenario === 'expired' ? 'expired' : 'valid')
      sessionStorage.setItem(analysisKey, 'previous-analysis')
      const { uploadCsv } = await import('/src/researchApi.js')
      const file = new File([new Uint8Array(44 * 1024 * 1024)], 'synthetic.csv', { type: 'text/csv' })
      try {
        return { job: await uploadCsv(file, () => {}), analysis: sessionStorage.getItem(analysisKey) }
      } catch (error) {
        return { error: error.message }
      }
    }, { scenario, tokenKey, analysisKey })
    const base = '/api/v1/research'
    expect(requests).toEqual(scenario === 'expired' ? [
      { path: `${base}/sessions/current`, token: 'expired' },
      { path: `${base}/sessions`, token: '' },
      { path: `${base}/sessions/current`, token: 'renewed' },
      { path: `${base}/analyses`, token: 'renewed' },
    ] : [
      { path: `${base}/sessions/current`, token: 'valid' },
      { path: `${base}/analyses`, token: 'valid' },
    ])
    if (scenario === 'disconnected') {
      // A connection failure may happen after acceptance; never duplicate it.
      expect(result.error).toBe('Upload connection failed. Please retry.')
    } else {
      expect(result).toEqual({ job: { id: 'accepted', status: 'queued' }, analysis: 'accepted' })
    }
  })
}
