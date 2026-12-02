import { useState } from 'react'
import { Link } from 'react-router-dom'
import { historyDate } from '../historyApi'
import '../pages/HistoryPage.css'

export function HistoryUploadNotice() {
  return <p className="history-notice">Successful analyses and original files are saved for 30 days in <Link to="/history">History</Link>.
    Access is limited to this browser profile; clearing browser data loses access.</p>
}

export default function HistoryNotice({ history, onRetry, archived = false }) {
  const [retrying, setRetrying] = useState(false)
  const [error, setError] = useState('')
  const retry = async () => {
    setRetrying(true); setError('')
    try { await onRetry() } catch (err) { setError(err.message) }
    finally { setRetrying(false) }
  }
  return <aside className="history-notice" aria-label="History storage">
    <Link to="/history">{archived ? 'Back to History' : 'View History'}</Link>
    {history?.status === 'saved' && <p>{archived ? 'Saved analysis' : 'Saved to History'}
      {history.kind === 'receipt' && ` · Version ${history.revision}`} · Expires {historyDate(history.expires_at)} (Philippine time).</p>}
    {history?.status === 'failed' && <p role="alert">{history.error} {onRetry && <button type="button" disabled={retrying} onClick={retry}>{retrying ? 'Saving…' : 'Retry saving'}</button>}</p>}
    {['deleted', 'expired'].includes(history?.status) && <p>This saved entry was deleted or has expired.</p>}
    {error && <p role="alert">{error}</p>}
  </aside>
}
