import { useEffect, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { Clock3, Database, Download, FileImage, FileText, History as HistoryIcon, RefreshCw, Trash2 } from 'lucide-react'
import ReturnButton from '../components/ReturnButton'
import ReceiptParticles from '../components/ReceiptParticles'
import SearchBar from '../components/SearchBar'
import FilterBar from '../components/FilterBar'
import stars from '../assets/stars.png'
import { downloadHistory, historyApi, historyDate } from '../historyApi'
import './ResearcherResultsPage.css'
import '../components/InfoModal.css'
import './HistoryPage.css'

export default function HistoryPage() {
  const [params, setParams] = useSearchParams()
  const search = params.get('search') || ''
  const kind = params.get('kind') || 'all'
  const page = Math.max(1, Number(params.get('page')) || 1)
  const [data, setData] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState(false)
  const [revision, setRevision] = useState(0)
  const [deleting, setDeleting] = useState(null)
  const dialog = useRef(null)
  useEffect(() => {
    if (deleting) dialog.current?.showModal()
  }, [deleting])
  const change = values => setParams({ search, kind, page: '1', ...values }, { replace: true })
  useEffect(() => {
    let live = true
    historyApi(`?${new URLSearchParams({ search, kind, page })}`).then(value => {
      if (live) { setData(value); setError(''); setLoading(false) }
    }).catch(err => { if (live) { setError(err.message); setLoading(false) } })
    return () => { live = false }
  }, [search, kind, page, revision])
  const action = async fn => {
    setBusy(true); setError('')
    try { await fn() } catch (err) { setError(err.message) }
    finally { setBusy(false) }
  }
  const remove = () => action(async () => {
    await historyApi(`/${deleting.id}`, { method: 'DELETE' })
    setDeleting(null); setRevision(value => value + 1)
  })
  return <div className="history-wrapper">
    <ReceiptParticles />
    <ReturnButton to="/" />
    <main className="history-page">
    <header className="history-header">
      <div>
        <div className="results-overview-title"><div className="section-heading"><h1>History</h1><img src={stars} alt="" /></div></div>
        <p className="history-intro">Revisit your uploaded files and analysis results.</p>
      </div>
      <nav className="history-nav" aria-label="History navigation">
        <Link className="history-button" to="/upload"><FileImage aria-hidden="true" />Analyze Receipt</Link>
        <Link className="history-button" to="/researcher-upload"><Database aria-hidden="true" />Analyze CSV</Link>
      </nav>
    </header>
    <div className="history-retention"><Clock3 aria-hidden="true" /><p>Files and results are saved for <strong>30 days</strong> in this browser profile. Clearing browser data loses access. Dates are in Philippine time.</p></div>
    <div className="history-filters">
      <SearchBar label="Search filenames" value={search} placeholder="Search filenames" onChange={event => change({ search: event.target.value })} />
      <FilterBar label="Upload type" value={kind} onChange={event => change({ kind: event.target.value })} options={[{ value: 'all', label: 'All uploads' }, { value: 'receipt', label: 'Receipts' }, { value: 'csv', label: 'Researcher CSVs' }]} />
      <button className="history-button history-refresh" onClick={() => setRevision(value => value + 1)} disabled={busy}><RefreshCw aria-hidden="true" />Refresh</button>
    </div>
    {error && <p role="alert" className="history-error">{error}</p>}
    <section className="history-panel" aria-labelledby="history-saved-heading">
    <div className="history-panel-heading"><div><HistoryIcon aria-hidden="true" /><h2 id="history-saved-heading">Saved Analyses</h2></div>{data && <span>{data.total} {data.total === 1 ? 'analysis' : 'analyses'}</span>}</div>
    {loading && <p role="status" className="history-empty">Loading saved analyses…</p>}
    {!loading && !error && data?.total === 0 && <div className="history-empty"><HistoryIcon aria-hidden="true" /><h2>{search || kind !== 'all' ? 'No matching analyses' : 'No saved analyses yet'}</h2><p>Successful receipt and CSV analyses appear here automatically and remain available for 30 days.</p></div>}
    <div className="history-entries">{data?.entries.map(entry => <article className="history-entry" key={entry.id}>
      <div className="history-file"><div className="history-file-icon">{entry.kind === 'csv' ? <FileText aria-hidden="true" /> : <FileImage aria-hidden="true" />}</div>
        <div className="history-file-details"><span className="history-badge">{entry.kind === 'csv' ? 'Researcher CSV' : `Receipt · Version ${entry.revision}`}</span><h2>{entry.filename}</h2>
          <p>Analyzed {historyDate(entry.completed_at)}</p><p className="history-subtle">Expires {historyDate(entry.expires_at)}</p></div></div>
      <div className="history-actions"><Link className="history-button history-primary" to={entry.kind === 'csv' ? `/researcher?analysis=${entry.source_id}&history=${entry.id}` : `/user-results?receipt=${entry.source_id}&history=${entry.id}`}>View Results</Link>
        <button className="history-button" disabled={busy} onClick={() => action(() => downloadHistory(entry.id, true, entry.filename))}><Download aria-hidden="true" />Download Original</button>
        <button className="history-button" disabled={busy} onClick={() => action(() => downloadHistory(entry.id))}><Download aria-hidden="true" />Download Results</button>
        <button className="history-button history-delete" disabled={busy} onClick={() => setDeleting(entry)}><Trash2 aria-hidden="true" />Delete</button></div>
    </article>)}</div>
    </section>
    {data?.total > 0 && <div className="history-pagination"><button className="history-button" disabled={data.page <= 1 || busy} onClick={() => change({ page: String(data.page - 1) })}>Previous</button><span>Page {data.page} of {Math.ceil(data.total / data.page_size)} · {data.total} saved analyses</span><button className="history-button" disabled={data.page * data.page_size >= data.total || busy} onClick={() => change({ page: String(data.page + 1) })}>Next</button></div>}
    {deleting && <dialog ref={dialog} className="history-confirm info-modal-dialog" aria-labelledby="history-delete-title" onCancel={event => { event.preventDefault(); if (!busy) setDeleting(null) }}>
      <div className="info-modal-title-bar"><h2 id="history-delete-title">Delete saved analysis?</h2></div>
      <div className="info-modal-panel"><div className="history-confirm-content"><p>This removes “{deleting.filename}”{deleting.kind === 'receipt' ? ` version ${deleting.revision}` : ''}, its original file and saved results. This cannot be undone.</p><div className="history-actions"><button className="history-button" disabled={busy} onClick={() => setDeleting(null)}>Cancel</button><button className="history-button history-delete" disabled={busy} onClick={remove}>{busy ? 'Deleting…' : 'Delete permanently'}</button></div></div></div>
    </dialog>}
    </main>
  </div>
}
