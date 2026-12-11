import { History as HistoryIcon, Layers, Upload, Waypoints } from 'lucide-react'
import { useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { Async, Card, EmptyState, PageHeader, Pagination, SearchInput, Skeleton, StatTile } from '../components/common'
import { HistoryList } from '../components/research/HistoryList'
import { useDebounce } from '../hooks/useDebounce'
import { useToast } from '../context/ToastContext'
import { invalidate, useResource } from '../hooks/useResource'
import { api, errorMessage } from '../services/api'
import { KEYS, storage } from '../utils/storage'

const PAGE = 10

export default function History() {
  const resource = useResource('history', api.history)
  const [query, setQuery] = useState('')
  const [page, setPage] = useState(1)
  const q = useDebounce(query).toLowerCase()

  return (
    <>
      <PageHeader
        title="Analysis history"
        description="Saved analyses are stored as JSON files in research_discovery/data/history/. Open any record to restore its full results."
      />
      <Async resource={resource} skeleton={<Skeleton className="h-96" />}>
        {(data) => <HistoryBody data={data} q={q} query={query} setQuery={(v) => { setQuery(v); setPage(1) }} page={page} setPage={setPage} />}
      </Async>
    </>
  )
}

function HistoryBody({ data, q, query, setQuery, page, setPage }) {
  const toast = useToast()
  const [deleting, setDeleting] = useState(null)
  // Deleting is always an explicit, confirmed user action (the file cannot be recovered).
  const remove = async (a) => {
    const label = a.top_connection || a.analysis_id
    if (!window.confirm(`Delete the saved analysis "${label}"? This permanently removes its history file.`)) return
    setDeleting(a.analysis_id)
    try {
      await api.deleteHistory(a.analysis_id)
      if (storage.get(KEYS.lastAnalysis, null) === a.analysis_id) storage.remove(KEYS.lastAnalysis)
      invalidate(`analysis:${a.analysis_id}:`)
      invalidate('history')
      toast.success('Analysis deleted')
    } catch (err) {
      toast.error(errorMessage(err))
    } finally {
      setDeleting(null)
    }
  }
  const filtered = useMemo(
    () =>
      data.analyses.filter(
        (a) =>
          !q ||
          (a.top_connection || '').toLowerCase().includes(q) ||
          a.analysis_id.toLowerCase().includes(q) ||
          (a.analysis_mode || '').toLowerCase().includes(q),
      ),
    [data.analyses, q],
  )
  const pageCount = Math.ceil(filtered.length / PAGE)
  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <StatTile label="Total analyses" value={data.stats.total_analyses} icon={HistoryIcon} />
        <StatTile label="Papers analyzed" value={data.stats.total_papers_analyzed} icon={Layers} />
        <StatTile label="Concepts found" value={data.stats.total_concepts_found} icon={Waypoints} />
      </div>
      {data.analyses.length === 0 ? (
        <EmptyState
          title="No analyses saved yet"
          description="Run a new analysis to get started."
          action={
            <Link to="/upload" className="inline-flex items-center gap-2 rounded-lg bg-brand-600 px-3.5 py-2 text-sm font-medium text-white hover:bg-brand-700">
              <Upload className="h-4 w-4" /> Start analysis
            </Link>
          }
        />
      ) : (
        <Card>
          <div className="border-b border-gray-100 p-4 dark:border-gray-800">
            <SearchInput value={query} onChange={setQuery} placeholder="Search by connection, ID or mode…" label="Search history" className="max-w-md" />
          </div>
          {filtered.length ? (
            <HistoryList analyses={filtered.slice((page - 1) * PAGE, page * PAGE)} onDelete={remove} deleting={deleting} />
          ) : (
            <p className="p-6 text-sm text-gray-500">No analyses match “{query}”.</p>
          )}
          <div className="px-4 pb-3">
            <Pagination page={page} pageCount={pageCount} onChange={setPage} />
          </div>
        </Card>
      )}
    </div>
  )
}
