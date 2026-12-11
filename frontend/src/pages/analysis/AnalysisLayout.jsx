import { AlertTriangle, Bot, Clock3, FileText, Network, Save, Target, Waypoints } from 'lucide-react'
import { Suspense, useEffect } from 'react'
import { NavLink, Outlet, useParams } from 'react-router-dom'
import { Badge, Collapsible, ErrorState, PageSkeleton, Skeleton, StatTile } from '../../components/common'
import { PipelineStrip } from '../../components/research/PipelineStrip'
import { useAnalysisSection } from '../../hooks/useAnalysisSection'
import { cn } from '../../utils/cn'
import { formatDate, stripEmoji } from '../../utils/format'
import { ANALYSIS_SECTIONS } from '../../utils/sections'
import { KEYS, storage } from '../../utils/storage'

/** Shared header for all result pages of one analysis (replaces the Streamlit result tabs). */
export default function AnalysisLayout() {
  const { analysisId } = useParams()
  const overview = useAnalysisSection(analysisId, 'overview')
  const notFound = overview.error?.response?.status === 404

  // Remember the last analysis that actually exists (restored after refresh / on the dashboard).
  useEffect(() => {
    if (overview.data) storage.set(KEYS.lastAnalysis, analysisId)
    else if (notFound && storage.get(KEYS.lastAnalysis) === analysisId) storage.remove(KEYS.lastAnalysis)
  }, [overview.data, notFound, analysisId])

  if (overview.error) {
    return (
      <ErrorState
        title={notFound ? 'Analysis not found' : 'Could not load analysis'}
        error={overview.error}
        onRetry={overview.reload}
      />
    )
  }
  const o = overview.data
  return (
    <div className="space-y-6">
      {o ? <Header o={o} /> : <Skeleton className="h-40" />}

      {/* Section tabs — the sidebar carries these on large screens */}
      <nav className="-mx-4 overflow-x-auto px-4 lg:hidden" aria-label="Analysis sections">
        <ul className="flex w-max gap-1 border-b border-gray-200 dark:border-gray-800">
          {ANALYSIS_SECTIONS.map((s) => (
            <li key={s.path}>
              <NavLink
                to={s.path}
                className={({ isActive }) =>
                  cn(
                    '-mb-px flex items-center gap-1.5 border-b-2 px-3 py-2 text-xs font-medium whitespace-nowrap',
                    isActive
                      ? 'border-brand-600 text-brand-700 dark:border-brand-400 dark:text-brand-200'
                      : 'border-transparent text-gray-500 hover:text-gray-800 dark:text-gray-400 dark:hover:text-gray-200',
                  )
                }
              >
                <s.icon className="h-3.5 w-3.5" aria-hidden />
                {s.label}
              </NavLink>
            </li>
          ))}
        </ul>
      </nav>

      {o ? (
        <Suspense fallback={<PageSkeleton />}>
          <Outlet context={{ analysisId, overview: o }} />
        </Suspense>
      ) : (
        <PageSkeleton />
      )}
    </div>
  )
}

function Header({ o }) {
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="label mb-1">Analysis results</div>
          <h1 className="truncate text-xl font-semibold tracking-tight text-gray-900 dark:text-gray-50" title={o.top_connection}>
            {o.top_connection || o.analysis_id}
          </h1>
          <p className="mt-1 text-xs text-gray-500 dark:text-gray-400">
            {formatDate(o.created_at)} · <span className="font-mono">{o.analysis_id}</span>
          </p>
        </div>
        <div className="flex flex-wrap gap-1.5">
          <Badge tone="brand">{o.analysis_mode}</Badge>
          <Badge tone={o.llm_used ? 'success' : 'warning'} icon={Bot}>
            {o.llm_used ? 'LLM evaluation used' : o.llm_available ? 'LLM configured — output not used' : 'LLM evaluation inactive'}
          </Badge>
          {!String(o.analysis_id).startsWith('analysis_unsaved_') && (
            <Badge tone="success" icon={Save}>
              Saved to history
            </Badge>
          )}
        </div>
      </div>
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
        <StatTile label="Papers analyzed" value={o.paper_count} icon={FileText} />
        <StatTile label="Concepts found" value={o.concept_count} icon={Waypoints} />
        <StatTile label="Relationships" value={o.relationship_count} icon={Network} />
        <StatTile label="Temporal events" value={o.temporal_summary?.total_events ?? 0} icon={Clock3} />
        <StatTile label="Candidates" value={o.candidate_count} icon={Target} />
      </div>
      <div className="card px-4 py-3">
        <PipelineStrip overview={o} />
      </div>
      {o.warnings?.length > 0 && (
        <Collapsible
          title={
            <span className="inline-flex items-center gap-2 text-sm text-amber-700 dark:text-amber-400">
              <AlertTriangle className="h-4 w-4" aria-hidden /> {o.warnings.length} pipeline notice{o.warnings.length > 1 ? 's' : ''}
            </span>
          }
        >
          <ul className="list-disc space-y-1 pl-5 text-sm text-gray-700 dark:text-gray-300">
            {o.warnings.map((w, i) => (
              <li key={i}>{stripEmoji(w)}</li>
            ))}
          </ul>
        </Collapsible>
      )}
    </div>
  )
}
