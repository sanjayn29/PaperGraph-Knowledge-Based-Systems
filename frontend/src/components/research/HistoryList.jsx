import { Bot, ChevronRight, FileText, Network, Trash2, Waypoints } from 'lucide-react'
import { Link } from 'react-router-dom'
import { formatDate } from '../../utils/format'
import { Badge } from '../common'

/** Saved analyses. ``onDelete`` (optional) adds a delete button per row. */
export function HistoryList({ analyses, onDelete, deleting }) {
  return (
    <ul className="divide-y divide-gray-100 dark:divide-gray-800">
      {analyses.map((a) => (
        <li key={a.analysis_id} className="flex items-center">
          <Link
            to={`/analysis/${a.analysis_id}/insights`}
            className="group flex min-w-0 flex-1 items-center gap-4 px-5 py-3.5 hover:bg-gray-50 dark:hover:bg-gray-800/40"
          >
            <div className="min-w-0 flex-1">
              <div className="truncate text-sm font-medium text-gray-900 dark:text-gray-100">
                {a.top_connection || a.analysis_id}
              </div>
              <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-gray-500 dark:text-gray-400">
                <span>{formatDate(a.created_at)}</span>
                <span className="inline-flex items-center gap-1">
                  <FileText className="h-3 w-3" aria-hidden /> {a.paper_count} papers
                </span>
                <span className="inline-flex items-center gap-1">
                  <Waypoints className="h-3 w-3" aria-hidden /> {a.concept_count} concepts
                </span>
                <span className="inline-flex items-center gap-1">
                  <Network className="h-3 w-3" aria-hidden /> {a.relationship_count} relationships
                </span>
              </div>
            </div>
            <div className="hidden shrink-0 flex-col items-end gap-1 sm:flex">
              <Badge tone={a.llm_used ?? a.llm_available ? 'brand' : 'neutral'} icon={Bot}>
                {a.llm_used ?? a.llm_available ? 'LLM' : 'Graph only'}
              </Badge>
              {a.analysis_mode && (
                <span className="max-w-[16rem] truncate text-[11px] text-gray-400" title={a.analysis_mode}>
                  {a.analysis_mode}
                </span>
              )}
            </div>
            <ChevronRight className="h-4 w-4 shrink-0 text-gray-300 group-hover:text-gray-500" aria-hidden />
          </Link>
          {onDelete && (
            <button
              type="button"
              onClick={() => onDelete(a)}
              disabled={deleting === a.analysis_id}
              className="mr-3 rounded-lg p-2 text-gray-400 hover:bg-red-50 hover:text-red-600 disabled:opacity-50 dark:hover:bg-red-950/30"
              aria-label={`Delete analysis ${a.top_connection || a.analysis_id}`}
            >
              <Trash2 className="h-4 w-4" aria-hidden />
            </button>
          )}
        </li>
      ))}
    </ul>
  )
}
