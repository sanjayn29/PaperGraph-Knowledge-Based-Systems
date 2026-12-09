import { Bot, ChevronRight, FileText, Network, Waypoints } from 'lucide-react'
import { Link } from 'react-router-dom'
import { formatDate } from '../../utils/format'
import { Badge } from '../common'

export function HistoryList({ analyses }) {
  return (
    <ul className="divide-y divide-gray-100 dark:divide-gray-800">
      {analyses.map((a) => (
        <li key={a.analysis_id}>
          <Link
            to={`/analysis/${a.analysis_id}/insights`}
            className="group flex items-center gap-4 px-5 py-3.5 hover:bg-gray-50 dark:hover:bg-gray-800/40"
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
              <Badge tone={a.llm_available ? 'brand' : 'neutral'} icon={Bot}>
                {a.llm_available ? 'LLM' : 'Graph only'}
              </Badge>
              {a.analysis_mode && (
                <span className="max-w-[16rem] truncate text-[11px] text-gray-400" title={a.analysis_mode}>
                  {a.analysis_mode}
                </span>
              )}
            </div>
            <ChevronRight className="h-4 w-4 shrink-0 text-gray-300 group-hover:text-gray-500" aria-hidden />
          </Link>
        </li>
      ))}
    </ul>
  )
}
