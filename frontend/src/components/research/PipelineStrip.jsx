import { ArrowRight, CheckCircle2, CircleDashed } from 'lucide-react'
import { cn } from '../../utils/cn'

/** Pipeline stages and which optional ones ran for this analysis. */
export function PipelineStrip({ overview }) {
  const llm = overview.llm_available
  const stages = [
    { label: 'PDFs', on: true },
    { label: 'Concepts', on: true },
    { label: `Temporal events (${overview.temporal_summary?.total_events ?? 0})`, on: true },
    { label: 'SE-TGN', on: overview.setgn_active, optional: true },
    { label: 'Candidates', on: true },
    { label: 'CREF', on: llm, optional: true },
    { label: 'GIC', on: llm, optional: true },
    { label: 'Evaluation', on: overview.evaluation_available, optional: true },
  ]
  return (
    <ol className="flex flex-wrap items-center gap-1.5 text-xs" aria-label="Pipeline stages">
      {stages.map((s, i) => (
        <li key={s.label} className="flex items-center gap-1.5">
          <span
            className={cn(
              'inline-flex items-center gap-1 rounded-md px-2 py-1',
              s.on
                ? 'bg-gray-100 text-gray-800 dark:bg-gray-800 dark:text-gray-200'
                : 'bg-transparent text-gray-400 ring-1 ring-gray-200 ring-inset dark:text-gray-500 dark:ring-gray-800',
            )}
            title={s.optional && !s.on ? 'Not active for this analysis' : undefined}
          >
            {s.on ? (
              <CheckCircle2 className="h-3 w-3 text-emerald-600 dark:text-emerald-400" aria-hidden />
            ) : (
              <CircleDashed className="h-3 w-3" aria-hidden />
            )}
            {s.label}
            {!s.on && <span className="sr-only">(inactive)</span>}
          </span>
          {i < stages.length - 1 && <ArrowRight className="h-3 w-3 text-gray-300 dark:text-gray-600" aria-hidden />}
        </li>
      ))}
    </ol>
  )
}
