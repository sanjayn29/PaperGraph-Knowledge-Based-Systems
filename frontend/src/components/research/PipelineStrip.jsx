import { AlertTriangle, ArrowRight, CheckCircle2, CircleDashed, XCircle } from 'lucide-react'
import { cn } from '../../utils/cn'

const STATUS_STYLE = {
  completed: { icon: CheckCircle2, cls: 'bg-gray-100 text-gray-800 dark:bg-gray-800 dark:text-gray-200', iconCls: 'text-emerald-600 dark:text-emerald-400', sr: 'completed' },
  not_validated: { icon: AlertTriangle, cls: 'bg-amber-50 text-amber-800 dark:bg-amber-900/30 dark:text-amber-300', iconCls: 'text-amber-600 dark:text-amber-400', sr: 'trained but not used: failed validation' },
  failed: { icon: XCircle, cls: 'bg-red-50 text-red-700 dark:bg-red-900/30 dark:text-red-300', iconCls: 'text-red-600 dark:text-red-400', sr: 'failed' },
  skipped: { icon: CircleDashed, cls: 'bg-transparent text-gray-400 ring-1 ring-gray-200 ring-inset dark:text-gray-500 dark:ring-gray-800', iconCls: '', sr: 'skipped' },
}

/**
 * Pipeline stages with the status the backend recorded for this analysis
 * (``stage_status``). Records created before stage tracking fall back to the
 * stored activity flags.
 */
export function stagesFor(overview) {
  const st = overview.stage_status || {}
  const has = Object.keys(st).length > 0
  const pick = (name, legacyOn) =>
    has ? st[name] || { status: 'skipped', detail: 'Not recorded' } : { status: legacyOn ? 'completed' : 'skipped', detail: '' }
  const llmUsed = overview.llm_used ?? overview.llm_available
  return [
    { label: 'PDFs', ...pick('pdf_extraction', true) },
    { label: 'Concepts', ...pick('concept_extraction', true) },
    { label: `Temporal events (${overview.temporal_summary?.total_events ?? 0})`, ...pick('temporal_graph', true) },
    { label: 'SE-TGN', ...pick('se_tgn', overview.setgn_active) },
    { label: 'GCN', ...pick('gcn', overview.gcn_active) },
    { label: 'Ranking', ...pick('ranking', true) },
    { label: 'Gaps & evidence', ...pick('provenance', true) },
    { label: 'LLM (CREF + GIC)', ...pick('llm', llmUsed) },
    { label: 'Evaluation', ...pick('evaluation', overview.evaluation_available) },
  ]
}

export function PipelineStrip({ overview }) {
  const stages = stagesFor(overview)
  return (
    <ol className="flex flex-wrap items-center gap-1.5 text-xs" aria-label="Pipeline stages">
      {stages.map((s, i) => {
        const style = STATUS_STYLE[s.status] || STATUS_STYLE.skipped
        const Icon = style.icon
        return (
          <li key={s.label} className="flex items-center gap-1.5">
            <span
              className={cn('inline-flex items-center gap-1 rounded-md px-2 py-1', style.cls)}
              title={s.detail || undefined}
              data-status={s.status}
            >
              <Icon className={cn('h-3 w-3', style.iconCls)} aria-hidden />
              {s.label}
              <span className="sr-only">({style.sr}{s.detail ? `: ${s.detail}` : ''})</span>
            </span>
            {i < stages.length - 1 && <ArrowRight className="h-3 w-3 text-gray-300 dark:text-gray-600" aria-hidden />}
          </li>
        )
      })}
    </ol>
  )
}
