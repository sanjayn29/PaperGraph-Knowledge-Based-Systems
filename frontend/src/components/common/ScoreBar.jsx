import { cn } from '../../utils/cn'

/** Horizontal meter for a bounded score. Value text is always shown (never colour alone). */
export function ScoreBar({ label, value, max = 1, display, color = 'var(--series-1)', className }) {
  const n = Number(value)
  const width = Number.isFinite(n) ? Math.max(0, Math.min(100, (n / max) * 100)) : 0
  return (
    <div className={cn('space-y-1', className)}>
      <div className="flex items-baseline justify-between gap-2 text-xs">
        <span className="text-gray-600 dark:text-gray-400">{label}</span>
        <span className="font-semibold tabular-nums text-gray-900 dark:text-gray-100">
          {display ?? (Number.isFinite(n) ? n.toFixed(2) : 'N/A')}
        </span>
      </div>
      <div
        className="h-1.5 overflow-hidden rounded-full bg-gray-100 dark:bg-gray-800"
        role="meter"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={max}
        aria-valuenow={Number.isFinite(n) ? n : undefined}
      >
        <div className="h-full rounded-full transition-[width] duration-500" style={{ width: `${width}%`, background: color }} />
      </div>
    </div>
  )
}
