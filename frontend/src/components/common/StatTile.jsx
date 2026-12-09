import { cn } from '../../utils/cn'

export function StatTile({ label, value, hint, icon: Icon, className }) {
  return (
    <div className={cn('card p-4', className)}>
      <div className="flex items-center justify-between">
        <span className="label">{label}</span>
        {Icon && <Icon className="h-4 w-4 text-gray-400" aria-hidden />}
      </div>
      <div className="mt-2 text-2xl font-semibold tabular-nums text-gray-900 dark:text-gray-50">{value ?? '—'}</div>
      {hint && <div className="mt-0.5 truncate text-xs text-gray-500 dark:text-gray-400">{hint}</div>}
    </div>
  )
}
