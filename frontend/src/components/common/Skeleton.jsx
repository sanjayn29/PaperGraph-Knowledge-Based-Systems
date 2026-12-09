import { cn } from '../../utils/cn'

export const Skeleton = ({ className }) => (
  <div className={cn('animate-pulse rounded-md bg-gray-200 dark:bg-gray-800', className)} aria-hidden />
)

export function PageSkeleton({ tiles = 4, rows = 3 }) {
  return (
    <div className="space-y-6" role="status" aria-label="Loading">
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        {Array.from({ length: tiles }).map((_, i) => (
          <Skeleton key={i} className="h-24" />
        ))}
      </div>
      {Array.from({ length: rows }).map((_, i) => (
        <Skeleton key={i} className="h-32" />
      ))}
      <span className="sr-only">Loading…</span>
    </div>
  )
}
