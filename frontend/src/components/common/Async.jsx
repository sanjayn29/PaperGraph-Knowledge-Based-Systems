import { ErrorState } from './ErrorState'
import { PageSkeleton } from './Skeleton'

/** Renders loading skeleton / error state / children(data) for a useResource result. */
export function Async({ resource, skeleton, children }) {
  const { data, error, loading, reload } = resource
  if (error) return <ErrorState error={error} onRetry={reload} />
  if (loading || data === undefined) return skeleton ?? <PageSkeleton />
  return children(data)
}
