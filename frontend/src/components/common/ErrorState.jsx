import { AlertOctagon, RotateCw } from 'lucide-react'
import { errorMessage } from '../../services/api'
import { Button } from './Button'

export function ErrorState({ error, title = 'Something went wrong', onRetry }) {
  return (
    <div role="alert" className="flex flex-col items-center rounded-xl border border-red-200 bg-red-50/50 px-6 py-10 text-center dark:border-red-900 dark:bg-red-950/20">
      <AlertOctagon className="h-8 w-8 text-red-500" aria-hidden />
      <h3 className="mt-3 text-sm font-semibold text-gray-900 dark:text-gray-100">{title}</h3>
      <p className="mt-1 max-w-lg text-sm text-gray-600 dark:text-gray-300">{errorMessage(error)}</p>
      {onRetry && (
        <Button variant="secondary" size="sm" icon={RotateCw} className="mt-4" onClick={onRetry}>
          Try again
        </Button>
      )}
    </div>
  )
}
