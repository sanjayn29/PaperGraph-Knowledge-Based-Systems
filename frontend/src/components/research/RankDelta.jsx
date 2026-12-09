import { ArrowDown, ArrowUp, Minus } from 'lucide-react'

export function RankDelta({ delta, originalRank }) {
  if (!delta)
    return (
      <span className="inline-flex items-center gap-0.5 text-xs text-gray-400">
        <Minus className="h-3 w-3" aria-hidden /> no change
      </span>
    )
  const up = delta > 0
  const Icon = up ? ArrowUp : ArrowDown
  return (
    <span className={`inline-flex items-center gap-0.5 text-xs font-semibold ${up ? 'text-emerald-600 dark:text-emerald-400' : 'text-red-600 dark:text-red-400'}`}>
      <Icon className="h-3 w-3" aria-hidden />
      {up ? `+${delta}` : delta}
      <span className="font-normal text-gray-500 dark:text-gray-400"> (orig. #{originalRank})</span>
    </span>
  )
}
