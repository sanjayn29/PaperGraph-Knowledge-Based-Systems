import { ShieldAlert } from 'lucide-react'
import { cn } from '../../utils/cn'

export const DISCLAIMER_TEXT =
  'This system identifies potentially interesting relationships within the uploaded research papers. ' +
  'It does not prove that a relationship is scientifically novel or that the generated research direction ' +
  'is experimentally validated. Results are exploratory and should be treated as candidate directions for human expert review.'

export function Disclaimer({ title = 'Academic disclaimer', children, className }) {
  return (
    <aside
      className={cn(
        'flex gap-3 rounded-xl border border-amber-200 bg-amber-50/60 p-4 text-sm text-amber-900 dark:border-amber-900/60 dark:bg-amber-950/20 dark:text-amber-200',
        className,
      )}
    >
      <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
      <div>
        <strong className="font-semibold">{title}: </strong>
        {children ?? DISCLAIMER_TEXT}
      </div>
    </aside>
  )
}
