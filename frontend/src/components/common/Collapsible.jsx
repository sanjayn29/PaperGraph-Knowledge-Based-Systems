import { ChevronDown } from 'lucide-react'
import { useId, useState } from 'react'
import { cn } from '../../utils/cn'

/** Disclosure panel (replaces st.expander). */
export function Collapsible({ title, meta, defaultOpen = false, children, className }) {
  const [open, setOpen] = useState(defaultOpen)
  const id = useId()
  return (
    <div className={cn('card overflow-hidden', className)}>
      <button
        type="button"
        aria-expanded={open}
        aria-controls={id}
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center gap-3 px-4 py-3 text-left hover:bg-gray-50 dark:hover:bg-gray-800/50"
      >
        <ChevronDown className={cn('h-4 w-4 shrink-0 text-gray-400 transition-transform', open && 'rotate-180')} aria-hidden />
        <div className="min-w-0 flex-1">{title}</div>
        {meta}
      </button>
      {open && (
        <div id={id} className="border-t border-gray-100 px-4 py-4 dark:border-gray-800">
          {children}
        </div>
      )}
    </div>
  )
}
