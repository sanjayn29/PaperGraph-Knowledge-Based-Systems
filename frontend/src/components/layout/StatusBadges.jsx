import { useConfig } from '../../context/ConfigContext'
import { cn } from '../../utils/cn'

function Dot({ on, warn }) {
  return (
    <span
      className={cn('h-2 w-2 shrink-0 rounded-full', on ? 'bg-emerald-500' : warn ? 'bg-amber-500' : 'bg-gray-400 dark:bg-gray-600')}
      aria-hidden
    />
  )
}

/** Component availability (mirrors the Streamlit sidebar status badges). */
export function StatusBadges({ collapsed }) {
  const { data } = useConfig()
  const s = data?.status
  if (!s) return null
  const items = [
    { label: 'SE-TGN', on: s.se_tgn },
    { label: 'GCN baseline', on: s.gcn },
    { label: 'Embeddings', on: s.embeddings },
    { label: 'LLM (Gemini)', on: s.llm, warn: !s.llm, title: s.llm_label },
  ]
  return (
    <ul className={cn('space-y-1.5', collapsed && 'flex flex-col items-center')} aria-label="Component status">
      {items.map((it) => (
        <li
          key={it.label}
          className="flex items-center gap-2 text-xs text-gray-600 dark:text-gray-400"
          title={it.title || `${it.label} ${it.on ? 'active' : 'inactive'}`}
        >
          <Dot on={it.on} warn={it.warn} />
          {!collapsed && (
            <span>
              {it.label} <span className="text-gray-400 dark:text-gray-500">· {it.on ? 'Active' : 'Inactive'}</span>
            </span>
          )}
          {collapsed && <span className="sr-only">{`${it.label} ${it.on ? 'active' : 'inactive'}`}</span>}
        </li>
      ))}
    </ul>
  )
}
