import { FileText } from 'lucide-react'
import { useMemo, useState } from 'react'
import { useOutletContext } from 'react-router-dom'
import { Async, Badge, Collapsible, EmptyState, SearchInput } from '../../components/common'
import { useAnalysisSection } from '../../hooks/useAnalysisSection'
import { useDebounce } from '../../hooks/useDebounce'
import { humanize } from '../../utils/format'

const YEAR_SOURCE_LABEL = {
  manual: 'entered by user',
  citation_header: 'publication notice',
  arxiv_id: 'arXiv identifier',
  text_regex: 'text scan (low confidence)',
  pdf_creation_date: 'PDF file date (not publication date)',
  metadata: 'PDF metadata (low confidence)',
  estimated: 'estimated',
}
const LOW_CONFIDENCE = new Set(['text_regex', 'pdf_creation_date', 'metadata', 'estimated'])

export default function Papers() {
  const { analysisId } = useOutletContext()
  const resource = useAnalysisSection(analysisId, 'papers')
  return <Async resource={resource}>{(data) => <Body papers={data.papers} />}</Async>
}

function Body({ papers }) {
  const [query, setQuery] = useState('')
  const q = useDebounce(query).toLowerCase()
  const filtered = useMemo(
    () =>
      papers.filter(
        (p) => !q || `${p.title} ${p.filename} ${(p.authors || []).join(' ')} ${(p.concepts || []).join(' ')}`.toLowerCase().includes(q),
      ),
    [papers, q],
  )
  if (!papers.length) return <EmptyState icon={FileText} title="No papers processed" />
  return (
    <div className="space-y-4">
      <SearchInput value={query} onChange={setQuery} placeholder="Search titles, authors or concepts…" label="Search papers" className="max-w-md" />
      <div className="space-y-3">
        {filtered.map((p) => (
          <PaperItem key={p.paper_id} p={p} />
        ))}
      </div>
    </div>
  )
}

function PaperItem({ p }) {
  const [allConcepts, setAllConcepts] = useState(false)
  const concepts = p.concepts || []
  const abstract = p.abstract || ''
  return (
    <Collapsible
      title={
        <div className="min-w-0">
          <div className="truncate text-sm font-medium text-gray-900 dark:text-gray-100">
            <span className="mr-2 font-mono text-xs text-gray-400">{p.paper_id}</span>
            {p.title || p.filename}
          </div>
          <div className="text-xs text-gray-500 dark:text-gray-400">
            {p.year ?? 'Year unknown'} · {concepts.length} concepts · {p.filename}
          </div>
        </div>
      }
    >
      <div className="grid gap-4 md:grid-cols-3">
        <div className="md:col-span-2">
          <div className="label mb-1">Abstract</div>
          <p className="text-sm leading-relaxed text-gray-700 dark:text-gray-300">
            {abstract ? `${abstract.slice(0, 600)}${abstract.length > 600 ? '…' : ''}` : 'No abstract extracted.'}
          </p>
        </div>
        <dl className="space-y-2 text-sm">
          <div>
            <dt className="label">Year</dt>
            <dd className="text-gray-900 dark:text-gray-100">
              {p.year ?? 'Unknown'}{' '}
              {p.year_source && (
                <Badge className="ml-1" tone={LOW_CONFIDENCE.has(p.year_source) || p.year_estimated ? 'warning' : 'neutral'}>
                  {YEAR_SOURCE_LABEL[p.year_source] || humanize(p.year_source)}
                </Badge>
              )}
            </dd>
          </div>
          {p.authors?.length > 0 && (
            <div>
              <dt className="label">Authors</dt>
              <dd className="text-gray-700 dark:text-gray-300">{p.authors.join(', ')}</dd>
            </div>
          )}
        </dl>
      </div>
      {concepts.length > 0 && (
        <div className="mt-4">
          <div className="label mb-1.5">Concepts</div>
          <div className="flex flex-wrap gap-1">
            {(allConcepts ? concepts : concepts.slice(0, 10)).map((c) => (
              <Badge key={c} tone="brand">
                {c}
              </Badge>
            ))}
            {concepts.length > 10 && (
              <button onClick={() => setAllConcepts((a) => !a)} className="text-xs font-medium text-brand-600 hover:underline dark:text-brand-300">
                {allConcepts ? 'Show fewer' : `+${concepts.length - 10} more`}
              </button>
            )}
          </div>
        </div>
      )}
    </Collapsible>
  )
}
