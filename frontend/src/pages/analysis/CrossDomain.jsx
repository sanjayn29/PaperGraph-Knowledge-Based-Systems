import { GitFork } from 'lucide-react'
import { useMemo, useState } from 'react'
import { Link, useOutletContext } from 'react-router-dom'
import { SimpleBarChart } from '../../components/charts/SimpleBarChart'
import { Async, Card, CardBody, CardHeader, EmptyState, ScoreBar, Select } from '../../components/common'
import { useAnalysisSection } from '../../hooks/useAnalysisSection'
import { domainColorVar } from '../../utils/domains'
import { fmt } from '../../utils/format'

export default function CrossDomain() {
  const { analysisId } = useOutletContext()
  const resource = useAnalysisSection(analysisId, 'cross-domain')
  return <Async resource={resource}>{(data) => <Body data={data} />}</Async>
}

function Body({ data }) {
  const [pair, setPair] = useState('all')
  const filtered = useMemo(
    () => (pair === 'all' ? data.discoveries : data.discoveries.filter((d) => `${d.domain_a} ↔ ${d.domain_b}` === pair)),
    [data.discoveries, pair],
  )
  const counts = Object.fromEntries(data.domain_distribution.map((d) => [d.domain, d.count]))

  return (
    <div className="space-y-6">
      <p className="text-sm text-gray-600 dark:text-gray-300">
        Ranked candidate pairs whose concepts were classified into two different domains. Concepts whose domain is uncertain are not
        included. Scores are heuristic and describe this corpus only.
      </p>

      <Card>
        <CardHeader
          title={`Scientific domains (${data.domains.length})`}
          description="Concepts are classified by keyword match or embedding similarity; the rest are marked Uncertain"
        />
        <CardBody>
          <ul className="grid gap-2 sm:grid-cols-2 lg:grid-cols-5">
            {data.domains.map((d) => (
              <li key={d} className="flex items-center gap-2 rounded-lg border border-gray-200 px-2.5 py-2 text-xs dark:border-gray-800">
                <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: domainColorVar(d, data.domains) }} aria-hidden />
                <span className="min-w-0 flex-1 truncate text-gray-700 dark:text-gray-300" title={d}>
                  {d}
                </span>
                <span className="tabular-nums font-semibold text-gray-900 dark:text-gray-100">{counts[d] ?? 0}</span>
              </li>
            ))}
          </ul>
        </CardBody>
      </Card>

      {data.domain_distribution.length > 0 && (
        <SimpleBarChart
          title="Domain distribution"
          description="Number of extracted concepts per domain"
          data={data.domain_distribution}
          xKey="domain"
          yKey="count"
          xLabel="Domain"
          yLabel="Concepts"
          horizontal
        />
      )}

      {data.formula && <p className="text-xs text-gray-500 dark:text-gray-400">{data.formula}</p>}

      {!data.available ? (
        <EmptyState icon={GitFork} title="Cross-domain discovery not available" description="This saved analysis predates cross-domain discovery." />
      ) : data.discoveries.length === 0 ? (
        <EmptyState icon={GitFork} title="No strong cross-domain discoveries" description="No candidate pair bridged two domains above the score threshold." />
      ) : (
        <>
          <Select
            label="Filter by discipline bridge"
            value={pair}
            onChange={setPair}
            options={[{ value: 'all', label: 'All domain pairs' }, ...data.domain_pairs.map((p) => ({ value: p, label: p }))]}
            className="max-w-sm"
          />
          <ul className="grid gap-4 md:grid-cols-2">
            {filtered.map((d, i) => (
              <li key={i} className="card space-y-3 p-4">
                <div className="flex items-start justify-between gap-3">
                  <h3 className="text-sm font-semibold text-gray-900 dark:text-gray-100">
                    {d.concept_a} <span className="text-gray-400">↔</span> {d.concept_b}
                  </h3>
                  <div className="text-right">
                    <div className="text-lg font-semibold tabular-nums text-gray-900 dark:text-gray-50">{fmt(d.cross_domain_score)}</div>
                    <div className="text-[11px] text-gray-500">heuristic cross-domain score</div>
                  </div>
                </div>
                <div className="flex flex-wrap items-center gap-2 text-xs text-gray-600 dark:text-gray-300">
                  <DomainChip domain={d.domain_a} domains={data.domains} /> ⇄ <DomainChip domain={d.domain_b} domains={data.domains} />
                </div>
                <div className="grid gap-2 sm:grid-cols-2">
                  {d.semantic_compatibility != null && <ScoreBar label="Semantic compatibility" value={d.semantic_compatibility} />}
                  <ScoreBar label="Interdisciplinary distance" value={d.domain_distance} />
                  {d.gap_score != null && <ScoreBar label="Research-gap score" value={d.gap_score} />}
                </div>
                <p className="text-xs text-gray-500 dark:text-gray-400">
                  Base candidate score {fmt(d.base_candidate_score)}.{' '}
                  {d.components_used?.length
                    ? `Components used: ${d.components_used.join(', ')} (weights renormalised over these).`
                    : data.formula || ''}
                  {d.domain_distance_source ? ` Domain distance from ${d.domain_distance_source}.` : ''}
                </p>
                <Link
                  to={`../evidence?c=${encodeURIComponent(`${d.concept_a} + ${d.concept_b}`)}`}
                  className="inline-block text-xs font-medium text-brand-600 hover:underline dark:text-brand-300"
                >
                  Supporting evidence →
                </Link>
              </li>
            ))}
          </ul>
        </>
      )}
    </div>
  )
}

const DomainChip = ({ domain, domains }) => (
  <span className="inline-flex items-center gap-1.5 rounded-full bg-gray-100 px-2 py-0.5 dark:bg-gray-800">
    <span className="h-2 w-2 rounded-full" style={{ background: domainColorVar(domain, domains) }} aria-hidden />
    {domain}
  </span>
)
