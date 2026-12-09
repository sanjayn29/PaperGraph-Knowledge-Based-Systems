import { SearchCheck, Sigma } from 'lucide-react'
import { useState } from 'react'
import { Link, useOutletContext } from 'react-router-dom'
import { Async, Badge, Button, Card, CardBody, Collapsible, EmptyState, ScoreBar, StatTile } from '../../components/common'
import { useAnalysisSection } from '../../hooks/useAnalysisSection'
import { fmt } from '../../utils/format'

// Weights shown for reading only — scores come from services/research_gap_detector.py.
const COMPONENTS = [
  ['Semantic compatibility', 'semantic_score', '30%'],
  ['Temporal emergence', 'temporal_score', '25%'],
  ['Structural opportunity', 'structural_score', '20%'],
  ['Cross-domain potential', 'cross_domain_score', '15%'],
  ['Novelty potential', 'novelty_score', '10%'],
]

export default function ResearchGaps() {
  const { analysisId } = useOutletContext()
  const resource = useAnalysisSection(analysisId, 'research-gaps')
  return <Async resource={resource}>{(data) => <GapsBody data={data} />}</Async>
}

function GapsBody({ data }) {
  const [showAll, setShowAll] = useState(false)
  if (!data.available)
    return (
      <EmptyState
        icon={SearchCheck}
        title="Research gaps not available"
        description="This saved analysis was created before research gap detection was added. Run a new analysis to compute gaps."
      />
    )
  const gaps = data.research_gaps
  const visible = showAll ? gaps : gaps.slice(0, 10)
  return (
    <div className="space-y-6">
      <p className="text-sm text-gray-600 dark:text-gray-300">
        Concept pairs with strong semantic compatibility and high individual importance, yet minimal direct co-occurrence in the current corpus.
      </p>
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <StatTile label="Total gaps detected" value={data.total} />
        <StatTile label="Average gap score" value={data.average_gap_score == null ? '—' : fmt(data.average_gap_score, 2)} />
        <StatTile label="High-potential candidates" value={data.high_potential_count} />
      </div>
      <Card>
        <CardBody className="flex gap-3">
          <Sigma className="mt-0.5 h-4 w-4 shrink-0 text-gray-400" aria-hidden />
          <div className="text-xs text-gray-600 dark:text-gray-400">
            <div className="font-mono text-gray-800 dark:text-gray-200">
              Research Gap Score = 0.30 × Semantic Compatibility + 0.25 × Temporal Emergence + 0.20 × Structural Opportunity + 0.15 × Cross-Domain
              Potential + 0.10 × Novelty Potential
            </div>
            <p className="mt-1">Scores are computed on the backend; gaps are candidates within the uploaded corpus, not scientifically validated gaps.</p>
          </div>
        </CardBody>
      </Card>

      {gaps.length === 0 ? (
        <EmptyState icon={SearchCheck} title="No prominent research gaps" description="No gaps were detected above the significance threshold." />
      ) : (
        <div className="space-y-3">
          {visible.map((g, i) => (
            <Collapsible
              key={g.gap_id || i}
              defaultOpen={i === 0}
              title={
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-xs font-semibold text-gray-400">#{i + 1}</span>
                  <span className="text-sm font-medium text-gray-900 dark:text-gray-100">
                    {g.concept_a} ↔ {g.concept_b}
                  </span>
                  <Badge tone={g.status === 'high_potential_candidate' ? 'success' : 'brand'}>
                    {g.status === 'high_potential_candidate' ? 'High-potential candidate' : 'Candidate gap'}
                  </Badge>
                </div>
              }
              meta={<span className="text-sm font-semibold tabular-nums text-gray-900 dark:text-gray-100">{fmt(g.gap_score, 2)}</span>}
            >
              <div className="space-y-4">
                <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-gray-500 dark:text-gray-400">
                  <span>
                    Domains: <strong className="text-gray-700 dark:text-gray-300">{g.domain_a} ↔ {g.domain_b}</strong>
                  </span>
                  <span>
                    Existing connections: <strong className="text-gray-700 dark:text-gray-300">{g.existing_connections ?? 0}</strong>
                  </span>
                </div>
                {g.explanation && <p className="text-sm text-gray-700 dark:text-gray-300">{g.explanation}</p>}
                <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
                  {COMPONENTS.map(([label, key, w]) => (
                    <ScoreBar key={key} label={`${label} (${w})`} value={g[key]} />
                  ))}
                </div>
                {g.supporting_papers?.length > 0 && (
                  <div>
                    <div className="mb-1 text-xs font-semibold text-gray-700 dark:text-gray-300">Contextual papers in corpus</div>
                    <ul className="list-disc space-y-0.5 pl-5 text-xs text-gray-600 dark:text-gray-400">
                      {g.supporting_papers.map((p, j) => (
                        <li key={j}>
                          <strong className="text-gray-800 dark:text-gray-200">{p.title || 'Untitled'}</strong> ({p.year ?? 'N/A'}) — mentions{' '}
                          {(p.contains || []).join(', ')}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
                <Link
                  to={`../evidence?c=${encodeURIComponent(`${g.concept_a} + ${g.concept_b}`)}`}
                  className="inline-block text-xs font-medium text-brand-600 hover:underline dark:text-brand-300"
                >
                  View evidence trail (if this pair is a ranked candidate) →
                </Link>
              </div>
            </Collapsible>
          ))}
          {gaps.length > 10 && (
            <Button variant="secondary" size="sm" onClick={() => setShowAll((s) => !s)}>
              {showAll ? 'Show top 10' : `Show all ${gaps.length} gaps`}
            </Button>
          )}
        </div>
      )}
    </div>
  )
}
