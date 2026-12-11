import { ArrowRight, Boxes, Cpu, GitFork, History as HistoryIcon, Layers, Network, SearchCheck, Target, Upload, Waypoints } from 'lucide-react'
import { Link } from 'react-router-dom'
import { SimpleBarChart } from '../components/charts/SimpleBarChart'
import { Async, Badge, Card, CardBody, CardHeader, Disclaimer, EmptyState, ErrorState, PageHeader, Skeleton, StatTile } from '../components/common'
import { HistoryList } from '../components/research/HistoryList'
import { PipelineStrip } from '../components/research/PipelineStrip'
import { useConfig } from '../context/ConfigContext'
import { useAnalysisSection } from '../hooks/useAnalysisSection'
import { useLocalStorage } from '../hooks/useLocalStorage'
import { useResource } from '../hooks/useResource'
import { api } from '../services/api'
import { formatDate } from '../utils/format'
import { KEYS } from '../utils/storage'

export default function Dashboard() {
  const history = useResource('history', api.history)
  const [lastAnalysis] = useLocalStorage(KEYS.lastAnalysis, null)
  const latestId = lastAnalysis || history.data?.analyses?.[0]?.analysis_id || null

  return (
    <>
      <PageHeader
        title="Dashboard"
        description="Discover potentially underexplored connections between concepts in 5–10 uploaded research papers."
        actions={
          <Link
            to="/upload"
            className="inline-flex h-9 items-center gap-2 rounded-lg bg-brand-600 px-3.5 text-sm font-medium text-white hover:bg-brand-700"
          >
            <Upload className="h-4 w-4" aria-hidden /> New analysis
          </Link>
        }
      />
      <div className="space-y-6">
        <Async resource={history} skeleton={<Skeleton className="h-24" />}>
          {(data) => (
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
              <StatTile label="Saved analyses" value={data.stats.total_analyses} icon={HistoryIcon} />
              <StatTile label="Papers uploaded (all analyses)" value={data.stats.total_papers_analyzed} icon={Layers} />
              <StatTile label="Concepts extracted (all analyses)" value={data.stats.total_concepts_found} icon={Waypoints} />
            </div>
          )}
        </Async>

        {latestId ? (
          <LatestAnalysis analysisId={latestId} />
        ) : (
          history.data && (
            <EmptyState
              icon={Upload}
              title="No analyses yet"
              description="Upload 5–10 research PDFs to build a concept graph and rank candidate connections."
              action={
                <Link to="/upload" className="text-sm font-medium text-brand-600 hover:underline dark:text-brand-300">
                  Start a new analysis
                </Link>
              }
            />
          )
        )}

        <div className="grid gap-6 lg:grid-cols-3">
          <Card className="lg:col-span-2">
            <CardHeader
              title="Recent analyses"
              icon={HistoryIcon}
              actions={
                <Link to="/history" className="text-xs font-medium text-brand-600 hover:underline dark:text-brand-300">
                  View all
                </Link>
              }
            />
            {history.data?.analyses?.length ? (
              <HistoryList analyses={history.data.analyses.slice(0, 5)} />
            ) : (
              <p className="p-5 text-sm text-gray-500 dark:text-gray-400">{history.loading ? 'Loading…' : 'No saved analyses.'}</p>
            )}
          </Card>
          <ModelInfo />
        </div>
        <Disclaimer />
      </div>
    </>
  )
}

function LatestAnalysis({ analysisId }) {
  const overview = useAnalysisSection(analysisId, 'overview')
  if (overview.error?.response?.status === 404) return null // stale pointer to a removed record
  if (overview.error) return <ErrorState error={overview.error} onRetry={overview.reload} />
  const o = overview.data
  if (!o) return <Skeleton className="h-64" />
  const gs = o.graph_summary || {}
  return (
    <section className="space-y-4" aria-labelledby="latest-heading">
      <div className="flex flex-wrap items-end justify-between gap-2">
        <div>
          <h2 id="latest-heading" className="text-sm font-semibold text-gray-900 dark:text-gray-100">
            Latest analysis
          </h2>
          <p className="text-xs text-gray-500 dark:text-gray-400">
            {formatDate(o.created_at)} · {o.analysis_mode}
          </p>
        </div>
        <Link
          to={`/analysis/${analysisId}/insights`}
          className="inline-flex items-center gap-1 text-sm font-medium text-brand-600 hover:underline dark:text-brand-300"
        >
          Open results <ArrowRight className="h-4 w-4" aria-hidden />
        </Link>
      </div>
      <div className="grid grid-cols-2 gap-4 md:grid-cols-3 xl:grid-cols-6">
        <StatTile label="Papers" value={o.paper_count} icon={Layers} />
        <StatTile label="Concepts" value={o.concept_count} icon={Waypoints} />
        <StatTile label="Graph nodes / edges" value={`${gs.node_count ?? '—'} / ${gs.edge_count ?? '—'}`} icon={Network} />
        <StatTile label="Candidates" value={o.candidate_count} icon={Target} />
        <StatTile label="Research gaps" value={o.sections.research_gaps ? o.research_gap_count : 'N/A'} icon={SearchCheck} hint={o.sections.research_gaps ? `${o.high_potential_gap_count} high-potential` : 'Not in this record'} />
        <StatTile label="Cross-domain" value={o.sections.cross_domain ? o.cross_domain_count : 'N/A'} icon={GitFork} />
      </div>
      <Card>
        <CardBody className="space-y-3">
          <PipelineStrip overview={o} />
          {o.top_connection && (
            <p className="text-sm text-gray-600 dark:text-gray-300">
              Top candidate connection: <strong className="text-gray-900 dark:text-gray-100">{o.top_connection}</strong>
            </p>
          )}
        </CardBody>
      </Card>
      <div className="grid gap-6 lg:grid-cols-2">
        {o.top_candidates.length > 0 && (
          <SimpleBarChart
            title="Top candidate scores"
            description="candidate_score of the ten highest-ranked connections (original ranking)"
            data={o.top_candidates}
            xKey="connection"
            yKey="candidate_score"
            xLabel="Connection"
            yLabel="Candidate score"
            horizontal
            valueFormat={(v) => Number(v).toFixed(3)}
          />
        )}
        {o.domain_distribution.length > 0 && (
          <SimpleBarChart
            title="Concepts per scientific domain"
            description="Domain classification of every extracted concept"
            data={o.domain_distribution}
            xKey="domain"
            yKey="count"
            xLabel="Domain"
            yLabel="Concepts"
            horizontal
          />
        )}
      </div>
    </section>
  )
}

function ModelInfo() {
  const { data } = useConfig()
  const s = data?.status
  const rows = s
    ? [
        ['SE-TGN temporal model', s.se_tgn, s.se_tgn ? 'PyTorch available — used in ranking only when validated' : 'PyTorch not installed — graph + semantic ranking'],
        ['GCN link model', s.gcn, s.gcn ? 'PyTorch Geometric available — used in ranking only when validated' : 'PyTorch Geometric not installed'],
        ['Sentence embeddings', s.embeddings, 'all-MiniLM-L6-v2 (384-d)'],
        ['Gemini (CREF / GIC / assistant)', s.llm, s.llm ? s.llm_model : s.llm_label],
        ['Evaluation metrics', s.sklearn, 'scikit-learn'],
      ]
    : []
  return (
    <Card>
      <CardHeader title="Model availability" icon={Cpu} description="Components detected on the backend" />
      <CardBody className="space-y-3">
        {!s && <Skeleton className="h-32" />}
        {rows.map(([name, on, detail]) => (
          <div key={name} className="flex items-start justify-between gap-3">
            <div className="min-w-0">
              <div className="text-sm text-gray-900 dark:text-gray-100">{name}</div>
              <div className="truncate text-xs text-gray-500 dark:text-gray-400" title={detail}>
                {detail}
              </div>
            </div>
            <Badge tone={on ? 'success' : 'neutral'} icon={Boxes}>
              {on ? 'Active' : 'Inactive'}
            </Badge>
          </div>
        ))}
      </CardBody>
    </Card>
  )
}
