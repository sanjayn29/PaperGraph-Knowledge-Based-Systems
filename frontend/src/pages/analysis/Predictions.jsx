import { Brain, Info, Target } from 'lucide-react'
import { useMemo, useState } from 'react'
import { Link, useOutletContext } from 'react-router-dom'
import {
  Async,
  Badge,
  Button,
  Card,
  Drawer,
  EmptyState,
  Pagination,
  ScoreBar,
  SearchInput,
  SegmentedControl,
  Select,
} from '../../components/common'
import { FeedbackButtons } from '../../components/research/FeedbackButtons'
import { RankDelta } from '../../components/research/RankDelta'
import { useConfig } from '../../context/ConfigContext'
import { useToast } from '../../context/ToastContext'
import { useAnalysisSection } from '../../hooks/useAnalysisSection'
import { useDebounce } from '../../hooks/useDebounce'
import { setCached } from '../../hooks/useResource'
import { api, errorMessage } from '../../services/api'
import { fmt } from '../../utils/format'

const PAGE = 10
// Same confirmation messages as the original interface.
const FEEDBACK_TOAST = {
  interesting: 'Feedback recorded! Rerank will reflect this.',
  highly_relevant: 'Marked as High Value!',
  not_relevant: 'Downvoted candidate.',
  saved: 'Saved to favorites.',
}

const SORTS = [
  { value: 'rank', label: 'Rank' },
  { value: 'candidate_score', label: 'Candidate score' },
  { value: 'setgn_score', label: 'SE-TGN score' },
  { value: 'semantic_similarity', label: 'Semantic similarity' },
  { value: 'graph_score', label: 'Graph score' },
]

export default function Predictions() {
  const { analysisId } = useOutletContext()
  const original = useAnalysisSection(analysisId, 'predictions')
  const personalized = useAnalysisSection(analysisId, 'personalized-ranking')
  const [view, setView] = useState('original')

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold text-gray-900 dark:text-gray-100">Candidate concept connections</h2>
          {original.data && (
            <p className="text-xs text-gray-500 dark:text-gray-400">
              Analysis mode: <code className="font-mono">{original.data.analysis_mode}</code>
            </p>
          )}
        </div>
        <SegmentedControl
          label="Ranking view"
          value={view}
          onChange={setView}
          options={[
            { value: 'original', label: 'Original ranking (base model)' },
            { value: 'personalized', label: 'Personalized ranking (human-in-the-loop)' },
          ]}
        />
      </div>
      <Async resource={original}>
        {(orig) => (
          <Async resource={personalized}>
            {(pers) => <CandidateList analysisId={analysisId} view={view} original={orig.candidates} personalized={pers} />}
          </Async>
        )}
      </Async>
    </div>
  )
}

function CandidateList({ analysisId, view, original, personalized }) {
  const toast = useToast()
  const { data: config } = useConfig()
  const [query, setQuery] = useState('')
  const [sort, setSort] = useState('rank')
  const [domainFilter, setDomainFilter] = useState('all')
  const [page, setPage] = useState(1)
  const [busy, setBusy] = useState(null) // `${candidate_id}:${type}`
  const [detail, setDetail] = useState(null)
  const q = useDebounce(query).toLowerCase()
  const isPers = view === 'personalized'
  const list = isPers ? personalized.candidates : original
  const profile = personalized.profile

  const domainOptions = useMemo(() => {
    const set = new Set()
    original.forEach((c) => {
      if (c.cross_domain?.domain_a) set.add(c.cross_domain.domain_a)
      if (c.cross_domain?.domain_b) set.add(c.cross_domain.domain_b)
    })
    return [...set].sort()
  }, [original])

  const rows = useMemo(() => {
    let r = list.map((c, i) => ({ ...c, _pos: i + 1 }))
    if (q) r = r.filter((c) => `${c.concept_a} ${c.concept_b}`.toLowerCase().includes(q))
    if (domainFilter === 'cross') r = r.filter((c) => c.cross_domain && c.cross_domain.domain_a !== c.cross_domain.domain_b)
    else if (domainFilter !== 'all')
      r = r.filter((c) => c.cross_domain?.domain_a === domainFilter || c.cross_domain?.domain_b === domainFilter)
    if (sort !== 'rank') {
      const key = isPers && sort === 'candidate_score' ? 'personalized_score' : sort
      r = [...r].sort((a, b) => (b[key] ?? -1) - (a[key] ?? -1))
    }
    return r
  }, [list, q, domainFilter, sort, isPers])

  const pageCount = Math.ceil(rows.length / PAGE)
  const pageRows = rows.slice((page - 1) * PAGE, page * PAGE)

  // Current rating per pair ("a + b" → feedback type); one rating per pair.
  const ratings = profile?.feedback_by_pair || {}

  const sendFeedback = async (cand, type) => {
    setBusy(`${cand.candidate_id}:${type}`)
    const body = { candidate_id: cand.candidate_id, concept_a: cand.concept_a, concept_b: cand.concept_b }
    const undo = ratings[`${cand.concept_a} + ${cand.concept_b}`] === type
    try {
      // Clicking the active rating again removes it; another rating replaces it.
      const updated = undo
        ? await api.removeFeedback(analysisId, body)
        : await api.feedback(analysisId, { ...body, feedback_type: type })
      // The response is the recomputed personalized ranking — update the cache in place.
      setCached(`analysis:${analysisId}:personalized-ranking`, updated)
      toast.success(undo ? 'Rating removed' : FEEDBACK_TOAST[type])
    } catch (err) {
      toast.error(errorMessage(err))
    } finally {
      setBusy(null)
    }
  }

  if (!list.length) return <EmptyState icon={Target} title="No candidate connections generated" />

  return (
    <>
      {isPers && profile.total_feedbacks > 0 && (
        <div className="flex gap-3 rounded-xl border border-brand-100 bg-brand-50/60 p-3 text-sm text-brand-900 dark:border-brand-900 dark:bg-brand-900/20 dark:text-brand-100">
          <Brain className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
          <p>
            <strong>Personalized layer active:</strong> {profile.total_feedbacks} rating{profile.total_feedbacks > 1 ? 's' : ''} recorded for this analysis.
            Boosted concepts: {Object.keys(profile.preferred_concepts).slice(0, 3).join(', ') || 'None'}.{' '}
            <span className="text-brand-700 dark:text-brand-300">
              Personalized score = 0.70 × original + 0.15 × preference + 0.15 × feedback similarity. The base model is not retrained.
            </span>
          </p>
        </div>
      )}
      {isPers && profile.total_feedbacks === 0 && (
        <p className="flex items-center gap-2 text-xs text-gray-500 dark:text-gray-400">
          <Info className="h-3.5 w-3.5" aria-hidden /> No feedback recorded yet — the personalized ranking equals the original ranking.
        </p>
      )}

      <div className="flex flex-wrap items-end gap-3">
        <SearchInput
          value={query}
          onChange={(v) => {
            setQuery(v)
            setPage(1)
          }}
          placeholder="Search concepts…"
          label="Search candidates"
          className="w-full sm:w-64"
        />
        <Select label="Sort by" value={sort} onChange={setSort} options={SORTS} className="w-44" />
        <Select
          label="Domain"
          value={domainFilter}
          onChange={(v) => {
            setDomainFilter(v)
            setPage(1)
          }}
          options={[{ value: 'all', label: 'All domains' }, { value: 'cross', label: 'Cross-domain only' }, ...domainOptions.map((d) => ({ value: d, label: d }))]}
          className="w-56"
        />
        <span className="ml-auto text-xs text-gray-500 dark:text-gray-400">{rows.length} candidates</span>
      </div>

      <ul className="space-y-3">
        {pageRows.map((c) => {
          const score = isPers ? c.personalized_score : c.candidate_score
          return (
            <li key={c.candidate_id} className="card p-4">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-md bg-gray-100 px-1.5 py-0.5 text-xs font-semibold tabular-nums text-gray-700 dark:bg-gray-800 dark:text-gray-300">
                      #{isPers ? c.personalized_rank : c.rank ?? c._pos}
                    </span>
                    <h3 className="text-sm font-semibold text-gray-900 dark:text-gray-100">{c.connection}</h3>
                    {isPers && <RankDelta delta={c.rank_delta} originalRank={c.original_rank} />}
                  </div>
                  {c.cross_domain && (
                    <div className="mt-1.5">
                      <Badge>
                        {c.cross_domain.domain_a || 'Unknown'} ↔ {c.cross_domain.domain_b || 'Unknown'}
                      </Badge>
                    </div>
                  )}
                </div>
                <div className="text-right">
                  <div className="text-xl font-semibold tabular-nums text-gray-900 dark:text-gray-50">{fmt(score)}</div>
                  <div className="text-[11px] text-gray-500 dark:text-gray-400">
                    {isPers ? `personalized (orig. ${fmt(c.candidate_score)})` : 'ranking score (uncalibrated)'}
                  </div>
                </div>
              </div>
              <dl className="mt-3 grid grid-cols-2 gap-x-4 gap-y-1 text-xs sm:grid-cols-4">
                <Metric k={c.setgn_active ? 'SE-TGN' : 'SE-TGN (not used)'} v={fmt(c.setgn_score)} />
                <Metric k={c.gnn_active ? 'GCN' : 'GCN (not used)'} v={fmt(c.gnn_score)} />
                <Metric k="Semantic" v={fmt(c.semantic_similarity)} />
                <Metric k="Graph" v={fmt(c.graph_score)} />
              </dl>
              <p className="mt-2 text-[11px] text-gray-500 dark:text-gray-400">Active formula: {c.ranking_formula || 'Not available'}</p>
              {isPers && c.personalization_reason && (
                <p className="mt-1 text-xs text-gray-600 dark:text-gray-300">{c.personalization_reason}</p>
              )}
              <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
                <FeedbackButtons
                  options={config?.feedback_options}
                  connection={c.connection}
                  selected={ratings[`${c.concept_a} + ${c.concept_b}`] || null}
                  busy={busy?.startsWith(`${c.candidate_id}:`) ? busy.split(':')[1] : null}
                  onFeedback={(type) => sendFeedback(c, type)}
                />
                <Button variant="ghost" size="sm" onClick={() => setDetail(c)}>
                  Details
                </Button>
              </div>
            </li>
          )
        })}
      </ul>
      {pageRows.length === 0 && <p className="text-sm text-gray-500">No candidates match the current filters.</p>}
      <Pagination page={page} pageCount={pageCount} onChange={setPage} />

      <Drawer open={Boolean(detail)} onClose={() => setDetail(null)} title={detail?.connection || ''}>
        {detail && <CandidateDetail c={detail} isPers={isPers} />}
      </Drawer>
    </>
  )
}

const Metric = ({ k, v }) => (
  <div className="flex justify-between gap-2 sm:block">
    <dt className="text-gray-500 dark:text-gray-400">{k}</dt>
    <dd className="font-medium tabular-nums text-gray-900 dark:text-gray-100">{v}</dd>
  </div>
)

function CandidateDetail({ c, isPers }) {
  const gap = c.research_gap
  return (
    <div className="space-y-5 text-sm">
      <section className="space-y-2.5">
        <h3 className="font-semibold text-gray-900 dark:text-gray-100">Score breakdown</h3>
        <ScoreBar label="Ranking score (uncalibrated, not a probability)" value={c.candidate_score} />
        {isPers && <ScoreBar label="Personalized score" value={c.personalized_score} color="var(--series-7)" />}
        {c.setgn_score != null && (
          <ScoreBar label={`SE-TGN score${c.setgn_active ? '' : ' — not used: did not pass validation'}`} value={c.setgn_score} />
        )}
        {c.gnn_score != null && (
          <ScoreBar label={`GCN score${c.gnn_active ? '' : ' — not used: did not pass validation'}`} value={c.gnn_score} />
        )}
        {c.semantic_similarity != null && <ScoreBar label="Semantic similarity (cosine)" value={c.semantic_similarity} />}
        <ScoreBar label="Graph score (structural heuristic)" value={c.graph_score} />
        <p className="text-xs text-gray-500 dark:text-gray-400">Formula: {c.ranking_formula || 'N/A'}</p>
        {c.gnn_score_scope && <p className="text-xs text-gray-500 dark:text-gray-400">GCN scope: {c.gnn_score_scope}</p>}
        {c.setgn_active && c.prediction_time && (
          <p className="text-xs text-gray-500 dark:text-gray-400">SE-TGN query time: {c.prediction_time}</p>
        )}
      </section>
      {gap && (gap.detected ?? gap.status !== 'standard') && gap.score != null && (
        <section>
          <h3 className="mb-1 font-semibold text-gray-900 dark:text-gray-100">Research gap (within this corpus)</h3>
          <p className="text-gray-700 dark:text-gray-300">
            Heuristic gap score {fmt(gap.score, 2)} · {gap.status === 'high_potential_candidate' ? 'High-potential candidate' : 'Candidate gap'}
          </p>
          {gap.explanation && <p className="mt-1 text-xs text-gray-600 dark:text-gray-400">{gap.explanation}</p>}
        </section>
      )}
      <Link to={`../evidence?c=${encodeURIComponent(c.connection)}`} className="inline-block text-sm font-medium text-brand-600 hover:underline dark:text-brand-300">
        View evidence & provenance →
      </Link>
    </div>
  )
}
