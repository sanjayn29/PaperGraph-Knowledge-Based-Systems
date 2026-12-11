import { BarChart3, Star } from 'lucide-react'
import { useMemo, useState } from 'react'
import { useOutletContext } from 'react-router-dom'
import { GroupedBarChart } from '../../components/charts/GroupedBarChart'
import { Async, Card, CardHeader, Disclaimer, EmptyState, SegmentedControl, StatTile } from '../../components/common'
import { useAnalysisSection } from '../../hooks/useAnalysisSection'
import { humanize } from '../../utils/format'

// Fixed colour slot per model (identity), independent of which models are present.
const MODEL_SLOTS = {
  Random: 1,
  'Static Graph': 2,
  'Semantic-only': 3,
  'Independent GCN': 4,
  'SE-TGN': 5,
  'Common Neighbours': 6,
  'PaperGraph Ranking': 7,
}
const modelColor = (name) => `var(--series-${MODEL_SLOTS[name] || 6})`

export default function Evaluation() {
  const { analysisId } = useOutletContext()
  const resource = useAnalysisSection(analysisId, 'evaluation')
  return <Async resource={resource}>{(data) => <Body ev={data.evaluation} />}</Async>
}

const f4 = (v) => (v == null ? '–' : Number(v).toFixed(4))

function Body({ ev }) {
  const kValues = useMemo(() => {
    const first = Object.values(ev.baselines || {}).find((m) => m.sufficient_data)
    return first ? Object.keys(first.precision_at_k || {}).map((k) => k.split('@')[1]) : ['10']
  }, [ev])
  const [k, setK] = useState(kValues.includes('10') ? '10' : kValues[0])

  if (!ev || !Object.keys(ev).length) return <EmptyState icon={BarChart3} title="No evaluation data available" />
  if (ev.sklearn_available === false)
    return <EmptyState icon={BarChart3} title="scikit-learn not installed" description="Run pip install scikit-learn on the backend to enable AUC, AP, P@K and NDCG@K metrics." />
  if (!ev.sufficient_data)
    return (
      <EmptyState
        icon={BarChart3}
        title="Formal evaluation not available"
        description={`${ev.message || 'Insufficient temporal data for formal evaluation.'} Tip: upload papers spanning at least 4 distinct publication years to enable the temporal train/validation/test split.`}
      />
    )

  const baselines = Object.entries(ev.baselines || {})
  const metricRow = (name, m) => ({
    name,
    auc: m.sufficient_data ? m.auc : null,
    ap: m.sufficient_data ? m.ap : null,
    p: m.precision_at_k?.[`p@${k}`],
    r: m.recall_at_k?.[`recall@${k}`],
    h: m.hits_at_k?.[`hits@${k}`],
    n: m.ndcg_at_k?.[`ndcg@${k}`],
    note: m.sufficient_data
      ? m.constant_scores
        ? 'Constant scores — ranking metrics reflect tie order only'
        : ''
      : m.message || 'Insufficient data',
    valid: Boolean(m.sufficient_data) && !m.constant_scores,
  })
  const rows = baselines.map(([name, m]) => metricRow(name, m))
  const available = baselines.filter(([, m]) => m.sufficient_data)
  const chartData = [
    ['AUC', 'auc'],
    ['AP', 'ap'],
    [`P@${k}`, 'p'],
    [`Recall@${k}`, 'r'],
    [`Hits@${k}`, 'h'],
    [`NDCG@${k}`, 'n'],
  ].map(([label, key]) => Object.fromEntries([['metric', label], ...rows.filter((r) => r.valid).map((r) => [r.name, r[key] ?? 0])]))
  const chartModels = available.filter(([, m]) => !m.constant_scores)
  const positiveRate = ev.test_positives && ev.test_negatives != null
    ? ev.test_positives / (ev.test_positives + ev.test_negatives)
    : null

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatTile label="Train events" value={ev.train_events} />
        <StatTile label="Validation events" value={ev.val_events} />
        <StatTile label="Test events" value={ev.test_events} />
        <StatTile
          label="Test positives"
          value={ev.test_positives}
          hint={`${ev.test_negatives ?? '—'} negatives${positiveRate != null ? ` · random AP ≈ ${positiveRate.toFixed(3)}` : ''}`}
        />
      </div>

      {kValues.length > 1 && (
        <SegmentedControl label="Cut-off K" value={k} onChange={setK} options={kValues.map((v) => ({ value: v, label: `K = ${v}` }))} />
      )}

      <Card>
        <CardHeader
          title="Baseline comparison"
          description="New concept pairs in the held-out test years; every method uses pre-test data only. Hits@K = share of positives scored above the K-th best negative."
        />
        <div className="overflow-x-auto">
          <table className="w-full min-w-[720px] text-left text-sm">
            <thead className="text-xs text-gray-500 dark:text-gray-400">
              <tr className="border-b border-gray-200 dark:border-gray-800">
                {['Method', 'AUC', 'AP', `P@${k}`, `Recall@${k}`, `Hits@${k}`, `NDCG@${k}`, 'Note'].map((h) => (
                  <th key={h} className="px-4 py-2 font-medium">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.name} className="border-b border-gray-100 last:border-0 dark:border-gray-800/60">
                  <td className="px-4 py-2 font-medium text-gray-900 dark:text-gray-100">
                    <span className="inline-flex items-center gap-2">
                      <span className="h-2.5 w-2.5 rounded-full" style={{ background: modelColor(r.name) }} aria-hidden />
                      {r.name}
                      {r.name === 'PaperGraph Ranking' && <Star className="h-3.5 w-3.5 text-amber-500" aria-label="ranking used by the app" />}
                    </span>
                  </td>
                  {[r.auc, r.ap, r.p, r.r, r.h, r.n].map((v, i) => (
                    <td key={i} className="px-4 py-2 tabular-nums text-gray-700 dark:text-gray-300">
                      {r.valid ? f4(v) : '–'}
                    </td>
                  ))}
                  <td className="px-4 py-2 text-xs text-gray-500 dark:text-gray-400">{r.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      {chartModels.length > 0 && (
        <GroupedBarChart
          title="Metric comparison"
          description="Higher is better for every metric"
          data={chartData}
          xKey="metric"
          series={chartModels.map(([name]) => ({ key: name, label: name, color: modelColor(name) }))}
          valueFormat={(v) => Number(v).toFixed(2)}
        />
      )}

      {ev.ablations && Object.keys(ev.ablations).length > 0 && (
        <Card>
          <CardHeader title="Ablation variants" description="Same split; scoring restricted to subsets of signals" />
          <div className="overflow-x-auto">
            <table className="w-full min-w-[560px] text-left text-sm">
              <thead className="text-xs text-gray-500 dark:text-gray-400">
                <tr className="border-b border-gray-200 dark:border-gray-800">
                  {['Variant', 'AUC', 'AP', `P@${k}`, `NDCG@${k}`, 'Note'].map((h) => (
                    <th key={h} className="px-4 py-2 font-medium">
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {Object.entries(ev.ablations).map(([name, m]) => (
                  <tr key={name} className="border-b border-gray-100 last:border-0 dark:border-gray-800/60">
                    <td className="px-4 py-2 font-medium text-gray-900 dark:text-gray-100">{humanize(name)}</td>
                    <td className="px-4 py-2 tabular-nums">{m.sufficient_data ? f4(m.auc) : '–'}</td>
                    <td className="px-4 py-2 tabular-nums">{m.sufficient_data ? f4(m.ap) : '–'}</td>
                    <td className="px-4 py-2 tabular-nums">{m.sufficient_data ? f4(m.precision_at_k?.[`p@${k}`]) : '–'}</td>
                    <td className="px-4 py-2 tabular-nums">{m.sufficient_data ? f4(m.ndcg_at_k?.[`ndcg@${k}`]) : '–'}</td>
                    <td className="px-4 py-2 text-xs text-gray-500">{m.sufficient_data ? '' : m.message}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      {ev.evaluation_protocol && <p className="text-xs text-gray-500 dark:text-gray-400">Protocol: {ev.evaluation_protocol}</p>}
      <Disclaimer title="Evaluation honesty note">
        Metrics are computed on concept pairs that first appear in the held-out <em>test</em> years of a year-based split. The vocabulary and every
        model or baseline use only earlier papers, and pairs already seen before the test period are excluded, so recurring pairs are not rewarded.
        With only 5–10 uploaded PDFs the test set is very small: AUC and AP have very high variance and are not stable performance estimates. A model
        only counts as better if it beats the simple baselines on the same pairs. Software test counts are separate from predictive model metrics.
      </Disclaimer>
    </div>
  )
}
