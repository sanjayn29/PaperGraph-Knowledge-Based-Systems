import { Clock3, Info } from 'lucide-react'
import { useOutletContext } from 'react-router-dom'
import { SimpleBarChart } from '../../components/charts/SimpleBarChart'
import { Async, Card, CardBody, EmptyState, StatTile } from '../../components/common'
import { useAnalysisSection } from '../../hooks/useAnalysisSection'

export default function Temporal() {
  const { analysisId } = useOutletContext()
  const resource = useAnalysisSection(analysisId, 'temporal')
  return <Async resource={resource}>{(data) => <Body data={data} />}</Async>
}

function Body({ data }) {
  if (!data.available)
    return (
      <EmptyState
        icon={Clock3}
        title="No temporal event data"
        description="This can happen if all papers lack publication years — correct the years on the upload page before running an analysis."
      />
    )
  const t = data.temporal_summary
  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatTile label="Total events" value={t.total_events} />
        <StatTile label="Unique concepts" value={t.unique_concepts} />
        <StatTile label="Unique pairs" value={t.unique_pairs} />
        <StatTile label="Year range" value={t.year_min && t.year_max ? `${t.year_min}–${t.year_max}` : 'N/A'} />
      </div>
      {data.events_per_year.length > 0 && (
        <SimpleBarChart
          title="Concept co-occurrence events per year"
          description="Unique concept pairs contributed by papers of each publication year"
          data={data.events_per_year}
          xKey="year"
          yKey="events"
          xLabel="Publication year"
          yLabel="Events"
        />
      )}
      <div>
        <h2 className="mb-3 text-sm font-semibold text-gray-900 dark:text-gray-100">Temporal split</h2>
        {data.split ? (
          <div className="grid grid-cols-3 gap-3">
            <StatTile label="Train events" value={data.split.train_events} />
            <StatTile label="Validation events" value={data.split.val_events} />
            <StatTile label="Test events" value={data.split.test_events} />
          </div>
        ) : (
          <p className="rounded-lg border border-amber-200 bg-amber-50/60 p-3 text-sm text-amber-800 dark:border-amber-900 dark:bg-amber-950/20 dark:text-amber-300">
            Temporal split unavailable: {data.split_message}
          </p>
        )}
      </div>
      <Card>
        <CardBody className="flex gap-3 text-sm text-gray-600 dark:text-gray-300">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-gray-400" aria-hidden />
          <p>
            <strong className="text-gray-900 dark:text-gray-100">How temporal events work:</strong> each paper contributes one event per unique concept
            pair it contains, timestamped by its publication year. SE-TGN processes these chronologically to learn which concept pairs tend to appear
            together in <em>later</em> papers — ranking potential future research connections.
          </p>
        </CardBody>
      </Card>
    </div>
  )
}
