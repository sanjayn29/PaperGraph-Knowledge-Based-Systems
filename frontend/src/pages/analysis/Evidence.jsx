import { BookOpenCheck } from 'lucide-react'
import { useOutletContext, useSearchParams } from 'react-router-dom'
import { Async, Card, CardBody, CardHeader, EmptyState, Select } from '../../components/common'
import { EvidencePanel } from '../../components/research/EvidencePanel'
import { useAnalysisSection } from '../../hooks/useAnalysisSection'

export default function Evidence() {
  const { analysisId } = useOutletContext()
  const resource = useAnalysisSection(analysisId, 'provenance')
  return <Async resource={resource}>{(data) => <Body data={data} />}</Async>
}

function Body({ data }) {
  const [params, setParams] = useSearchParams()
  if (!data.available || !data.candidates.length)
    return (
      <EmptyState
        icon={BookOpenCheck}
        title="Provenance data is not available"
        description="This saved analysis was created before evidence & provenance tracking was added."
      />
    )
  const requested = params.get('c')
  const options = [...data.candidates]
  // Allow deep links to ranked candidates beyond the top 10.
  if (requested && !options.some((o) => o.connection === requested) && data.provenance[requested]) {
    options.push({ connection: requested, candidate_id: requested })
  }
  const selected = options.some((o) => o.connection === requested) ? requested : options[0].connection
  const prov = data.provenance[selected]

  return (
    <div className="space-y-4">
      <p className="text-sm text-gray-600 dark:text-gray-300">
        Trace each recommendation back to supporting papers, graph topology and model scores.
      </p>
      <Select
        label="Candidate to inspect"
        value={selected}
        onChange={(v) => setParams({ c: v }, { replace: true })}
        options={options.map((o) => ({ value: o.connection, label: o.connection }))}
        className="max-w-lg"
      />
      {requested && requested !== selected && (
        <p className="text-xs text-amber-700 dark:text-amber-400">
          “{requested}” is not one of the ranked candidates, so no provenance record exists for it.
        </p>
      )}
      <Card>
        <CardHeader title={`Evidence trail for ${selected}`} />
        <CardBody>{prov ? <EvidencePanel provenance={prov} /> : <p className="text-sm text-gray-500">No detailed provenance found for this candidate.</p>}</CardBody>
      </Card>
    </div>
  )
}
