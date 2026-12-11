import { BookOpenCheck, FlaskConical, HelpCircle, Lightbulb, ScrollText, ShieldAlert, Target } from 'lucide-react'
import { Link, useOutletContext } from 'react-router-dom'
import { Async, Badge, Card, CardBody, CardHeader, Disclaimer, EmptyState, ScoreBar } from '../../components/common'
import { EvidenceStrength } from '../../components/research/EvidenceStrength'
import { useAnalysisSection } from '../../hooks/useAnalysisSection'

const CREF = [
  ['Novelty', 'novelty', 'var(--series-1)'],
  ['Impact', 'impact', 'var(--series-7)'],
  ['Plausibility', 'plausibility', 'var(--series-3)'],
  ['Interdisciplinarity', 'interdisciplinarity', 'var(--series-2)'],
]

export default function Insights() {
  const { analysisId } = useOutletContext()
  const resource = useAnalysisSection(analysisId, 'insights')
  return <Async resource={resource}>{(data) => <InsightsBody data={data} analysisId={analysisId} />}</Async>
}

function InsightsBody({ data, analysisId }) {
  const f = data.final_result
  if (!f || !Object.keys(f).length) return <EmptyState icon={Lightbulb} title="No final result generated" />
  const source = f.source || (f.novelty != null ? 'gemini' : 'template')
  const hasCref = f.novelty != null
  const generatedBy =
    source === 'gemini'
      ? 'Model-generated (Gemini GIC)'
      : source === 'gemini_cref+template'
        ? 'Template (GIC output rejected)'
        : 'Template from measured graph signals (no LLM)'
  const rejected = f.rejected_supporting_papers || []
  const unverified = f.unverified_citations || []

  return (
    <div className="space-y-6">
      <Card>
        <CardBody>
          <div className="label mb-1.5">Top candidate connection</div>
          <h2 className="text-2xl font-semibold tracking-tight text-gray-900 dark:text-gray-50">{f.connection}</h2>
          <p className="mt-1.5 text-sm text-gray-500 dark:text-gray-400">
            Highest-ranked candidate by an uncalibrated ranking score
            {f.signals_used?.length ? ` (signals: ${f.signals_used.join(', ')})` : ''}
            {hasCref ? ', then reviewed with the CREF/GIC LLM rubric' : ' — no LLM review was used'}.
          </p>
          {data.provenance && (
            <div className="mt-3 flex flex-wrap items-center gap-2">
              <EvidenceStrength strength={data.provenance.evidence_strength} />
              <Link
                to={`../evidence?c=${encodeURIComponent(f.connection)}`}
                className="text-xs font-medium text-brand-600 hover:underline dark:text-brand-300"
              >
                View evidence trail
              </Link>
            </div>
          )}
        </CardBody>
      </Card>

      <div className="grid gap-6 lg:grid-cols-3">
        <div className="space-y-6 lg:col-span-2">
          {f.research_direction && (
            <Section icon={Target} title="Research direction" tag={generatedBy}>
              <p className="text-sm leading-relaxed text-gray-700 dark:text-gray-300">{f.research_direction}</p>
            </Section>
          )}
          {f.explanation && (
            <Section icon={ScrollText} title="Explanation" tag={generatedBy}>
              <p className="text-sm leading-relaxed whitespace-pre-line text-gray-700 dark:text-gray-300">{f.explanation}</p>
            </Section>
          )}
          {f.research_questions?.length > 0 && (
            <Section icon={HelpCircle} title="Research questions" tag={generatedBy}>
              <ol className="space-y-2">
                {f.research_questions.map((q, i) => (
                  <li key={i} className="flex gap-3 text-sm text-gray-700 dark:text-gray-300">
                    <span className="font-semibold text-gray-400">Q{i + 1}</span>
                    <span>{q}</span>
                  </li>
                ))}
              </ol>
            </Section>
          )}
          {f.hypothesis && (
            <Section icon={FlaskConical} title="Generated hypothesis" tag="Exploratory — not validated">
              <p className="border-l-2 border-violet-400 pl-3 text-sm leading-relaxed text-gray-700 dark:text-gray-300">{f.hypothesis}</p>
            </Section>
          )}
          {(rejected.length > 0 || unverified.length > 0) && (
            <Section icon={ShieldAlert} title="Citation check" tag="Automatic">
              <ul className="list-disc space-y-1 pl-5 text-sm text-gray-700 dark:text-gray-300">
                {rejected.length > 0 && (
                  <li>Removed supporting papers not in this corpus: {rejected.join(', ')}</li>
                )}
                {unverified.length > 0 && (
                  <li>Paper IDs cited in the text that do not exist in this corpus: {unverified.join(', ')}</li>
                )}
              </ul>
            </Section>
          )}
          {f.limitations && (
            <Section icon={ShieldAlert} title="Limitations">
              <p className="text-sm leading-relaxed text-gray-700 dark:text-gray-300">{f.limitations}</p>
            </Section>
          )}
        </div>

        <div className="space-y-6">
          <Card>
            <CardHeader
              title="CREF evaluation scores"
              description={`LLM rubric, 1–5 per dimension, relative to the uploaded papers${f.model ? ` · ${f.model}` : ''}`}
            />
            <CardBody className="space-y-3">
              {hasCref ? (
                <>
                  {CREF.map(([label, key, color]) => (
                    <ScoreBar key={key} label={label} value={f[key]} max={5} display={`${f[key]}/5`} color={color} />
                  ))}
                  {f.reasoning && (
                    <div className="rounded-lg bg-gray-50 p-3 text-xs leading-relaxed text-gray-700 dark:bg-gray-800/60 dark:text-gray-300">
                      <strong className="font-semibold">Reasoning: </strong>
                      {f.reasoning}
                    </div>
                  )}
                </>
              ) : (
                <p className="text-sm text-gray-500 dark:text-gray-400">
                  {data.llm_available
                    ? 'CREF scores are not available — the LLM response was missing or failed validation for this analysis.'
                    : 'CREF scores are not available — LLM evaluation was inactive for this analysis (set GEMINI_API_KEY on the backend to enable it).'}
                </p>
              )}
            </CardBody>
          </Card>

          <Card>
            <CardHeader title="Supporting papers" icon={BookOpenCheck} description="Corpus papers (IDs checked against this analysis)" />
            <CardBody>
              {data.supporting_papers.length ? (
                <ul className="space-y-2">
                  {data.supporting_papers.map((p) => (
                    <li key={p.paper_id} className="text-sm">
                      <div className="font-medium text-gray-900 dark:text-gray-100">{p.title}</div>
                      <div className="text-xs text-gray-500 dark:text-gray-400">
                        {p.paper_id} · {p.year ?? 'Year N/A'}
                        {p.authors?.length ? ` · ${p.authors.slice(0, 2).join(', ')}` : ''}
                      </div>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="text-sm text-gray-500 dark:text-gray-400">No supporting papers listed.</p>
              )}
            </CardBody>
          </Card>

          {data.provenance?.narrative_points?.length > 0 && (
            <Card>
              <CardHeader title="Supporting evidence" />
              <CardBody>
                <ul className="list-disc space-y-1 pl-5 text-xs text-gray-700 dark:text-gray-300">
                  {data.provenance.narrative_points.map((n, i) => (
                    <li key={i}>{n}</li>
                  ))}
                </ul>
              </CardBody>
            </Card>
          )}
        </div>
      </div>
      <Disclaimer />
    </div>
  )
}

function Section({ icon, title, tag, children }) {
  return (
    <Card>
      <CardHeader title={title} icon={icon} actions={tag && <Badge>{tag}</Badge>} />
      <CardBody>{children}</CardBody>
    </Card>
  )
}
