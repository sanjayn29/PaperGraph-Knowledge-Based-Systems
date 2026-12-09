import { useOutletContext } from 'react-router-dom'
import { Async, Card, CardBody, CardHeader, Collapsible } from '../../components/common'
import { useAnalysisSection } from '../../hooks/useAnalysisSection'
import { humanize } from '../../utils/format'

export default function Technical() {
  const { analysisId } = useOutletContext()
  const resource = useAnalysisSection(analysisId, 'technical')
  return <Async resource={resource}>{(d) => <Body d={d} />}</Async>
}

const Code = ({ children }) => (
  <pre className="overflow-x-auto rounded-lg bg-gray-50 p-3 font-mono text-xs text-gray-800 dark:bg-gray-800/60 dark:text-gray-200">{children}</pre>
)

function KeyValues({ obj }) {
  return (
    <dl className="grid gap-x-6 gap-y-1 text-xs sm:grid-cols-2">
      {Object.entries(obj || {}).map(([k, v]) => (
        <div key={k} className="flex justify-between gap-3 border-b border-gray-100 py-1 dark:border-gray-800">
          <dt className="text-gray-500 dark:text-gray-400">{humanize(k)}</dt>
          <dd className="text-right font-mono text-gray-900 dark:text-gray-100">{typeof v === 'object' ? JSON.stringify(v) : String(v)}</dd>
        </div>
      ))}
    </dl>
  )
}

function Body({ d }) {
  const contributions = d.paper_graph_contributions || []
  return (
    <div className="space-y-6">
      <Card>
        <CardHeader title="Candidate score formula (active for this analysis)" />
        <CardBody className="space-y-4">
          <Code>{d.candidate_formula}</Code>
          <div className="text-sm text-gray-700 dark:text-gray-300">
            <p className="mb-2 font-medium text-gray-900 dark:text-gray-100">Graph score components</p>
            <ul className="list-disc space-y-1 pl-5">
              <li><strong>Degree centrality</strong> (0–1): fraction of all concepts this concept connects to</li>
              <li><strong>Betweenness centrality</strong> (0–1): how often this concept acts as a bridge</li>
              <li><strong>Novelty bonus</strong>: inversely proportional to existing edge weight (strongly connected pairs are already “known” co-occurrences)</li>
            </ul>
            <div className="mt-2">
              <Code>{d.graph_score_formula}</Code>
            </div>
          </div>
        </CardBody>
      </Card>

      <Card>
        <CardHeader title="Component status" />
        <CardBody>
          <KeyValues
            obj={{
              analysis_mode: d.analysis_mode,
              llm_evaluation: d.llm_available ? 'Active' : 'Inactive',
              se_tgn: d.setgn_active ? 'Active' : 'Inactive',
              separate_gcn_baseline: d.gcn_active ? 'Active' : 'Inactive',
              analysis_id: d.analysis_id,
            }}
          />
        </CardBody>
      </Card>

      {Object.keys(d.graph_summary || {}).length > 0 && (
        <Card>
          <CardHeader title="Graph statistics" />
          <CardBody>
            <KeyValues obj={d.graph_summary} />
          </CardBody>
        </Card>
      )}

      {contributions.length > 0 && (
        <Card>
          <CardHeader title="Per-paper graph contributions" />
          <div className="overflow-x-auto">
            <table className="w-full min-w-[560px] text-left text-xs">
              <thead className="text-gray-500 dark:text-gray-400">
                <tr className="border-b border-gray-200 dark:border-gray-800">
                  {['Paper', 'Title', 'Extracted concepts', 'Unique concepts', 'Generated pairs'].map((h) => (
                    <th key={h} className="px-4 py-2 font-medium">{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {contributions.map((c) => (
                  <tr key={c.paper_id} className="border-b border-gray-100 dark:border-gray-800/60">
                    <td className="px-4 py-1.5 font-mono">{c.paper_id}</td>
                    <td className="max-w-xs truncate px-4 py-1.5" title={c.title}>{c.title}</td>
                    <td className="px-4 py-1.5 tabular-nums">{c.extracted_concepts}</td>
                    <td className="px-4 py-1.5 tabular-nums">{c.unique_concepts}</td>
                    <td className="px-4 py-1.5 tabular-nums">{c.generated_pairs}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      {(d.discovery_se_tgn || Object.keys(d.evaluation_diagnostics || {}).length > 0) && (
        <Collapsible title={<span className="text-sm font-medium">Model and temporal diagnostics</span>}>
          <p className="mb-3 text-xs text-gray-500 dark:text-gray-400">
            Formal diagnostics use the chronological training prefix for model state. Discovery-mode candidate scores use the complete uploaded corpus.
          </p>
          {d.discovery_se_tgn && (
            <>
              <div className="label mb-1">Discovery-mode SE-TGN</div>
              <Code>{JSON.stringify(d.discovery_se_tgn, null, 2)}</Code>
            </>
          )}
          {Object.keys(d.evaluation_diagnostics || {}).length > 0 && (
            <>
              <div className="label mt-3 mb-1">Evaluation diagnostics</div>
              <Code>{JSON.stringify(d.evaluation_diagnostics, null, 2)}</Code>
            </>
          )}
        </Collapsible>
      )}

      <Card>
        <CardHeader title="Academic honesty note" />
        <CardBody className="space-y-3 text-sm text-gray-700 dark:text-gray-300">
          <p>
            This project is a simplified B.Tech analogue of the SE-TGN/CREF/GIC framework from “Uncovering novel scientific insights with a synergistic
            GNN-LLM framework” (Knowledge-Based Systems, 2025). Key differences:
          </p>
          <table className="w-full text-left text-xs">
            <thead className="text-gray-500 dark:text-gray-400">
              <tr className="border-b border-gray-200 dark:border-gray-800">
                <th className="py-1.5 pr-4 font-medium">Base paper</th>
                <th className="py-1.5 font-medium">This system</th>
              </tr>
            </thead>
            <tbody>
              {[
                ['Temporal GNN (SE-TGN) trained on thousands of papers', 'SE-TGN trained on the 5–10 uploaded PDFs (when PyTorch is available)'],
                ['Multi-year event streams', 'Events from the uploaded papers’ publication years'],
                ['Evaluated with AUC/AP/P@K/Recall@K/Hits@K/NDCG@K on large data', 'Same metrics on a tiny held-out split — no publication-grade validation'],
                ['Top-N from a large corpus', `Top-3 from a small local graph`],
              ].map(([a, b]) => (
                <tr key={a} className="border-b border-gray-100 dark:border-gray-800/60">
                  <td className="py-1.5 pr-4">{a}</td>
                  <td className="py-1.5">{b}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p>Results here are <strong>exploratory only</strong>.</p>
        </CardBody>
      </Card>
    </div>
  )
}
