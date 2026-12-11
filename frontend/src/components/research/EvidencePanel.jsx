import { FileText, GitBranch, Sigma } from 'lucide-react'
import { fmt, humanize } from '../../utils/format'
import { Badge } from '../common'
import { EvidenceStrength, STRENGTH_HELP } from './EvidenceStrength'

const EVIDENCE_LABEL = {
  direct_cooccurrence: 'Direct co-occurrence',
  concept_a_context: 'Context (concept A)',
  concept_b_context: 'Context (concept B)',
}

/** Full provenance trail for one candidate (output of services/provenance.py). */
export function EvidencePanel({ provenance }) {
  if (!provenance) return null
  const ge = provenance.graph_evidence || {}
  const te = provenance.temporal_evidence || {}
  const se = provenance.semantic_evidence || {}
  const ms = provenance.model_scores || {}
  const papers = provenance.supporting_papers || []
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-2">
        <EvidenceStrength strength={provenance.evidence_strength} />
        <span className="text-xs text-gray-500 dark:text-gray-400">
          {provenance.evidence_basis || STRENGTH_HELP[provenance.evidence_strength]}
        </span>
      </div>

      <section>
        <h3 className="mb-2 flex items-center gap-1.5 text-sm font-semibold text-gray-900 dark:text-gray-100">
          <FileText className="h-4 w-4 text-gray-400" aria-hidden /> Supporting papers ({papers.length})
        </h3>
        {papers.length ? (
          <ul className="space-y-2">
            {papers.map((p, i) => (
              <li key={`${p.paper_id}-${p.evidence_type}-${i}`} className="rounded-lg border border-gray-200 p-3 dark:border-gray-800">
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="text-sm font-medium text-gray-900 dark:text-gray-100">{p.title || 'Untitled'}</div>
                    <div className="mt-0.5 text-xs text-gray-500 dark:text-gray-400">
                      {p.year ?? 'Year N/A'}
                      {p.authors?.length ? ` · ${p.authors.slice(0, 3).join(', ')}${p.authors.length > 3 ? ' et al.' : ''}` : ''}
                    </div>
                  </div>
                  <Badge tone={p.evidence_type === 'direct_cooccurrence' ? 'brand' : 'neutral'}>
                    {EVIDENCE_LABEL[p.evidence_type] || humanize(p.evidence_type)}
                  </Badge>
                </div>
                {p.matched_concepts?.length > 0 && (
                  <div className="mt-1.5 text-xs text-gray-500 dark:text-gray-400">Matched: {p.matched_concepts.join(', ')}</div>
                )}
                {p.evidence_excerpt && (
                  <blockquote className="mt-2 border-l-2 border-gray-200 pl-3 text-xs text-gray-600 italic dark:border-gray-700 dark:text-gray-400">
                    {p.evidence_excerpt}
                    {p.excerpt_verified === true && (
                      <span className="ml-1 not-italic text-[10px] text-emerald-600 dark:text-emerald-400">(verbatim from PDF)</span>
                    )}
                  </blockquote>
                )}
              </li>
            ))}
          </ul>
        ) : (
          <p className="text-sm text-gray-500 dark:text-gray-400">No direct paper co-occurrences (inferred via graph structure).</p>
        )}
      </section>

      <div className="grid gap-4 sm:grid-cols-2">
        <section className="rounded-lg border border-gray-200 p-3 dark:border-gray-800">
          <h3 className="mb-2 flex items-center gap-1.5 text-sm font-semibold text-gray-900 dark:text-gray-100">
            <GitBranch className="h-4 w-4 text-gray-400" aria-hidden /> Graph & temporal evidence
          </h3>
          <dl className="space-y-1 text-xs">
            <Row k="Shortest path length" v={ge.shortest_path_length ?? 'N/A'} />
            <Row k="Direct co-occurrence weight" v={ge.cooccurrence_weight ?? 0} />
            <Row k="Direct edge" v={ge.direct_edge ? 'Yes' : 'No'} />
            <Row k="Degree (A / B)" v={`${ge.concept_a_degree ?? 0} / ${ge.concept_b_degree ?? 0}`} />
            <Row k="First seen (A / B)" v={`${te.first_seen_year_a ?? 'N/A'} / ${te.first_seen_year_b ?? 'N/A'}`} />
            <Row k="Events (A / B)" v={`${te.concept_a_events ?? 0} / ${te.concept_b_events ?? 0}`} />
            {te.shared_event_years?.length > 0 && <Row k="Shared event years" v={te.shared_event_years.join(', ')} />}
          </dl>
          {ge.common_neighbors?.length > 0 && (
            <div className="mt-2">
              <div className="text-xs text-gray-500 dark:text-gray-400">Bridge concepts</div>
              <div className="mt-1 flex flex-wrap gap-1">
                {ge.common_neighbors.map((n) => (
                  <Badge key={n}>{n}</Badge>
                ))}
              </div>
            </div>
          )}
        </section>
        <section className="rounded-lg border border-gray-200 p-3 dark:border-gray-800">
          <h3 className="mb-2 flex items-center gap-1.5 text-sm font-semibold text-gray-900 dark:text-gray-100">
            <Sigma className="h-4 w-4 text-gray-400" aria-hidden /> Model & semantic evidence
          </h3>
          <dl className="space-y-1 text-xs">
            <Row k="Ranking score (uncalibrated)" v={fmt(ms.candidate_score)} />
            <Row k={ms.setgn_used_in_ranking ? 'SE-TGN score' : 'SE-TGN score (not used)'} v={fmt(ms.setgn_score)} />
            <Row k={ms.gnn_used_in_ranking ? 'GCN score' : 'GCN score (not used)'} v={fmt(ms.gnn_score)} />
            <Row k="Graph score" v={fmt(ms.graph_score)} />
            <Row k={`${se.metric || 'Cosine similarity'} (${se.embedding_dimension || 384}-d)`} v={fmt(se.similarity)} />
          </dl>
        </section>
      </div>

      {provenance.narrative_points?.length > 0 && (
        <section>
          <h3 className="mb-2 text-sm font-semibold text-gray-900 dark:text-gray-100">Traceability narrative</h3>
          <ul className="list-disc space-y-1 pl-5 text-sm text-gray-700 dark:text-gray-300">
            {provenance.narrative_points.map((n, i) => (
              <li key={i}>{n}</li>
            ))}
          </ul>
        </section>
      )}
      <p className="text-xs text-gray-500 dark:text-gray-400">
        Graph and co-occurrence evidence shows how the uploaded corpus supports this candidate. It is not scientific proof.
      </p>
    </div>
  )
}

const Row = ({ k, v }) => (
  <div className="flex justify-between gap-3">
    <dt className="text-gray-500 dark:text-gray-400">{k}</dt>
    <dd className="text-right font-medium tabular-nums text-gray-900 dark:text-gray-100">{v}</dd>
  </div>
)
