import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { invalidate } from '../hooks/useResource'
import { config } from './fixtures'
import { renderPage } from './renderWithProviders'

vi.mock('../services/api', async (orig) => {
  const real = await orig()
  return {
    ...real,
    api: { config: vi.fn(), section: vi.fn(), history: vi.fn(), deleteHistory: vi.fn() },
  }
})
// The force-directed canvas cannot render in jsdom; the page logic around it is what is tested.
vi.mock('../components/graphs/ConceptGraph', () => ({
  ConceptGraph: ({ nodes, links }) => <div data-testid="graph">{`${nodes.length} nodes, ${links.length} links`}</div>,
}))
const { api } = await import('../services/api')

const ctx = { analysisId: 'analysis_p', overview: { top_connection: 'X + Y' } }
const sections = {}
const setSection = (name, data) => {
  sections[name] = data
}

beforeEach(() => {
  invalidate('')
  vi.clearAllMocks()
  for (const k of Object.keys(sections)) delete sections[k]
  localStorage.clear()
  api.config.mockResolvedValue(config)
  api.section.mockImplementation((id, name) =>
    sections[name] ? Promise.resolve(sections[name]) : Promise.reject(Object.assign(new Error('nf'), { response: { status: 404, data: { detail: 'Not found' } } })),
  )
})

// ── Insights ───────────────────────────────────────────────────

describe('Insights', () => {
  it('labels a template result as non-LLM and hides CREF scores', async () => {
    const { default: Insights } = await import('../pages/analysis/Insights')
    setSection('insights', {
      llm_available: false,
      llm_used: false,
      final_result: {
        connection: 'X + Y', source: 'template', novelty: null, hypothesis: null,
        research_direction: 'Candidate connection', explanation: 'Measured signals only.', research_questions: ['Q one?'],
        limitations: 'No LLM.',
      },
      supporting_papers: [{ paper_id: 'paper_001', title: 'Paper One', year: 2020 }],
      provenance: null,
    })
    renderPage(<Insights />, { outletContext: ctx })
    expect(await screen.findByText('X + Y')).toBeInTheDocument()
    expect(screen.getAllByText('Template from measured graph signals (no LLM)').length).toBeGreaterThan(0)
    expect(screen.getByText(/LLM evaluation was inactive/)).toBeInTheDocument()
    expect(screen.queryByText('Generated hypothesis')).not.toBeInTheDocument()
  })

  it('shows CREF scores and the citation check for a validated Gemini result', async () => {
    const { default: Insights } = await import('../pages/analysis/Insights')
    setSection('insights', {
      llm_available: true,
      llm_used: true,
      final_result: {
        connection: 'X + Y', source: 'gemini', model: 'gemini-test', novelty: 3, impact: 4, plausibility: 4, interdisciplinarity: 2,
        reasoning: 'Hedged reasoning.', explanation: 'See [paper_001].', research_questions: ['Q?'],
        rejected_supporting_papers: ['paper_404'], unverified_citations: [],
      },
      supporting_papers: [],
      provenance: null,
    })
    renderPage(<Insights />, { outletContext: ctx })
    expect((await screen.findAllByText('4/5')).length).toBe(2)
    expect(screen.getByText(/Removed supporting papers not in this corpus: paper_404/)).toBeInTheDocument()
    expect(screen.getByText(/gemini-test/)).toBeInTheDocument()
  })
})

// ── Evidence ───────────────────────────────────────────────────

describe('Evidence', () => {
  it('shows the provenance trail with corpus-based strength and unused model scores', async () => {
    const { default: Evidence } = await import('../pages/analysis/Evidence')
    setSection('provenance', {
      available: true,
      candidates: [{ candidate_id: 'cand_001', connection: 'X + Y', has_provenance: true }],
      provenance: {
        'X + Y': {
          evidence_strength: 'MEDIUM',
          evidence_basis: 'Both concepts co-occur in 1 uploaded paper.',
          supporting_papers: [
            { paper_id: 'paper_001', title: 'Paper One', year: 2020, evidence_type: 'direct_cooccurrence',
              evidence_excerpt: 'X improves Y.', excerpt_verified: true },
          ],
          graph_evidence: { direct_edge: true, cooccurrence_weight: 1 },
          temporal_evidence: {},
          semantic_evidence: { similarity: 0.5 },
          model_scores: { candidate_score: 0.6, setgn_score: 0.9, setgn_used_in_ranking: false },
        },
      },
    })
    renderPage(<Evidence />, { outletContext: ctx })
    expect(await screen.findByText('Both concepts co-occur in 1 uploaded paper.')).toBeInTheDocument()
    expect(screen.getByText('(verbatim from PDF)')).toBeInTheDocument()
    expect(screen.getByText('SE-TGN score (not used)')).toBeInTheDocument()
  })

  it('explains when provenance is unavailable', async () => {
    const { default: Evidence } = await import('../pages/analysis/Evidence')
    setSection('provenance', { available: false, candidates: [], provenance: {} })
    renderPage(<Evidence />, { outletContext: ctx })
    expect(await screen.findByText('Provenance data is not available')).toBeInTheDocument()
  })
})

// ── Knowledge graph ────────────────────────────────────────────

describe('KnowledgeGraph', () => {
  it('renders graph data and the node count', async () => {
    const { default: KnowledgeGraph } = await import('../pages/analysis/KnowledgeGraph')
    setSection('graph', {
      nodes: [
        { id: 'a', degree: 1, paper_count: 1, frequency: 2, domain: 'Uncertain', papers: ['paper_001'] },
        { id: 'b', degree: 1, paper_count: 1, frequency: 1, domain: 'Uncertain', papers: ['paper_001'] },
      ],
      links: [{ source: 'a', target: 'b', weight: 1, supporting_papers: ['paper_001'] }],
      total_nodes: 2, total_edges: 1, max_weight: 1, all_concepts: ['a', 'b'], papers: [], graph_summary: {},
      highlight: [], domains: ['Artificial Intelligence'],
    })
    renderPage(<KnowledgeGraph />, { outletContext: ctx })
    expect(await screen.findByTestId('graph')).toHaveTextContent('2 nodes, 1 links')
  })

  it('shows an empty state for an empty graph', async () => {
    const { default: KnowledgeGraph } = await import('../pages/analysis/KnowledgeGraph')
    setSection('graph', { nodes: [], links: [], total_nodes: 0, total_edges: 0, all_concepts: [], papers: [], domains: [] })
    renderPage(<KnowledgeGraph />, { outletContext: ctx })
    expect(await screen.findByText('Graph is empty')).toBeInTheDocument()
  })
})

// ── Evaluation ─────────────────────────────────────────────────

const metric = (auc, extra = {}) => ({
  sufficient_data: true, auc, ap: auc / 2,
  precision_at_k: { 'p@10': 0.1 }, recall_at_k: { 'recall@10': 0.2 }, hits_at_k: { 'hits@10': null }, ndcg_at_k: { 'ndcg@10': 0.3 },
  ...extra,
})

describe('Evaluation', () => {
  it('lists baselines, flags constant scores and shows renamed ablations', async () => {
    const { default: Evaluation } = await import('../pages/analysis/Evaluation')
    setSection('evaluation', {
      evaluation: {
        sufficient_data: true, sklearn_available: true, train_events: 10, val_events: 4, test_events: 5,
        test_positives: 3, test_negatives: 97,
        baselines: {
          Random: metric(0.5), 'Common Neighbours': metric(0.62), 'SE-TGN': metric(0.5, { constant_scores: true }),
          'PaperGraph Ranking': metric(0.66),
        },
        ablations: { se_tgn_only: metric(0.5), graph_only: metric(0.6) },
        evaluation_protocol: 'Chronological new-link prediction.',
      },
    })
    renderPage(<Evaluation />, { outletContext: ctx })
    expect(await screen.findByText('Common Neighbours')).toBeInTheDocument()
    expect(screen.getByText(/Constant scores — ranking metrics reflect tie order only/)).toBeInTheDocument()
    expect(screen.getByText(/random AP ≈ 0\.030/)).toBeInTheDocument()
    expect(screen.getByText(/se.?tgn.?only/i)).toBeInTheDocument()
    expect(screen.getByLabelText('ranking used by the app')).toBeInTheDocument()
  })

  it('explains insufficient temporal data', async () => {
    const { default: Evaluation } = await import('../pages/analysis/Evaluation')
    setSection('evaluation', { evaluation: { sufficient_data: false, sklearn_available: true, message: 'Need 4 years.' } })
    renderPage(<Evaluation />, { outletContext: ctx })
    expect(await screen.findByText('Formal evaluation not available')).toBeInTheDocument()
  })
})

// ── Cross-domain ───────────────────────────────────────────────

describe('CrossDomain', () => {
  it('shows the backend formula and only the components that were used', async () => {
    const { default: CrossDomain } = await import('../pages/analysis/CrossDomain')
    setSection('cross-domain', {
      available: true,
      domains: ['Artificial Intelligence', 'Biology'],
      domain_distribution: [{ domain: 'Artificial Intelligence', count: 3 }],
      domain_pairs: ['Artificial Intelligence ↔ Biology'],
      formula: 'cross_domain_score = weighted mean (backend formula)',
      discoveries: [
        { concept_a: 'GNN', concept_b: 'Protein', domain_a: 'Artificial Intelligence', domain_b: 'Biology',
          cross_domain_score: 0.7, semantic_compatibility: 0.4, domain_distance: 0.9, gap_score: null,
          components_used: ['domain_distance', 'semantic'], base_candidate_score: 0.5 },
      ],
    })
    renderPage(<CrossDomain />, { outletContext: ctx })
    expect(await screen.findByText('cross_domain_score = weighted mean (backend formula)')).toBeInTheDocument()
    expect(screen.getByText(/Components used: domain_distance, semantic/)).toBeInTheDocument()
    expect(screen.queryByText('Research-gap score')).not.toBeInTheDocument()
    expect(screen.queryByText(/Synergy = /)).not.toBeInTheDocument()
  })
})

// ── Research gaps ──────────────────────────────────────────────

describe('ResearchGaps', () => {
  it('uses backend weights and marks components that were not computed', async () => {
    const { default: ResearchGaps } = await import('../pages/analysis/ResearchGaps')
    setSection('research-gaps', {
      available: true, total: 1, average_gap_score: 0.6, high_potential_count: 0,
      weights: { semantic: 0.3, temporal: 0.25, structural: 0.2, cross_domain: 0.15, novelty: 0.1 },
      research_gaps: [
        { gap_id: 'gap_001', concept_a: 'A', concept_b: 'B', domain_a: 'Uncertain', domain_b: 'Uncertain', gap_score: 0.6,
          status: 'candidate_gap', semantic_score: 0.5, temporal_score: null, structural_score: 0.4, cross_domain_score: null,
          novelty_score: 1, explanation: 'Within the uploaded papers…' },
      ],
    })
    renderPage(<ResearchGaps />, { outletContext: ctx })
    expect(await screen.findByText(/0\.30 × Semantic compatibility/)).toBeInTheDocument()
    expect(screen.getAllByText('not computed')).toHaveLength(2)
    expect(screen.getByText(/may be well studied in the wider literature/)).toBeInTheDocument()
  })
})

// ── History ────────────────────────────────────────────────────

const historyData = {
  stats: { total_analyses: 2, total_papers_analyzed: 10, total_concepts_found: 80 },
  analyses: [
    { analysis_id: 'analysis_1', top_connection: 'A + B', created_at: '2026-01-01T00:00:00', paper_count: 5, concept_count: 40, relationship_count: 9, llm_used: false },
    { analysis_id: 'analysis_2', top_connection: 'C + D', created_at: '2026-01-02T00:00:00', paper_count: 5, concept_count: 40, relationship_count: 9, llm_used: true },
  ],
}

describe('History', () => {
  it('deletes an analysis only after confirmation', async () => {
    const { default: History } = await import('../pages/History')
    api.history.mockResolvedValue(historyData)
    api.deleteHistory.mockResolvedValue({})
    const confirm = vi.spyOn(window, 'confirm')
    const user = userEvent.setup()
    renderPage(<History />)

    confirm.mockReturnValueOnce(false)
    await user.click(await screen.findByRole('button', { name: 'Delete analysis A + B' }))
    expect(api.deleteHistory).not.toHaveBeenCalled()

    confirm.mockReturnValueOnce(true)
    await user.click(screen.getByRole('button', { name: 'Delete analysis A + B' }))
    await waitFor(() => expect(api.deleteHistory).toHaveBeenCalledWith('analysis_1'))
    expect(await screen.findByText('Analysis deleted')).toBeInTheDocument()
    confirm.mockRestore()
  })

  it('filters saved analyses by search text', async () => {
    const { default: History } = await import('../pages/History')
    api.history.mockResolvedValue(historyData)
    const user = userEvent.setup()
    renderPage(<History />)
    await screen.findByText('A + B')
    await user.type(screen.getByRole('searchbox', { name: 'Search history' }), 'C + D')
    await waitFor(() => expect(screen.queryByText('A + B')).not.toBeInTheDocument())
    expect(screen.getByText('C + D')).toBeInTheDocument()
  })
})

// ── Dashboard ──────────────────────────────────────────────────

describe('Dashboard', () => {
  it('shows totals and an empty state when nothing has been analysed', async () => {
    const { default: Dashboard } = await import('../pages/Dashboard')
    api.history.mockResolvedValue({ stats: { total_analyses: 0, total_papers_analyzed: 0, total_concepts_found: 0 }, analyses: [] })
    renderPage(<Dashboard />)
    expect(await screen.findByText('No analyses yet')).toBeInTheDocument()
    expect(screen.getByText('Saved analyses')).toBeInTheDocument()
  })

  it('shows the latest analysis with real stage statuses', async () => {
    const { default: Dashboard } = await import('../pages/Dashboard')
    api.history.mockResolvedValue(historyData)
    setSection('overview', {
      analysis_id: 'analysis_2', created_at: '2026-01-02T00:00:00', paper_count: 5, concept_count: 40, relationship_count: 9,
      top_connection: 'C + D', candidate_count: 20, research_gap_count: 1, cross_domain_count: 0, top_candidates: [],
      domain_distribution: [], warnings: [], temporal_summary: { total_events: 100 },
      sections: { research_gaps: true, cross_domain: true, provenance: true, personalization: true, temporal: true, evaluation: false },
      stage_status: {
        pdf_extraction: { status: 'completed', detail: '5 papers' },
        se_tgn: { status: 'not_validated', detail: 'Validation AUC 0.55 is below the required 0.6.' },
        llm: { status: 'skipped', detail: 'LLM not configured' },
      },
    })
    renderPage(<Dashboard />)
    const strip = await screen.findByRole('list', { name: 'Pipeline stages' })
    const setgn = within(strip).getByText('SE-TGN').closest('[data-status]')
    expect(setgn).toHaveAttribute('data-status', 'not_validated')
    expect(setgn).toHaveAttribute('title', 'Validation AUC 0.55 is below the required 0.6.')
  })
})
