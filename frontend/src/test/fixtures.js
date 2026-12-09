export const config = {
  status: { se_tgn: true, gcn: false, embeddings: true, llm: false, llm_label: 'LLM unavailable', llm_model: 'x' },
  limits: { min_papers: 5, max_papers: 10, min_year: 1950, max_year: 2030, default_year: 2024, max_file_mb: 50 },
  top_candidates_evaluated: 3,
  domains: ['Artificial Intelligence', 'Computer Science'],
  feedback_options: [
    { value: 'interesting', label: 'Useful' },
    { value: 'highly_relevant', label: 'High Value' },
    { value: 'not_relevant', label: 'Irrelevant' },
    { value: 'saved', label: 'Save' },
  ],
  assistant_presets: [
    { key: 'why_recommended', label: 'Why recommended?', question: 'Why was this connection recommended by the system?' },
    { key: 'supporting_papers', label: 'Supporting papers?', question: 'Which papers in the corpus support this connection?' },
    { key: 'why_gap', label: 'Why is this a gap?', question: 'Why is this considered a candidate research gap?' },
    { key: 'research_questions', label: 'Research questions?', question: 'Give me three concrete research questions based on this discovery.' },
  ],
  assistant_greeting: 'Hello! I am your PaperGraph Research Assistant.',
  disclaimer: 'x',
}

const cand = (i, a, b, score) => ({
  candidate_id: `cand_00${i}`,
  rank: i,
  connection: `${a} + ${b}`,
  concept_a: a,
  concept_b: b,
  candidate_score: score,
  setgn_score: 0.9,
  gnn_score: null,
  semantic_similarity: 0.5,
  graph_score: 0.4,
  ranking_formula: '0.50 × SE-TGN score + 0.30 × graph score + 0.20 × semantic similarity',
  cross_domain: { domain_a: 'Artificial Intelligence', domain_b: 'Computer Science' },
})

export const candidates = [cand(1, 'graph neural network', 'protein', 0.8), cand(2, 'transformer', 'robotics', 0.7)]

export const personalizedNone = {
  context_id: 'ctx',
  profile: { total_feedbacks: 0, preferred_concepts: {}, preferred_domains: {}, disliked_concepts: {} },
  candidates: candidates.map((c, i) => ({ ...c, original_rank: i + 1, personalized_rank: i + 1, personalized_score: c.candidate_score, rank_delta: 0, personalization_reason: 'Standard base-paper ranking (No feedback recorded yet)' })),
}

export const personalizedAfter = {
  context_id: 'ctx',
  profile: { total_feedbacks: 1, preferred_concepts: { transformer: 1 }, preferred_domains: {}, disliked_concepts: {} },
  candidates: [
    { ...candidates[1], original_rank: 2, personalized_rank: 1, personalized_score: 0.75, rank_delta: 1, personalization_reason: 'Contains previously favored concept' },
    { ...candidates[0], original_rank: 1, personalized_rank: 2, personalized_score: 0.71, rank_delta: -1, personalization_reason: 'Aligned with research interests' },
  ],
}
