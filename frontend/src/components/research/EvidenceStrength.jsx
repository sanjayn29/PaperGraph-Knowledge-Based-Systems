import { Badge } from '../common'

const TONE = { HIGH: 'success', MEDIUM: 'warning', EXPLORATORY: 'neutral' }
export const STRENGTH_HELP = {
  HIGH: 'Strong corpus support (direct co-occurrence and contextual papers).',
  MEDIUM:
    'At least two supporting papers, including direct co-occurrence or single-concept contextual evidence, or cosine similarity ≥ 0.65.',
  EXPLORATORY: 'Limited corpus support — treat as an exploratory direction.',
}

export function EvidenceStrength({ strength = 'EXPLORATORY' }) {
  return (
    <Badge tone={TONE[strength] || 'neutral'} title={STRENGTH_HELP[strength]}>
      Evidence: {strength}
    </Badge>
  )
}
