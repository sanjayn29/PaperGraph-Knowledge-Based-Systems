import { Badge } from '../common'

const TONE = { HIGH: 'success', MEDIUM: 'warning', EXPLORATORY: 'neutral' }
// Matches services/provenance.py: based on corpus evidence only, never on model scores.
export const STRENGTH_HELP = {
  HIGH: 'Both concepts co-occur in at least two uploaded papers.',
  MEDIUM: 'Both concepts co-occur in one uploaded paper, or they share neighbouring concepts in the graph.',
  EXPLORATORY: 'No direct corpus support for the pair — treat as an exploratory direction.',
}

export function EvidenceStrength({ strength = 'EXPLORATORY' }) {
  return (
    <Badge tone={TONE[strength] || 'neutral'} title={STRENGTH_HELP[strength]}>
      Evidence: {strength}
    </Badge>
  )
}
