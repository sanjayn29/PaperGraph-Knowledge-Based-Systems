import { Bookmark, Star, ThumbsDown, ThumbsUp } from 'lucide-react'
import { Button } from '../common'

const ICONS = { interesting: ThumbsUp, highly_relevant: Star, not_relevant: ThumbsDown, saved: Bookmark }
const DEFAULT_OPTIONS = [
  { value: 'interesting', label: 'Useful' },
  { value: 'highly_relevant', label: 'High Value' },
  { value: 'not_relevant', label: 'Irrelevant' },
  { value: 'saved', label: 'Save' },
]

/** The four human-in-the-loop feedback actions of the original interface. */
export function FeedbackButtons({ options = DEFAULT_OPTIONS, onFeedback, busy, connection }) {
  return (
    <div className="flex flex-wrap gap-1.5" role="group" aria-label={`Feedback for ${connection}`}>
      {options.map((o) => (
        <Button
          key={o.value}
          variant="secondary"
          size="sm"
          icon={ICONS[o.value]}
          loading={busy === o.value}
          disabled={Boolean(busy)}
          onClick={() => onFeedback(o.value)}
        >
          {o.label}
        </Button>
      ))}
    </div>
  )
}
