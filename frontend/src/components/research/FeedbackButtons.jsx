import { Bookmark, Star, ThumbsDown, ThumbsUp } from 'lucide-react'
import { Button } from '../common'

const ICONS = { interesting: ThumbsUp, highly_relevant: Star, not_relevant: ThumbsDown, saved: Bookmark }
const DEFAULT_OPTIONS = [
  { value: 'interesting', label: 'Useful' },
  { value: 'highly_relevant', label: 'High Value' },
  { value: 'not_relevant', label: 'Irrelevant' },
  { value: 'saved', label: 'Save' },
]

/**
 * The four human-in-the-loop feedback actions. One rating per pair: the active
 * rating is shown pressed, clicking it again removes it.
 */
export function FeedbackButtons({ options = DEFAULT_OPTIONS, onFeedback, busy, connection, selected = null }) {
  return (
    <div className="flex flex-wrap gap-1.5" role="group" aria-label={`Feedback for ${connection}`}>
      {options.map((o) => (
        <Button
          key={o.value}
          variant={selected === o.value ? 'primary' : 'secondary'}
          size="sm"
          icon={ICONS[o.value]}
          loading={busy === o.value}
          disabled={Boolean(busy)}
          aria-pressed={selected === o.value}
          title={selected === o.value ? 'Click again to remove this rating' : undefined}
          onClick={() => onFeedback(o.value)}
        >
          {o.label}
        </Button>
      ))}
    </div>
  )
}
