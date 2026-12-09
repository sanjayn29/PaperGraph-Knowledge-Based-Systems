import {
  BarChart3,
  BookOpenCheck,
  Clock3,
  FileText,
  GitFork,
  Lightbulb,
  MessagesSquare,
  Network,
  SearchCheck,
  Target,
  Wrench,
} from 'lucide-react'

/** Analysis result pages — one per tab of the original Streamlit result view. */
export const ANALYSIS_SECTIONS = [
  { path: 'insights', label: 'Top Insights', icon: Lightbulb },
  { path: 'predictions', label: 'Predictions & Feedback', icon: Target },
  { path: 'gaps', label: 'Research Gaps', icon: SearchCheck },
  { path: 'cross-domain', label: 'Cross-Domain', icon: GitFork },
  { path: 'evidence', label: 'Evidence & Provenance', icon: BookOpenCheck },
  { path: 'assistant', label: 'Research Assistant', icon: MessagesSquare },
  { path: 'graph', label: 'Knowledge Graph', icon: Network },
  { path: 'temporal', label: 'Temporal Graph', icon: Clock3 },
  { path: 'evaluation', label: 'Model Evaluation', icon: BarChart3 },
  { path: 'papers', label: 'Papers', icon: FileText },
  { path: 'technical', label: 'Technical Details', icon: Wrench },
]
