import { api } from '../services/api'
import { useResource } from './useResource'

/** Fetch (once) and cache one section of an analysis result. */
export function useAnalysisSection(analysisId, section, params) {
  const query = params ? `?${new URLSearchParams(params)}` : ''
  const key = analysisId ? `analysis:${analysisId}:${section}${query}` : null
  return useResource(key, () => api.section(analysisId, section, params))
}
