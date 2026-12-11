import axios from 'axios'

/**
 * Single Axios client for the PaperGraph FastAPI backend.
 * The base URL comes from VITE_API_BASE_URL (default: /api, proxied by Vite in dev).
 */
export const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '/api'

export const http = axios.create({
  baseURL: API_BASE_URL,
  timeout: 120_000,
})

// Optional bearer token (only needed when the backend sets PAPERGRAPH_API_TOKEN).
const API_TOKEN = import.meta.env.VITE_API_TOKEN
if (API_TOKEN) http.defaults.headers.common.Authorization = `Bearer ${API_TOKEN}`

/** Turn any Axios/FastAPI error into a readable message. */
export function errorMessage(error) {
  if (!error) return 'Unknown error'
  if (error.response) {
    const detail = error.response.data?.detail
    if (error.response.status === 429) return typeof detail === 'string' ? detail : 'Too many requests. Please wait a moment.'
    if (typeof detail === 'string') return detail
    if (Array.isArray(detail)) return detail.map((d) => d.msg || String(d)).join('; ')
    return `Request failed (${error.response.status})`
  }
  if (error.code === 'ECONNABORTED') return 'The request timed out.'
  if (error.request) return 'Cannot reach the PaperGraph API. Is the backend running on port 8000?'
  return error.message || 'Unknown error'
}

const enc = encodeURIComponent
const data = (p) => p.then((r) => r.data)

export const api = {
  health: () => data(http.get('/health')),
  config: () => data(http.get('/config')),

  // Upload sessions
  uploadPapers: (files, sessionId, onProgress) => {
    const form = new FormData()
    files.forEach((f) => form.append('files', f, f.name))
    if (sessionId) form.append('session_id', sessionId)
    return data(
      http.post('/papers/upload', form, {
        timeout: 600_000,
        onUploadProgress: (e) => onProgress?.(e.total ? Math.round((e.loaded / e.total) * 100) : 0),
      }),
    )
  },
  getSession: (sessionId) => data(http.get(`/papers/${enc(sessionId)}`)),
  updateYears: (sessionId, years) => data(http.patch(`/papers/${enc(sessionId)}/metadata`, { years })),
  removeFile: (sessionId, fileId) => data(http.delete(`/papers/${enc(sessionId)}/files/${enc(fileId)}`)),
  discardSession: (sessionId) => http.delete(`/papers/${enc(sessionId)}`),

  // Analysis execution
  startAnalysis: (sessionId) => data(http.post('/analysis/start', { session_id: sessionId })),
  jobStatus: (jobId) => data(http.get(`/analysis/jobs/${enc(jobId)}`)),

  // Result sections
  section: (analysisId, section, params) =>
    data(http.get(`/analysis/${enc(analysisId)}/${section}`, { params })),
  feedback: (analysisId, body) => data(http.post(`/analysis/${enc(analysisId)}/feedback`, body)),
  removeFeedback: (analysisId, body) =>
    data(http.post(`/analysis/${enc(analysisId)}/feedback/remove`, body)),
  assistant: (analysisId, query, history) =>
    data(http.post(`/analysis/${enc(analysisId)}/assistant`, { query, history }, { timeout: 300_000 })),

  // History
  history: () => data(http.get('/history')),
  deleteHistory: (analysisId) => http.delete(`/history/${enc(analysisId)}`),
}
