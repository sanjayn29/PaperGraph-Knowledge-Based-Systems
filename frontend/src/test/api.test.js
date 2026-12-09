import { describe, expect, it } from 'vitest'
import { errorMessage } from '../services/api'

describe('errorMessage', () => {
  it('uses the FastAPI detail string', () => {
    expect(errorMessage({ response: { status: 400, data: { detail: 'Please upload at least 5 PDFs' } } })).toBe('Please upload at least 5 PDFs')
  })
  it('explains an unreachable backend', () => {
    expect(errorMessage({ request: {} })).toMatch(/Cannot reach the PaperGraph API/)
  })
  it('falls back to the status code', () => {
    expect(errorMessage({ response: { status: 502, data: {} } })).toBe('Request failed (502)')
  })
})
