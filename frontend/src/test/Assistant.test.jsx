import { screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { invalidate } from '../hooks/useResource'
import Assistant from '../pages/analysis/Assistant'
import { config } from './fixtures'
import { renderPage } from './renderWithProviders'

vi.mock('../services/api', async (orig) => {
  const real = await orig()
  return { ...real, api: { config: vi.fn(), section: vi.fn(), assistant: vi.fn() } }
})
const { api } = await import('../services/api')

beforeEach(() => {
  invalidate('')
  vi.clearAllMocks()
  api.config.mockResolvedValue(config)
  api.section.mockResolvedValue({ final_result: { research_questions: ['How do X and Y interact?'] } })
})

const ctx = { analysisId: 'analysis_a', overview: { top_connection: 'X + Y' } }

describe('Research assistant', () => {
  it('sends a preset question without the greeting and renders the markdown reply with its source', async () => {
    api.assistant.mockResolvedValue({
      reply: '### Supporting Papers in Corpus\n\n- **Paper A** (2020)', source: 'rule_based', llm_available: false,
    })
    const user = userEvent.setup()
    renderPage(<Assistant />, { outletContext: ctx })
    await user.click(await screen.findByRole('button', { name: 'Supporting papers?' }))

    expect(api.assistant).toHaveBeenCalledWith('analysis_a', 'Which papers in the corpus support this connection?', [])
    expect(await screen.findByRole('heading', { name: 'Supporting Papers in Corpus' })).toBeInTheDocument()
    expect(screen.getByText('Paper A').tagName).toBe('STRONG')
    expect(screen.getByText('Rule-based')).toBeInTheDocument()
  })

  it('labels insufficient-evidence replies and caps the history sent', async () => {
    const long = Array.from({ length: 30 }, (_, i) => ({ role: i % 2 ? 'assistant' : 'user', content: `m${i}` }))
    localStorage.setItem('pg.chat.analysis_c', JSON.stringify(long))
    api.assistant.mockResolvedValue({
      reply: 'I could not find sufficient evidence in the uploaded research corpus.', source: 'insufficient_evidence',
    })
    const user = userEvent.setup()
    renderPage(<Assistant />, { outletContext: { ...ctx, analysisId: 'analysis_c' } })
    await user.type(await screen.findByLabelText('Ask a research question'), 'quantum gravity?{Enter}')
    expect(await screen.findByText('Not in corpus')).toBeInTheDocument()
    expect(api.assistant.mock.calls[0][2]).toHaveLength(8)
    expect(api.assistant.mock.calls[0][2].at(-1).content).toBe('m29')
  })

  it('keeps chat history per analysis', async () => {
    api.assistant.mockResolvedValue({ reply: 'Answer for A', llm_available: false })
    const user = userEvent.setup()
    renderPage(<Assistant />, { outletContext: ctx })
    await user.type(await screen.findByLabelText('Ask a research question'), 'Question for A{Enter}')
    await screen.findByText('Answer for A')
    expect(JSON.parse(localStorage.getItem('pg.chat.analysis_a'))).toHaveLength(3)
    expect(localStorage.getItem('pg.chat.analysis_b')).toBeNull()
  })

  it('shows an error when the request fails', async () => {
    api.assistant.mockRejectedValue({ response: { status: 500, data: { detail: 'Internal server error. Check the server logs.' } } })
    const user = userEvent.setup()
    renderPage(<Assistant />, { outletContext: ctx })
    await user.click(await screen.findByRole('button', { name: 'Why recommended?' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('Internal server error')
  })
})
